"""Point clearance against the exposed boundary of a polygonal footprint."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
from scipy.special import logsumexp
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from . import native


@dataclass(frozen=True)
class Clearance:
    signed_distance: np.ndarray
    soft_clearance: np.ndarray
    closest_points: np.ndarray
    normals: np.ndarray
    active: np.ndarray


class PolygonFootprint:
    """Body-frame vertex rings or Shapely polygons, including polygonal unions."""

    def __init__(self, vertices, *components):
        polygons = [
            ring if isinstance(ring, (Polygon, MultiPolygon)) else Polygon(ring)
            for ring in (vertices, *components)
        ]
        if any(polygon.is_empty or not polygon.is_valid for polygon in polygons):
            raise ValueError("Each footprint component must be a valid polygon")
        self._region = unary_union(polygons)
        minimum, maximum = np.asarray(self._region.bounds).reshape(2, 2)
        self._rectangle = None
        self._rect_cover = None
        if self._region.equals(box(*self._region.bounds)):
            self._rectangle = (minimum + maximum) / 2, (maximum - minimum) / 2
        elif all(p.equals(box(*p.bounds)) for p in polygons):
            cover = []
            for p in polygons:
                lo, hi = np.asarray(p.bounds).reshape(2, 2)
                cover.append(((lo + hi) / 2, (hi - lo) / 2))
            self._rect_cover = tuple(cover)
        parts = shapely.get_parts(self._region)
        rings = []
        for part in parts:
            oriented = orient(part, sign=1)
            rings.extend([oriented.exterior, *oriented.interiors])

        self._start = np.concatenate([np.asarray(ring.coords)[:-1] for ring in rings])
        self.circumradius = float(np.max(np.linalg.norm(self._start, axis=-1)))
        end = np.concatenate([np.asarray(ring.coords)[1:] for ring in rings])
        self._edge = end - self._start
        self._length_squared = np.sum(self._edge**2, axis=-1)
        # Drop repeated consecutive vertices.
        valid = self._length_squared > 0
        self._start = self._start[valid]
        self._edge = self._edge[valid]
        self._length_squared = self._length_squared[valid]
        self._edge_normal = self._edge[:, [1, 0]] * [1, -1]
        self._edge_normal /= np.sqrt(self._length_squared[:, None])

    @cached_property
    def axis_aligned_box(self):
        """Recover only the roundoff from rotating a rectangle into the ego frame."""
        if self._rectangle is not None or self._start.shape != (4, 2):
            return self._rectangle
        lo, hi = self._start.min(axis=0), self._start.max(axis=0)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        # Match all four distinct corners, not just overall area or bounding span.
        tolerance = 64 * np.finfo(float).eps * max(1., np.abs(self._start).max())
        nearest = np.where(self._start > mid, hi, lo)
        if (np.all(half > tolerance) and np.max(np.abs(self._start-nearest)) <= tolerance
                and len(np.unique(nearest, axis=0)) == 4):
            return mid, half
        return None

    def _project(self, points):
        x = points[..., 0, None] - self._start[:, 0]
        y = points[..., 1, None] - self._start[:, 1]
        edge_x, edge_y = self._edge.T
        fraction = np.clip((x * edge_x + y * edge_y) / self._length_squared, 0, 1)
        return x - fraction * edge_x, y - fraction * edge_y, fraction

    def _sign(self, points):
        return np.where(shapely.contains_xy(self._region, points[..., 0], points[..., 1]), -1, 1)

    def signed_distance(self, points):
        """Evaluate exact signed distance without assembling per-edge features."""
        points = self._validate_points(points)
        rectangle = self.axis_aligned_box if native.rectified() else self._rectangle
        if rectangle is not None:
            center, half_width = rectangle
            x = np.abs(points[..., 0] - center[0]) - half_width[0]
            y = np.abs(points[..., 1] - center[1]) - half_width[1]
            # Same exact rectangle SDF as mppi_jax.tools.signed_distance.sdf_rect.
            return np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0)
        if self._rect_cover is not None:
            # Exact exterior distance via union-of-rectangles; exact interior via boundary edges (no Shapely).
            out = None
            for center, half_width in self._rect_cover:
                dx = np.abs(points[..., 0] - center[0]) - half_width[0]
                dy = np.abs(points[..., 1] - center[1]) - half_width[1]
                d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
                out = d if out is None else np.minimum(out, d)
            inside = out < 0
            if np.any(inside):
                ex, ey, _ = self._project(points[inside])
                out = out.copy()
                out[inside] = -np.sqrt(np.min(ex * ex + ey * ey, axis=-1))
            return out
        x, y, _ = self._project(points)
        return self._sign(points) * np.sqrt(np.min(x * x + y * y, axis=-1))

    @staticmethod
    def _validate_points(points):
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (2,) or not np.all(np.isfinite(points)):
            raise ValueError("Expected finite points with two coordinates")
        return points

    def query(self, points, *, sharpness=25.0, active_tolerance=0.0):
        """Evaluate body-frame points of shape [..., 2].

        All distances and tolerances use the input length units. Sharpness
        uses inverse length units. Edge-indexed outputs append an edge axis.
        """
        if not np.isfinite(sharpness) or sharpness <= 0:
            raise ValueError("Sharpness must be finite and positive")
        if not np.isfinite(active_tolerance) or active_tolerance < 0:
            raise ValueError("Active tolerance must be finite and nonnegative")
        points = self._validate_points(points)
        x, y, fraction = self._project(points)
        closest = self._start + fraction[..., None] * self._edge
        displacement = np.stack((x, y), axis=-1)
        distance = np.sqrt(x * x + y * y)
        minimum = distance.min(axis=-1)
        sign = self._sign(points)
        signed = sign * minimum
        # Shift by the nearest edge for numerical stability. Subtract the same
        # nonnegative soft-min bias on both sides of the boundary.
        extra_distance = distance - minimum[..., None]
        bias = logsumexp(-sharpness * extra_distance, axis=-1) / sharpness
        normals = np.broadcast_to(self._edge_normal, displacement.shape).copy()
        np.divide(
            sign[..., None, None] * displacement,
            distance[..., None],
            out=normals,
            where=distance[..., None] > 0,
        )
        return Clearance(
            signed,
            signed - bias,
            closest,
            normals,
            extra_distance <= active_tolerance,
        )
