"""Configuration-space geometry for footprint-aware directional clearance.

The environment's dynamic polygons are convex by construction.  For each
ray, the robot reference point is tested against polygons swept by the actual
yawed rectangular footprint.  ``SAFE_DIST`` is applied as an isotropic buffer
around that footprint.  The resulting geometry is a conservative, explicit
configuration-space model rather than a center-ray radius heuristic.
"""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from .config import ObstacleShape
from .models import Obstacle
from .utils import transform_vertices_to_world


_GEOMETRY_EPS = 1e-9
_CIRCLE_SAMPLES = 128
_BUFFER_QUAD_SEGS = 16
_MARGIN_SAMPLES = 64
_UNIT_CIRCLE = np.column_stack((
    np.cos(2.0 * np.pi * np.arange(_MARGIN_SAMPLES) / _MARGIN_SAMPLES),
    np.sin(2.0 * np.pi * np.arange(_MARGIN_SAMPLES) / _MARGIN_SAMPLES),
))


def rectangle_vertices(yaw: float, length: float, width: float) -> np.ndarray:
    """Return the four world-frame vertices of a centered robot rectangle."""
    half_length, half_width = length / 2.0, width / 2.0
    local = np.array([
        [half_length, half_width],
        [half_length, -half_width],
        [-half_length, -half_width],
        [-half_length, half_width],
    ])
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)],
    ])
    return local @ rotation.T


def _swept_segment(start: np.ndarray, end: np.ndarray,
                   footprint: np.ndarray, safe_dist: float):
    points = np.vstack((start + footprint, end + footprint))
    return MultiPoint(points).convex_hull.buffer(
        safe_dist, quad_segs=_BUFFER_QUAD_SEGS
    )


def _convex_minkowski(vertices: np.ndarray, footprint: np.ndarray,
                      safe_dist: float):
    sums = np.vstack(
        [vertices + footprint[i] for i in range(len(footprint))]
    )
    return MultiPoint(sums).convex_hull.buffer(
        safe_dist, quad_segs=_BUFFER_QUAD_SEGS
    )


def _numeric_inflated_hull(base_points: np.ndarray,
                           safe_dist: float) -> np.ndarray:
    """Approximate ``conv(base_points) ⊕ Disk(safe_dist)`` numerically.

    This is the same explicit directional approximation used by the previous
    Shapely ``buffer(..., quad_segs=16)`` path, but produces only boundary
    vertices and avoids constructing a Shapely object for every observation.
    """
    inflated = (
        base_points[:, None, :]
        + safe_dist * _UNIT_CIRCLE[None, :, :]
    ).reshape(-1, 2)
    return inflated[ConvexHull(inflated).vertices]


def _numeric_dynamic_boundaries(obstacle: Obstacle,
                                footprint: np.ndarray,
                                safe_dist: float) -> np.ndarray:
    if obstacle.shape == ObstacleShape.circle:
        angles = 2.0 * np.pi * np.arange(_CIRCLE_SAMPLES) / _CIRCLE_SAMPLES
        circle = np.array([obstacle.x, obstacle.y], dtype=float) + obstacle.radius * np.column_stack((
            np.cos(angles), np.sin(angles)
        ))
        base_points = np.vstack([
            circle + footprint[index] for index in range(len(footprint))
        ])
        return _numeric_inflated_hull(base_points, safe_dist)

    if obstacle.shape == ObstacleShape.polygon:
        vertices = transform_vertices_to_world(
            obstacle.vertices, obstacle.x, obstacle.y, obstacle.yaw
        )
        polygon = Polygon(vertices)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError("dynamic polygon must have positive valid area")
        if not polygon.equals(polygon.convex_hull):
            raise ValueError(
                "signed clearance currently requires convex dynamic polygons"
            )
        base_points = np.vstack([
            vertices + footprint[index] for index in range(len(footprint))
        ])
        return _numeric_inflated_hull(base_points, safe_dist)

    raise ValueError(f"Unsupported dynamic obstacle shape: {obstacle.shape!r}")


def _numeric_static_boundaries(geometry, footprint: np.ndarray,
                               safe_dist: float) -> list[np.ndarray]:
    if isinstance(geometry, LineString):
        coordinates = np.asarray(geometry.coords, dtype=float)
    elif isinstance(geometry, Polygon):
        coordinates = np.asarray(geometry.exterior.coords, dtype=float)
    else:
        raise TypeError(f"Unsupported static geometry: {type(geometry)!r}")
    boundaries = []
    for start, end in zip(coordinates[:-1], coordinates[1:]):
        base_points = np.vstack([
            start + footprint[index] for index in range(len(footprint))
        ] + [
            end + footprint[index] for index in range(len(footprint))
        ])
        boundaries.append(_numeric_inflated_hull(base_points, safe_dist))
    return boundaries


def build_numeric_configuration_boundaries(
    robot_yaw: float,
    obstacles: Iterable[Obstacle],
    static_obstacles: Iterable,
    length: float,
    width: float,
    safe_dist: float,
) -> list[np.ndarray]:
    """Build numeric convex boundaries for the signed-clearance hot path."""
    footprint = rectangle_vertices(robot_yaw, length, width)
    boundaries = [
        _numeric_dynamic_boundaries(obstacle, footprint, safe_dist)
        for obstacle in obstacles
    ]
    for geometry in static_obstacles:
        boundaries.extend(
            _numeric_static_boundaries(geometry, footprint, safe_dist)
        )
    return boundaries


def _dynamic_configuration_geometry(obstacle: Obstacle, footprint: np.ndarray,
                                    safe_dist: float):
    center = np.array([obstacle.x, obstacle.y], dtype=float)
    if obstacle.shape == ObstacleShape.circle:
        angles = np.linspace(0.0, 2.0 * np.pi, _CIRCLE_SAMPLES,
                             endpoint=False)
        circle = center + obstacle.radius * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        return _convex_minkowski(circle, footprint, safe_dist)

    if obstacle.shape == ObstacleShape.polygon:
        vertices = transform_vertices_to_world(
            obstacle.vertices, obstacle.x, obstacle.y, obstacle.yaw
        )
        polygon = Polygon(vertices)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError("dynamic polygon must have positive valid area")
        # Randomly generated dynamic polygons are convex.  Rejecting a
        # non-convex input is preferable to silently replacing it by a larger
        # and scientifically different convex hull.
        if not polygon.equals(polygon.convex_hull):
            raise ValueError(
                "signed clearance currently requires convex dynamic polygons"
            )
        return _convex_minkowski(vertices, footprint, safe_dist)

    raise ValueError(f"Unsupported dynamic obstacle shape: {obstacle.shape!r}")


def _static_configuration_geometries(geometry, footprint: np.ndarray,
                                     safe_dist: float) -> List:
    """Sweep a rectangle around static boundary segments.

    Static polygons are intentionally treated as boundaries, matching the
    existing LiDAR implementation and the scene convention where the robot
    navigates inside an enclosing polygon.
    """
    if isinstance(geometry, LineString):
        coordinates = np.asarray(geometry.coords, dtype=float)
    elif isinstance(geometry, Polygon):
        coordinates = np.asarray(geometry.exterior.coords, dtype=float)
    else:
        raise TypeError(f"Unsupported static geometry: {type(geometry)!r}")

    return [
        _swept_segment(start, end, footprint, safe_dist)
        for start, end in zip(coordinates[:-1], coordinates[1:])
    ]


def build_configuration_geometries(
    robot_yaw: float,
    obstacles: Iterable[Obstacle],
    static_obstacles: Iterable,
    length: float,
    width: float,
    safe_dist: float,
) -> List:
    """Build deterministic configuration-space obstacle polygons."""
    footprint = rectangle_vertices(robot_yaw, length, width)
    geometries = [
        _dynamic_configuration_geometry(obstacle, footprint, safe_dist)
        for obstacle in obstacles
    ]
    for geometry in static_obstacles:
        geometries.extend(
            _static_configuration_geometries(geometry, footprint, safe_dist)
        )
    return geometries


def _polygon_segments(geometry) -> tuple[np.ndarray, np.ndarray]:
    """Return polygon boundary segments as two dense arrays."""
    if not isinstance(geometry, Polygon):
        raise TypeError(
            "configuration-space geometry must be a Polygon, "
            f"got {type(geometry)!r}"
        )
    coordinates = np.asarray(geometry.exterior.coords, dtype=float)
    return coordinates[:-1], coordinates[1:]


def _ray_segment_parameters(
    origin: np.ndarray,
    directions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    max_distance: float,
) -> np.ndarray:
    """Compute all signed ray/segment parameters without Shapely calls.

    The result has shape ``(ray_count, segment_count)`` and contains NaN for
    non-intersections.  A single dense calculation replaces the old loop of
    360 Shapely ``geometry.intersection`` calls.
    """
    segments = ends - starts
    relative_starts = starts - origin
    denominator = (
        directions[:, None, 0] * segments[None, :, 1]
        - directions[:, None, 1] * segments[None, :, 0]
    )
    non_parallel = np.abs(denominator) > _GEOMETRY_EPS
    safe_denominator = np.where(non_parallel, denominator, 1.0)
    ray_parameter = (
        relative_starts[None, :, 0] * segments[None, :, 1]
        - relative_starts[None, :, 1] * segments[None, :, 0]
    ) / safe_denominator
    segment_fraction = (
        relative_starts[None, :, 0] * directions[:, None, 1]
        - relative_starts[None, :, 1] * directions[:, None, 0]
    ) / safe_denominator
    valid = (
        non_parallel
        & (ray_parameter >= -max_distance - _GEOMETRY_EPS)
        & (ray_parameter <= max_distance + _GEOMETRY_EPS)
        & (segment_fraction >= -_GEOMETRY_EPS)
        & (segment_fraction <= 1.0 + _GEOMETRY_EPS)
    )
    return np.where(valid, ray_parameter, np.nan)


def _point_in_convex_polygon(point: np.ndarray, vertices: np.ndarray) -> bool:
    edges = np.roll(vertices, -1, axis=0) - vertices
    relative = point[None, :] - vertices
    cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.all(cross >= -_GEOMETRY_EPS)
                or np.all(cross <= _GEOMETRY_EPS))


def _point_boundary_distance(point: np.ndarray, vertices: np.ndarray) -> float:
    starts = vertices
    ends = np.roll(vertices, -1, axis=0)
    segments = ends - starts
    lengths_squared = np.sum(segments * segments, axis=1)
    relative = point[None, :] - starts
    fraction = np.divide(
        np.sum(relative * segments, axis=1), lengths_squared,
        out=np.zeros_like(lengths_squared), where=lengths_squared > 0,
    )
    fraction = np.clip(fraction, 0.0, 1.0)
    closest = starts + fraction[:, None] * segments
    return float(np.min(np.linalg.norm(closest - point[None, :], axis=1)))


def _quadratic_roots_for_circle(
    point: np.ndarray, direction: np.ndarray, center: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two line parameters at a circle boundary."""
    relative = point[None, :] - center[None, :]
    b = np.sum(relative * direction, axis=1)
    c = np.sum(relative * relative, axis=1) - radius * radius
    discriminant = b * b - c
    valid = discriminant >= -_GEOMETRY_EPS
    root = np.sqrt(np.maximum(discriminant, 0.0))
    return np.where(valid, -b - root, np.nan), np.where(valid, -b + root, np.nan)


def _rounded_rectangle_clearance(
    origin: np.ndarray,
    directions: np.ndarray,
    center: np.ndarray,
    robot_yaw: float,
    half_length: float,
    half_width: float,
    radius: float,
    range_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray intervals for ``rectangle ⊕ disk`` around a circular obstacle."""
    cos_yaw, sin_yaw = np.cos(robot_yaw), np.sin(robot_yaw)
    rotation = np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
    point = (origin - center) @ rotation.T
    local_directions = directions @ rotation.T
    count = len(directions)
    parameters = []

    # Flat sides of the rounded rectangle.
    for x_side in (-half_length - radius, half_length + radius):
        t = np.divide(
            x_side - point[0], local_directions[:, 0],
            out=np.full(count, np.nan),
            where=np.abs(local_directions[:, 0]) > _GEOMETRY_EPS,
        )
        y = point[1] + t * local_directions[:, 1]
        parameters.append(np.where(np.abs(y) <= half_width + _GEOMETRY_EPS, t, np.nan))
    for y_side in (-half_width - radius, half_width + radius):
        t = np.divide(
            y_side - point[1], local_directions[:, 1],
            out=np.full(count, np.nan),
            where=np.abs(local_directions[:, 1]) > _GEOMETRY_EPS,
        )
        x = point[0] + t * local_directions[:, 0]
        parameters.append(np.where(np.abs(x) <= half_length + _GEOMETRY_EPS, t, np.nan))

    # Four rounded corners.
    for corner_x in (-half_length, half_length):
        for corner_y in (-half_width, half_width):
            roots = _quadratic_roots_for_circle(
                point, local_directions,
                np.array([corner_x, corner_y]), radius,
            )
            for t in roots:
                x = point[0] + t * local_directions[:, 0]
                y = point[1] + t * local_directions[:, 1]
                valid_corner = (
                    ((x - corner_x) * corner_x >= -_GEOMETRY_EPS)
                    & ((y - corner_y) * corner_y >= -_GEOMETRY_EPS)
                )
                parameters.append(np.where(valid_corner, t, np.nan))

    all_parameters = np.stack(parameters, axis=1)
    all_parameters = np.where(
        (all_parameters >= -range_max - _GEOMETRY_EPS)
        & (all_parameters <= range_max + _GEOMETRY_EPS),
        all_parameters, np.nan,
    )
    distance_x = max(abs(point[0]) - half_length, 0.0)
    distance_y = max(abs(point[1]) - half_width, 0.0)
    inside = np.hypot(distance_x, distance_y) <= radius + _GEOMETRY_EPS
    positive = np.nanmin(
        np.where(all_parameters >= -_GEOMETRY_EPS, all_parameters, np.nan),
        axis=1, initial=np.inf,
    )
    forward_exit = np.nanmax(all_parameters, axis=1, initial=-np.inf)
    backward_exit = -np.nanmin(
        np.where(all_parameters <= _GEOMETRY_EPS, all_parameters, np.nan),
        axis=1, initial=np.inf,
    )
    penetration = np.minimum(forward_exit, backward_exit)
    overlap = np.where(
        inside & (penetration > _GEOMETRY_EPS), penetration, np.inf
    )
    return positive, overlap


def _rounded_rectangle_clearance_many(
    origin: np.ndarray,
    directions: np.ndarray,
    centers: np.ndarray,
    robot_yaw: float,
    half_length: float,
    half_width: float,
    radii: np.ndarray,
    range_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched version of :func:`_rounded_rectangle_clearance`."""
    if len(centers) == 0:
        count = len(directions)
        return (np.full(count, np.inf), np.full(count, np.inf))

    cos_yaw, sin_yaw = np.cos(robot_yaw), np.sin(robot_yaw)
    rotation = np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
    points = (origin[None, :] - centers) @ rotation.T
    local_directions = directions @ rotation.T
    obstacle_count, ray_count = len(centers), len(directions)
    radii = np.asarray(radii, dtype=float)[:, None]
    parameters = []

    for side in (-1.0, 1.0):
        x_side = side * (half_length + radii)
        t = np.divide(
            x_side - points[:, None, 0], local_directions[None, :, 0],
            out=np.full((obstacle_count, ray_count), np.nan),
            where=np.abs(local_directions[None, :, 0]) > _GEOMETRY_EPS,
        )
        y = points[:, None, 1] + t * local_directions[None, :, 1]
        parameters.append(np.where(
            np.abs(y) <= half_width + _GEOMETRY_EPS, t, np.nan
        ))
    for side in (-1.0, 1.0):
        y_side = side * (half_width + radii)
        t = np.divide(
            y_side - points[:, None, 1], local_directions[None, :, 1],
            out=np.full((obstacle_count, ray_count), np.nan),
            where=np.abs(local_directions[None, :, 1]) > _GEOMETRY_EPS,
        )
        x = points[:, None, 0] + t * local_directions[None, :, 0]
        parameters.append(np.where(
            np.abs(x) <= half_length + _GEOMETRY_EPS, t, np.nan
        ))

    for corner_x in (-half_length, half_length):
        for corner_y in (-half_width, half_width):
            relative = points[:, None, :] - np.array([corner_x, corner_y])
            b = np.sum(relative * local_directions[None, :, :], axis=2)
            c = np.sum(relative * relative, axis=2) - radii * radii
            discriminant = b * b - c
            valid = discriminant >= -_GEOMETRY_EPS
            root = np.sqrt(np.maximum(discriminant, 0.0))
            for t in (
                np.where(valid, -b - root, np.nan),
                np.where(valid, -b + root, np.nan),
            ):
                x = points[:, None, 0] + t * local_directions[None, :, 0]
                y = points[:, None, 1] + t * local_directions[None, :, 1]
                valid_corner = (
                    ((x - corner_x) * np.sign(corner_x) >= -_GEOMETRY_EPS)
                    & ((y - corner_y) * np.sign(corner_y) >= -_GEOMETRY_EPS)
                )
                parameters.append(np.where(valid_corner, t, np.nan))

    all_parameters = np.stack(parameters, axis=2)
    all_parameters = np.where(
        (all_parameters >= -range_max - _GEOMETRY_EPS)
        & (all_parameters <= range_max + _GEOMETRY_EPS),
        all_parameters, np.nan,
    )
    distance_x = np.maximum(np.abs(points[:, 0]) - half_length, 0.0)
    distance_y = np.maximum(np.abs(points[:, 1]) - half_width, 0.0)
    inside = np.hypot(distance_x, distance_y) <= radii[:, 0] + _GEOMETRY_EPS
    positive = np.nanmin(
        np.where(all_parameters >= -_GEOMETRY_EPS, all_parameters, np.nan),
        axis=2, initial=np.inf,
    )
    forward_exit = np.nanmax(all_parameters, axis=2, initial=-np.inf)
    backward_exit = -np.nanmin(
        np.where(all_parameters <= _GEOMETRY_EPS, all_parameters, np.nan),
        axis=2, initial=np.inf,
    )
    penetration = np.minimum(forward_exit, backward_exit)
    overlap = np.where(
        inside[:, None] & (penetration > _GEOMETRY_EPS), penetration, np.inf
    )
    return np.nanmin(positive, axis=0), np.nanmin(overlap, axis=0)


def _recognize_circular_boundary(geometry) -> tuple[np.ndarray, float] | None:
    """Recognize the high-resolution circular enclosing scene boundary."""
    if not isinstance(geometry, Polygon) or len(geometry.exterior.coords) < 32:
        return None
    center = np.array([geometry.centroid.x, geometry.centroid.y], dtype=float)
    vertices = np.asarray(geometry.exterior.coords[:-1], dtype=float)
    radii = np.linalg.norm(vertices - center[None, :], axis=1)
    radius = float(np.mean(radii))
    if radius <= 0 or float(np.max(np.abs(radii - radius))) > 1e-6:
        return None
    return center, radius


def _circular_wall_clearance(
    origin: np.ndarray,
    directions: np.ndarray,
    robot_yaw: float,
    length: float,
    width: float,
    safe_dist: float,
    center: np.ndarray,
    wall_radius: float,
    range_max: float,
) -> np.ndarray:
    """Clearance to the inside of a circular static boundary."""
    target_radius = wall_radius - safe_dist
    if target_radius <= 0:
        return np.full(len(directions), -range_max, dtype=float)
    footprint = rectangle_vertices(robot_yaw, length, width)
    positive = np.full(len(directions), np.inf, dtype=float)
    all_inside = True
    for corner in footprint:
        corner_origin = origin + corner
        roots = np.stack(_quadratic_roots_for_circle(
            corner_origin, directions, center, target_radius
        ), axis=0)
        distance = np.linalg.norm(corner_origin - center)
        if distance > target_radius + _GEOMETRY_EPS:
            all_inside = False
        roots = np.where(roots >= -_GEOMETRY_EPS, roots, np.nan)
        positive = np.minimum(positive, np.nanmin(roots, axis=0, initial=np.inf))
    if all_inside:
        return np.minimum(positive, range_max)
    # The normal environment samples the robot safely inside the boundary.
    # Preserve a conservative negative value for externally supplied unsafe
    # poses rather than silently reporting a positive wall clearance.
    return -np.minimum(np.maximum(-positive, 0.0), range_max)


def signed_directional_clearance(
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    obstacles: Iterable[Obstacle],
    static_obstacles: Iterable,
    range_max: float,
    length: float,
    width: float,
    safe_dist: float,
    angle_min: float = np.deg2rad(-90),
    angle_max: float = np.deg2rad(270),
    angle_increment: float = np.deg2rad(1),
) -> np.ndarray:
    """Return signed forward contact distances for the configured rays.

    For each direction, ``+s`` is the distance the robot center would need to
    translate before its safe rectangle first touches geometry.  If the
    current safe rectangle overlaps geometry, the value is negative and its
    magnitude is the smaller distance from the reference point to a boundary
    along either direction of that ray (a directional penetration depth).  A
    ray with no
    forward contact is ``range_max``.  The function works in world geometry,
    while angles are relative to the robot's yaw.
    """
    relative_angles = np.arange(angle_min, angle_max, angle_increment)
    directions = np.column_stack((
        np.cos(robot_yaw + relative_angles),
        np.sin(robot_yaw + relative_angles),
    ))
    origin = np.array([robot_x, robot_y], dtype=float)
    positive = np.full(len(directions), np.inf, dtype=float)
    overlap_exit = np.full(len(directions), np.inf, dtype=float)
    fallback_obstacles = []

    # Dynamic circles are the dominant training-scene obstacle type.  Their
    # configuration space is exactly a rounded rectangle, so avoid sampled
    # circle boundaries entirely and solve all circles in one batch.
    circle_obstacles = [
        obstacle for obstacle in obstacles
        if obstacle.shape == ObstacleShape.circle
    ]
    for obstacle in circle_obstacles:
        center = np.array([obstacle.x, obstacle.y], dtype=float)
        relative_center = center - origin
        projection = directions @ relative_center
        center_distance_squared = float(relative_center @ relative_center)
        bounding_radius = np.hypot(length / 2.0, width / 2.0) \
            + obstacle.radius + safe_dist
        perpendicular_squared = np.maximum(
            center_distance_squared - projection * projection, 0.0
        )
        visible = (
            (perpendicular_squared <= bounding_radius * bounding_radius)
            & (projection + bounding_radius >= -_GEOMETRY_EPS)
            & (projection - bounding_radius <= range_max + _GEOMETRY_EPS)
        )
        if not np.any(visible):
            continue
        obstacle_positive, obstacle_overlap = _rounded_rectangle_clearance(
            origin, directions[visible], center, robot_yaw,
            length / 2.0, width / 2.0,
            obstacle.radius + safe_dist, range_max,
        )
        positive[visible] = np.minimum(positive[visible], obstacle_positive)
        overlap_exit[visible] = np.minimum(
            overlap_exit[visible], obstacle_overlap
        )
    fallback_obstacles.extend(
        obstacle for obstacle in obstacles
        if obstacle.shape != ObstacleShape.circle
    )

    fallback_static = []
    for geometry in static_obstacles:
        circular_boundary = _recognize_circular_boundary(geometry)
        if circular_boundary is None:
            fallback_static.append(geometry)
        else:
            wall_positive = _circular_wall_clearance(
                origin, directions, robot_yaw, length, width, safe_dist,
                circular_boundary[0], circular_boundary[1], range_max,
            )
            positive = np.minimum(positive, wall_positive)

    boundaries = build_numeric_configuration_boundaries(
        robot_yaw, fallback_obstacles, fallback_static,
        length, width, safe_dist
    )

    outside_segments = []
    inside_boundaries = []
    contact_found = False
    for vertices in boundaries:
        is_contact = _point_boundary_distance(origin, vertices) <= _GEOMETRY_EPS
        if is_contact:
            contact_found = True
        elif _point_in_convex_polygon(origin, vertices):
            inside_boundaries.append(vertices)
        else:
            outside_segments.append((vertices, np.roll(vertices, -1, axis=0)))

    # Batch all non-overlapping boundaries into one ray/segment calculation.
    # This is the dominant optimization for the enclosing static wall, which
    # otherwise consists of many independent swept edge pieces.
    if outside_segments:
        starts = np.concatenate([item[0] for item in outside_segments], axis=0)
        ends = np.concatenate([item[1] for item in outside_segments], axis=0)
        parameters = _ray_segment_parameters(
            origin, directions, starts, ends, range_max
        )
        forward = np.where(
            np.isfinite(parameters) & (parameters >= -_GEOMETRY_EPS),
            parameters, np.nan
        )
        positive = np.nanmin(forward, axis=1, initial=np.inf)

    if contact_found:
        positive = np.minimum(positive, 0.0)

    # Overlaps are rare during normal episodes.  Keep their directional
    # penetration calculation explicit and exact, while avoiding this loop for
    # the usual non-overlapping case.
    for vertices in inside_boundaries:
        starts = vertices
        ends = np.roll(vertices, -1, axis=0)
        parameters = _ray_segment_parameters(
            origin, directions, starts, ends, range_max
        )
        backward = np.where(
            np.isfinite(parameters) & (parameters <= _GEOMETRY_EPS),
            parameters, np.nan
        )
        forward_exit = np.nanmax(parameters, axis=1, initial=-np.inf)
        backward_exit = -np.nanmin(backward, axis=1, initial=np.inf)
        penetration = np.minimum(forward_exit, backward_exit)
        overlap_exit = np.minimum(
            overlap_exit,
            np.where(penetration > _GEOMETRY_EPS, penetration, np.inf),
        )

    result = np.full(len(directions), float(range_max), dtype=float)
    has_overlap = np.isfinite(overlap_exit)
    has_positive = np.isfinite(positive)
    result[has_positive] = np.minimum(positive[has_positive], range_max)
    result[has_overlap] = -np.minimum(overlap_exit[has_overlap], range_max)
    return result
