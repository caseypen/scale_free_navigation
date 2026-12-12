"""Metre-valued covering disks and independent exact rectangle clearance."""

import numpy as np
from shapely.geometry import LineString, Polygon

from mag_robot_nav.envs.config import ObstacleShape


def covering_wall_disks(static_obstacles, spacing_m):
    """Cover every segment, including its endpoints, by midpoint disks.

    Arena polygons in this simulator represent walls, not filled forbidden
    interiors. A cell of length ell is covered by a radius ell/2 disk.
    """
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Wall spacing must be positive metres")
    centers, radii = [], []
    for geometry in static_obstacles:
        if isinstance(geometry, Polygon):
            coords = np.asarray(geometry.exterior.coords) * 1e-3
        elif isinstance(geometry, LineString):
            coords = np.asarray(geometry.coords) * 1e-3
        else:
            raise ValueError("Unsupported static geometry")
        for start, end in zip(coords[:-1], coords[1:]):
            length = np.linalg.norm(end - start)
            count = max(1, int(np.ceil(length / spacing_m)))
            fractions = (np.arange(count) + .5) / count
            centers.extend(start + fractions[:, None] * (end - start))
            radii.extend([length / (2 * count)] * count)
    return np.asarray(centers, dtype=float).reshape(-1, 2), np.asarray(radii)


def body_obstacles(env, wall_centers, wall_radii):
    """Oracle full-map geometry for the static rectangle transfer experiment."""
    centers, radii = [wall_centers], [wall_radii]
    if env.obstacles:
        if any(o.shape != ObstacleShape.circle or o.vx != 0 or o.vy != 0
               for o in env.obstacles):
            raise ValueError("This first experiment supports stationary circles only")
        centers.append(np.array([[o.x, o.y] for o in env.obstacles]) * 1e-3)
        radii.append(np.array([o.radius for o in env.obstacles]) * 1e-3)
    world = np.concatenate(centers)
    delta = world - np.array([env.robot.x, env.robot.y]) * 1e-3
    c, s = np.cos(env.robot.yaw), np.sin(env.robot.yaw)
    body = delta @ np.array([[c, -s], [s, c]])
    return body, np.concatenate(radii)


def rectangle_clearance_mm(env, x, y, yaw):
    """True rectangle-to-circle / wall distance, independent of covering disks.

    Negative circle clearance means overlap; a wall crossing gives zero. Both
    are collisions under the experiment's positive required clearance.
    """
    half = np.array([env.robot_length, env.robot_width]) / 2
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    local = np.array([[-half[0], -half[1]], [half[0], -half[1]],
                      [half[0], half[1]], [-half[0], half[1]]])
    footprint = Polygon(local @ rotation.T + [x, y])
    distances = [footprint.distance(o.exterior if isinstance(o, Polygon) else o)
                 for o in env.static_obstacles]
    for obstacle in env.obstacles:
        if obstacle.shape != ObstacleShape.circle:
            raise ValueError("Only circle obstacles supported")
        z = (np.array([obstacle.x, obstacle.y]) - [x, y]) @ rotation
        distance = np.linalg.norm(z - np.clip(z, -half, half)) - obstacle.radius
        distances.append(float(distance))
    return min(distances, default=float("inf"))
