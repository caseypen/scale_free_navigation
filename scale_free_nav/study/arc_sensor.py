"""Two-scan local velocity estimate on circular obstacles in MagRobotNavGym.

No landmark IDs, world coordinates or object velocities. Units are mm and s.
Assumes 96 ideal rays, disc obstacles and measured body odometry. The current
velocity is used for the last hold because this simulator uses end-speed Euler.
"""

import numpy as np


def arcs(points, hit):
    """Circle centers from consecutive triplets, keeping only near faces."""
    a, b, c = np.roll(points, 1, axis=0), points, np.roll(points, -1, axis=0)
    x, y = b - a, c - b
    det = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    keep = hit & np.roll(hit, 1) & np.roll(hit, -1) & (np.abs(det) > 1.0e-6)
    x, y, b, det = x[keep], y[keep], b[keep], det[keep]
    # Dot products of the unknown center offset with the two chords.
    first, second = -0.5 * np.sum(x * x, axis=1), 0.5 * np.sum(y * y, axis=1)
    offset = (
        np.column_stack(
            (first * y[:, 1] - second * x[:, 1], second * x[:, 0] - first * y[:, 0])
        )
        / det[:, None]
    )
    radius = np.linalg.norm(offset, axis=1)
    keep = (np.sum(offset * b, axis=1) > 0) & (radius > 0.1) & (radius < 8.0)
    return np.column_stack((b + offset, radius))[keep]


def previous_in_body(points, robot, dt):
    """Rotate translated points using only the previous hold's measured twist."""
    yaw = robot.vw * dt
    c, s = np.cos(yaw), np.sin(yaw)
    return (points - dt * np.array([robot.vx, robot.vy])) @ np.array([[c, -s], [s, c]])


class ArcVelocity:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = np.empty((0, 3))

    def update_and_estimate(self, env, query_pts_body):
        laser = np.asarray(env.laser_data)
        ids = np.linspace(0, len(laser), 96, endpoint=False, dtype=int)
        r = laser[ids]
        ok = np.isfinite(r) & (r >= 0.0) & (r < env.laser_max - 1.0e-6)
        a = np.deg2rad(-90.0 + 360.0 * ids / len(laser))
        pts = np.where(ok, r, 0.0)[:, None] * np.column_stack((np.cos(a), np.sin(a)))
        cur = arcs(pts, ok)
        prev, self.prev = self.prev, cur
        result = np.zeros_like(query_pts_body, dtype=float)
        if not len(prev) or not len(cur) or not len(result):
            return result
        delta = cur[:, None, :2] - previous_in_body(prev[:, :2], env.robot, env.dt)
        dr = cur[:, None, 2] - prev[None, :, 2]
        d2 = np.sum(delta * delta, axis=-1) + dr * dr
        idx = d2.argmin(axis=1)
        valid = d2[np.arange(len(cur)), idx] <= (0.8 * env.dt) ** 2
        if valid.any():
            circles = cur[valid]
            velocity = delta[valid, idx[valid]] / env.dt
            residual = abs(
                np.linalg.norm(query_pts_body[:, None, :] - circles[:, :2], axis=-1)
                - circles[:, 2]
            )
            near = residual.min(axis=1) < 0.025
            result[near] = velocity[residual[near].argmin(axis=1)]
        return result
