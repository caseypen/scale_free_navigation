"""Ablate track geometry, visibility, velocity and packet age separately.

The upstream tracker is simulated. A delayed packet is transformed from its
acquisition pose to the current ego frame using odometry. Any extrapolation
uses the packet velocity only. The controller never receives future motion.
"""

from collections import deque
from dataclasses import replace

import numpy as np
import shapely

from .crossings import track_scan


def _rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _pose(inner):
    x, y, yaw = inner.robot.state.ravel()[:3]
    length = inner.drive.parameters.length
    return np.array([x / length, y / length, yaw])


def tracked_discs(inner):
    """Current positions, radii and inertial velocities of moving discs in body axes."""
    x, y, yaw = inner.robot.state.ravel()[:3]
    rot = _rotation(yaw)
    phys = inner.drive.parameters
    rows = []
    for b in inner.simulator.obstacle_list:
        if not b.static:
            center = (b.state.ravel()[:2] - [x, y]) @ rot / phys.length
            if np.linalg.norm(center) <= 6.0:
                rows.append(
                    np.r_[
                        center,
                        b.velocity_xy.ravel()[:2] @ rot / phys.v_max,
                        b.radius / phys.length,
                    ]
                )
    return np.asarray(rows).reshape(-1, 5)


def endpoint_scan(inner, scan, *, omit_limit=True):
    """Use velocities only at actual ray endpoints on a current moving boundary.

    IR-SIM's legacy line-distance association uses two absolute metre thresholds.
    This auxiliary simulator measurement has tolerances in L. It exposes no
    additional points, IDs, occluded velocities or future motion.
    """
    x, y, yaw = inner.robot.state.ravel()[:3]
    phys = inner.drive.parameters
    rot = _rotation(yaw)
    xy = (scan.points @ rot.T) * phys.length + [x, y]
    endpoints = shapely.points(xy)
    velocity = np.zeros_like(scan.points)
    for b in inner.simulator.obstacle_list:
        if not b.static:
            on_edge = (
                shapely.distance(endpoints, b.geometry.boundary) <= 1.0e-7 * phys.length
            )
            velocity[on_edge] = b.velocity_xy.ravel()[:2] @ rot / phys.v_max
    if omit_limit:
        # The study lidar is centred. Reject no-return beams perturbed by roundoff.
        limit = inner.robot.get_lidar_scan()["range_max"] / phys.length
        valid = np.linalg.norm(scan.points, axis=1) < limit - 1.0e-8
        return replace(
            scan, points=scan.points[valid], obstacle_velocity=velocity[valid]
        )
    return replace(scan, obstacle_velocity=velocity)


def detected_discs(scan, tracks):
    """Require a moving ray hit before revealing the corresponding tracked disc.

    Allow 0.05 L for the simulator's polygonal approximation to the circle.
    Matching also requires the instantaneous velocity code to agree.
    """
    detected = []
    for disc in tracks:
        on_boundary = (
            np.abs(np.linalg.norm(scan.points - disc[:2], axis=1) - disc[4]) < 0.05
        )
        matches = np.linalg.norm(scan.obstacle_velocity - disc[2:4], axis=1) < 0.005
        moving = np.linalg.norm(scan.obstacle_velocity, axis=1) > 1.0e-7
        if np.any(on_boundary & matches & moving):
            detected.append(disc)
    return np.asarray(detected).reshape(-1, 5)


def transform_tracks(tracks, origin, now, extrapolate=0.0):
    """Row-vector transform between normalized poses, with optional CV age in T*."""
    result = tracks.copy()
    to_world = _rotation(origin[2]).T
    to_ego = _rotation(now[2])
    result[:, :2] = (tracks[:, :2] @ to_world + origin[:2] - now[:2]) @ to_ego
    result[:, 2:4] = tracks[:, 2:4] @ to_world @ to_ego
    result[:, :2] += result[:, 2:4] * extrapolate
    return result


SENSORS = (
    "visible",
    "tracked",
    "ray_pos",
    "disc_hit",
    "track_pos",
    "predicted",
    "degraded",
    "repaired",
    "endpoint",
    "exact_visible",
    "exact_ray_pos",
    "exact_disc_hit",
    "exact_tracked",
    "exact_track_pos",
    "exact_degraded",
    "exact_repaired",
    "exact_predicted",
    "exact_jitter",
    "exact_loss",
)


class TrackSensor:
    """A causal, timestamped tracker with optional noise and packet loss.

    degraded and repaired share the same 20% loss and Gaussian noise draws
    (0.02 L on position, 0.05 vmax on velocity). Retain the last good
    packet for up to four extra holds. Fall back to raw rays when unavailable.
    """

    def __init__(self, kind, delay, seed):
        if kind not in SENSORS or delay < 0:
            raise ValueError("Invalid sensor mode or packet age")
        self.correct = kind.startswith("exact_") or kind == "endpoint"
        self.omit_limit = kind != "endpoint"
        self.kind = kind.removeprefix("exact_") if kind != "endpoint" else "visible"
        self.delay = delay
        self.buffer = deque(maxlen=delay + 5)
        self.rng = np.random.default_rng(seed + 9_000_000)
        self.packet_ticks = None
        self.received = None

    def observe(self, inner, scan):
        self.packet_ticks = None
        self.received = None
        if self.correct:
            scan = endpoint_scan(inner, scan, omit_limit=self.omit_limit)
        if self.kind == "visible":
            return scan
        if self.kind == "ray_pos":
            return replace(
                scan, obstacle_velocity=np.zeros_like(scan.obstacle_velocity)
            )
        rows = tracked_discs(inner)
        if self.kind == "disc_hit":
            return track_scan(scan, detected_discs(scan, rows))
        if self.kind == "track_pos":
            view = track_scan(scan, rows)
            return replace(
                view, obstacle_velocity=np.zeros_like(view.obstacle_velocity)
            )
        pose = _pose(inner)
        lost = False
        if self.kind in ("degraded", "repaired", "jitter", "loss"):
            # Consume identical RNG draws even if only one effect is enabled.
            lost = self.rng.random() < 0.20 and self.kind != "jitter"
            # A fixed number of draws keeps loss schedules paired across methods.
            noise = self.rng.normal(size=(max(32, len(rows)), 4))
            if self.kind != "loss":
                rows[:, :4] += noise[: len(rows)] * [0.02, 0.02, 0.05, 0.05]
        self.buffer.append(None if lost else (pose, rows))
        for ticks in range(self.delay, len(self.buffer)):
            packet = self.buffer[-1 - ticks]
            if packet is None:
                continue
            old_pose, old_rows = packet
            self.packet_ticks = ticks
            if not ticks:
                self.received = old_rows
                return track_scan(scan, old_rows)
            age = (
                ticks * inner.dt
                if self.kind in ("predicted", "repaired", "jitter", "loss")
                else 0.0
            )
            self.received = transform_tracks(old_rows, old_pose, pose, age)
            return track_scan(scan, self.received)
        return scan
