"""Procedural intervention on the existing synthetic training distribution.

No IR-SIM or MagRobot test episodes are used in the curriculum. Coordinates in L,
velocities in vmax. A track is an observed disc (cx,cy,vx,vy,r) in the current
ego frame with inertial velocity components. No future trajectory is supplied.
"""

from dataclasses import replace

import numpy as np

from ..envs.barn_env import OfficialBarnDynaEnv
from ..representation import Observation, far_polar_map, viability_field

_ANGLES = np.arange(12) * np.pi / 6
_UNIT = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=-1)


def track_scan(scan, tracks):
    """Replace moving ray hits by sampled tracked discs, retain local static rays."""
    if not len(tracks):
        return scan
    if (
        scan.obstacle_accel is not None
        or scan.obstacle_tube is not None
        or np.ndim(scan.safety_clearance)
    ):
        raise ValueError("Track fusion expects scalar clearance and no per-ray bounds")
    tracks = np.asarray(tracks, dtype=float)
    if (
        tracks.ndim != 2
        or tracks.shape[1] != 5
        or not np.isfinite(tracks).all()
        or np.any(tracks[:, 4] <= 0)
    ):
        raise ValueError("Expected finite [x,y,vx,vy,radius] disc tracks")
    keep = np.linalg.norm(scan.obstacle_velocity, axis=1) < 1.0e-7
    points = tracks[:, None, :2] + _UNIT * tracks[:, None, 4:5]
    return replace(
        scan,
        points=np.vstack((scan.points[keep], points.reshape(-1, 2))),
        obstacle_velocity=np.vstack(
            (
                scan.obstacle_velocity[keep],
                np.repeat(tracks[:, 2:4], len(_UNIT), axis=0),
            )
        ),
    )


def network_input(
    nav,
    model,
    footprint,
    aspect,
    dt,
    previous,
    min_v,
    *,
    grid_size: int = 11,
    include_backup_raw: bool = False,
    **field_kwargs,
):
    distance = np.linalg.norm(nav.goal)
    angle = np.arctan2(nav.goal[1], nav.goal[0])
    aux = np.r_[
        nav.velocity,
        distance,
        np.sin(angle),
        np.cos(angle),
        model.turn,
        model.acceleration,
        model.braking,
        model.angular_acceleration,
        model.linear_lag,
        model.angular_lag,
        aspect,
        dt,
        previous,
    ]
    field = viability_field(
        model,
        footprint,
        nav,
        grid_size=grid_size,
        steps_per_phase=12,
        terminal_hold=0.5,
        min_linear_command=min_v,
        **field_kwargs,
    )
    out = dict(
        field=field.channels.astype(np.float32),
        aux=aux.astype(np.float32),
        polar=far_polar_map(nav),
    )
    if include_backup_raw:
        out["backup_raw"] = field.backup_clearance
        if field.backup_zero_clearance is not None:
            out["backup_zero_raw"] = field.backup_zero_clearance
    return out


class CrossingCurriculum(OfficialBarnDynaEnv):
    """Matched teacher/student sensors. 'mix' retains the five v4 submodes;
    'target' varies near intersection timing, gaps, speed and negative examples.
    """

    def __init__(self, distribution):
        if distribution not in ("mix", "target"):
            raise ValueError(distribution)
        self.distribution = distribution
        super().__init__(
            barn_prob=0.0,
            crossing_prob=1.0,
            shape_dr=False,
            hard_dr=True,
            encoding="lidar_vel",
            forward_only_prob=0.25,
            delay_prob=0.0,
            dt_star_range=(0.08, 0.26),
            obs_vel_noise_std=0.0,
            obs_vel_dropout=0.0,
        )

    def _build_crossing_episode(self, rng):
        if self.distribution == "mix":
            return super()._build_crossing_episode(rng)
        self._world = None
        self._sim_time = 0.0
        self._syn_amp = self._syn_phase = np.empty((0, 2))
        self._syn_omega = np.empty((0, 1))
        # Draw time-to-intersection relative to nominal arrival rather than drawing
        # speed and position independently. Leave a clear lane through every wall.
        speed = rng.uniform(0.57, 1.0)
        half_width = max(self._aspect / 2 + 0.23, rng.uniform(0.58, 0.86))
        x = 1.0 + rng.uniform(1.38, 2.80)
        mode = rng.choice(
            ("empty", "early", "contested", "late", "double"),
            p=(0.10, 0.12, 0.48, 0.15, 0.15),
        )
        gates = [x, x + rng.uniform(2.0, 2.55)] if mode == "double" else [x]
        starts, velocities, radii, walls = [], [], [], []
        direction = rng.choice([-1, 1])
        left = -0.5
        for i, gate in enumerate(gates):
            radius = rng.uniform(0.20, 0.43)
            half_gap = radius + rng.uniform(0.10, 0.36)
            walls.append((left, gate - half_gap))
            left = gate + half_gap
            if mode == "empty":
                continue
            vy = rng.uniform(0.49, 1.5)
            delta = {"early": -0.95, "late": 1.15}.get(mode, 0.0)
            t = (gate - 1.0) / max(speed, 0.8) + delta + rng.uniform(-0.5, 0.5)
            sign = (-1) ** i * direction
            starts.append([gate, -sign * max(half_width + radius + 0.025, vy * t)])
            velocities.append([0.0, sign * vy])
            radii.append(radius)
        walls.append((left, 8.8))
        self._wall_centers = np.array(
            [[(a + b) / 2, k * (half_width + 0.33)] for a, b in walls for k in (-1, 1)]
        )
        self._wall_half = np.array(
            [[(b - a) / 2, 0.33] for a, b in walls for _ in range(2)]
        )
        self._syn_pos0 = np.array(starts).reshape(-1, 2)
        self._syn_vel = np.array(velocities).reshape(-1, 2)
        self._cyl_centers = self._syn_pos0.copy()
        self._cyl_radii = np.array(radii)
        self._state = np.array(
            [1.0, rng.uniform(-0.08, 0.08), rng.uniform(-0.09, 0.09), speed, 0.0]
        )
        self._goal = np.array([7.6, 0.0])
        return 20.0

    def sense(self, tracked):
        x, y, theta = self._state[:3]
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        pts, vel, *_ = self._lidar_scan()
        nav = Observation(
            pts,
            self._state[3:].copy(),
            (self._goal - [x, y]) @ rot,
            vel,
            self.safety_clearance,
        )
        if tracked:
            centers, radii, speeds, *_ = self._current_obstacles_norm()
            moving = (np.linalg.norm(speeds, axis=1) > 1.0e-7) & (
                np.linalg.norm(centers - [x, y], axis=1) < 6.0
            )
            tracks = np.c_[
                (centers[moving] - [x, y]) @ rot, speeds[moving] @ rot, radii[moving]
            ]
            nav = track_scan(nav, tracks)
        return nav
