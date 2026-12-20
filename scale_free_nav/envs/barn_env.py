"""Standalone pure-NumPy Gymnasium environment backed by official BARN (300 static)
and DynaBARN (60 dynamic) benchmark worlds.

Completely independent of IR-SIM and MagRobotNavGym so policies trained here can be
evaluated strictly ZERO-SHOT on both target simulators and physical robots.
"""

from collections import deque
from functools import lru_cache
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from shapely.geometry import box

from .._paths import ensure_simulators_on_path, resolve_barn_root
from ..capabilities import Capability, UNIVERSAL_RANGES, sample_universal_capability
from ..dynamics import DriveParameters
from ..geometry import PolygonFootprint
from ..representation import BACKUP_MODELS, Observation, far_polar_map, viability_field
from ..rl import NavigationReward, continuous_discount

_JACKAL_LENGTH = 0.42
_DYNA_VAL_WORLDS = (2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58)
_DYNA_TRAIN_WORLDS = tuple(i for i in range(60) if i not in _DYNA_VAL_WORLDS)
_BARN_VAL_WORLDS = tuple(i for i in range(0, 300, 5))
_BARN_TRAIN_WORLDS = tuple(i for i in range(300) if i % 5 != 0)


def _import_barn_loaders(barn_root: Path | None = None):
    ensure_simulators_on_path()
    from barn_loader import _barn_world as bw, _dyna_world as dw
    return bw, dw


@lru_cache(maxsize=None)
def _cached_barn_world(barn_root_str: str, index: int):
    if not barn_root_str:
        raise FileNotFoundError(
            "BARN dataset root is not configured. Pass barn_root=... or set BARN_ROOT "
            "(see simulators/barn_loader/README.md), or use synthetic Hard-DR mode "
            "(barn_prob=0.0, crossing_prob=1.0)."
        )
    root = Path(barn_root_str)
    worlds_dir = root / "worlds" / "BARN"
    if not worlds_dir.is_dir():
        raise FileNotFoundError(
            f"Official BARN worlds not found at {worlds_dir}. "
            "See simulators/barn_loader/README.md for setup instructions."
        )
    bw, _ = _import_barn_loaders(root)
    return bw.load_world(worlds_dir, index)


@lru_cache(maxsize=None)
def _cached_dyna_world(barn_root_str: str, index: int):
    if not barn_root_str:
        raise FileNotFoundError(
            "DynaBARN dataset root is not configured. Pass barn_root=... or set BARN_ROOT "
            "(see simulators/barn_loader/README.md), or use synthetic Hard-DR mode "
            "(barn_prob=0.0, crossing_prob=1.0)."
        )
    root = Path(barn_root_str)
    if not (root / "jackal_helper" / "worlds" / "DynaBARN").is_dir():
        raise FileNotFoundError(
            f"Official DynaBARN worlds not found under {root}/jackal_helper/worlds/DynaBARN. "
            "See simulators/barn_loader/README.md for setup instructions."
        )
    _, dw = _import_barn_loaders(root)
    return dw.load_world(root, index)


def sample_shape_footprint(rng: np.random.Generator, aspect: float, *, shape_dr: bool = True):
    """Sample a normalized (length ~ 1.0) polygon footprint.

    When shape_dr=False (pure Scale-Free Rectangle mode), supports the full 4:1 to 1:1
    rectangle aspect range [0.25, 1.00]. When shape_dr=True, mixes 75% rectangles with
    25% concave box-union shapes (strictly holding out T-shape and F-shape).
    Returns (PolygonFootprint, effective_aspect, shape_name).
    """
    if not shape_dr:
        a = float(np.clip(aspect, 0.25, 1.00))
        fp = PolygonFootprint(box(-0.5, -a / 2, 0.5, a / 2))
        return fp, a, "rectangle"
    a = float(np.clip(aspect, 0.28, 0.80))
    if rng.random() < 0.75:
        fp = PolygonFootprint(box(-0.5, -a / 2, 0.5, a / 2))
        return fp, a, "rectangle"

    family = str(rng.choice(("asymmetric_dual", "l_shape", "cross")))
    if family == "asymmetric_dual":
        # Wide-front OR wide-rear stepped body (breaks front-back symmetry)
        narrow = float(rng.uniform(0.28, 0.45))
        wide = float(rng.uniform(max(0.54, narrow + 0.14), 0.78))
        split = float(rng.uniform(-0.15, 0.15))
        if rng.random() < 0.5:
            # Rear-wide (wide tail, narrow nose)
            b1 = box(-0.5, -wide / 2, split, wide / 2)
            b2 = box(split, -narrow / 2, 0.5, narrow / 2)
        else:
            # Front-wide (wide nose, narrow tail)
            b1 = box(-0.5, -narrow / 2, split, narrow / 2)
            b2 = box(split, -wide / 2, 0.5, wide / 2)
        return PolygonFootprint(b1, b2), wide, "asymmetric_dual"

    if family == "l_shape":
        # Asymmetric concave L-shape (randomly mirrored in x and y)
        stem_w = float(rng.uniform(0.26, 0.40))
        arm_len = float(rng.uniform(0.28, 0.42))
        arm_reach = float(rng.uniform(0.55, 0.78))
        sx = 1.0 if rng.random() < 0.5 else -1.0
        sy = 1.0 if rng.random() < 0.5 else -1.0
        b1 = box(-0.5, -stem_w / 2, 0.5, stem_w / 2)
        x0, x1 = sorted((sx * (0.5 - arm_len), sx * 0.5))
        y0, y1 = sorted((0.0, sy * (arm_reach - stem_w / 2)))
        # Ensure arm extends beyond stem on one side
        if sy > 0:
            b2 = box(x0, -stem_w / 2, x1, max(stem_w / 2 + 0.14, arm_reach - stem_w / 2))
        else:
            b2 = box(x0, min(-stem_w / 2 - 0.14, -(arm_reach - stem_w / 2)), x1, stem_w / 2)
        fp = PolygonFootprint(b1, b2)
        bounds = np.asarray(fp._region.bounds).reshape(2, 2)
        eff_aspect = float(bounds[1, 1] - bounds[0, 1])
        return fp, min(eff_aspect, 0.85), "l_shape"

    # Cross / offset-bar (4 concave pockets)
    stem_w = float(rng.uniform(0.26, 0.38))
    bar_w = float(rng.uniform(0.22, 0.34))
    bar_span = float(rng.uniform(0.58, 0.80))
    cx = float(rng.uniform(-0.18, 0.18))
    b1 = box(-0.5, -stem_w / 2, 0.5, stem_w / 2)
    b2 = box(cx - bar_w / 2, -bar_span / 2, cx + bar_w / 2, bar_span / 2)
    return PolygonFootprint(b1, b2), bar_span, "cross"


class OfficialBarnDynaEnv(gym.Env):
    """High-speed pure-NumPy dimensionless navigation environment on official BARN + DynaBARN."""

    def __init__(
        self,
        barn_root: str | Path | None = None,
        *,
        encoding: str = "v2",
        split: str = "train",
        barn_prob: float = 0.50,
        crossing_prob: float = 0.0,
        shape_dr: bool = True,
        forward_only_prob: float = 0.50,
        delay_prob: float = 0.30,
        obs_vel_noise_std: float = 0.08,
        obs_vel_dropout: float = 0.20,
        lidar_beams: int = 32,
        backup_steps: int = 12,
        backup_model: str = "full",
        field_horizon: float = 0.8,
        clearance_scale: float = 0.15,
        terminal_hold: float = 0.5,
        beta: float = 0.1,
        goal_radius: float = 0.42,
        safety_clearance: float = 0.025,
        dt_physical: float = 0.1,
        dt_star_range: tuple[float, float] | None = None,
        hard_dr: bool = False,
        include_polar: bool = False,
        polar_bins: int = 64,
        polar_max_range: float = 12.0,
        grid_size: int = 11,
        split_static_dynamic: bool = False,
        dyn_const_buffer: float = 0.0,
        dyn_conformal_q: float = 0.0,
        obs_packet_age: float = 0.0,
        dt_ref_star: float = 0.15,
        dyn_conformal_t_cap: float | None = None,
        dyn_conformal_cap: float | None = None,
        seed: int = 4,
    ):
        super().__init__()
        if encoding not in ("v2", "lidar_vel"):
            raise ValueError(f"Unsupported encoding for OfficialBarnDynaEnv: {encoding}")
        if backup_model not in BACKUP_MODELS:
            raise ValueError(f"Unknown backup_model: {backup_model}")
        resolved_root = resolve_barn_root(barn_root)
        self.barn_root = str(resolved_root) if resolved_root is not None else ""
        self.encoding = encoding
        self.split = split
        self.barn_prob = float(barn_prob)
        self.crossing_prob = float(crossing_prob)
        self.shape_dr = bool(shape_dr)
        self.forward_only_prob = float(forward_only_prob)
        self.delay_prob = float(delay_prob)
        self.obs_vel_noise_std = float(obs_vel_noise_std)
        self.obs_vel_dropout = float(obs_vel_dropout)
        self.scan_size = int(lidar_beams)
        self.backup_steps = int(backup_steps)
        self.backup_model = backup_model
        self.field_horizon = float(field_horizon)
        self.clearance_scale = float(clearance_scale)
        self.terminal_hold = float(terminal_hold)
        self.beta = float(beta)
        self.goal_radius = float(goal_radius)
        self.safety_clearance = float(safety_clearance)
        self.dt_physical = float(dt_physical)
        self.dt_star_range = tuple(float(x) for x in dt_star_range) if dt_star_range is not None else None
        self.hard_dr = bool(hard_dr)
        self.include_polar = bool(include_polar)
        self.polar_bins = int(polar_bins)
        self.polar_max_range = float(polar_max_range)
        self.grid_size = int(grid_size)
        self.split_static_dynamic = bool(split_static_dynamic)
        self.field_channels = 5 if self.split_static_dynamic else 4
        self.dyn_const_buffer = float(dyn_const_buffer)
        self.dyn_conformal_q = float(dyn_conformal_q)
        self.obs_packet_age = float(obs_packet_age)
        self.dt_ref_star = float(dt_ref_star)
        self.dyn_conformal_t_cap = dyn_conformal_t_cap
        self.dyn_conformal_cap = dyn_conformal_cap
        self.reward_model = NavigationReward()

        self._ray_angles = np.linspace(-np.pi, np.pi, self.scan_size, endpoint=False)
        self._ray_cos = np.cos(self._ray_angles)
        self._ray_sin = np.sin(self._ray_angles)
        self._far_scan_size = max(64, self.scan_size)
        self._far_ray_angles = np.linspace(-np.pi, np.pi, self._far_scan_size, endpoint=False)
        self._far_ray_cos = np.cos(self._far_ray_angles)
        self._far_ray_sin = np.sin(self._far_ray_angles)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        spaces = {"aux": gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)}
        if encoding == "v2":
            spaces["field"] = gym.spaces.Box(
                -1.0, 1.0, shape=(self.field_channels, self.grid_size, self.grid_size), dtype=np.float32
            )
        else:
            spaces["scan"] = gym.spaces.Box(-np.inf, np.inf, shape=(self.scan_size, 4), dtype=np.float32)
        if self.include_polar:
            spaces["polar"] = gym.spaces.Box(-1.0, 1.0, shape=(4, self.polar_bins), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

        # Episode state initialized on reset
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(5, dtype=float)  # dimensionless [x*, y*, yaw, v*, w*]
        self._goal = np.zeros(2, dtype=float)   # dimensionless [gx*, gy*]
        self._drive = None
        self._phys = None
        self._fp = None
        self._aspect = 0.5
        self._shape_name = "rectangle"
        self._mode = "barn"
        self._is_barn = True
        self._world = None
        self._scale = 1.0
        self._mirror_x = 1.0
        self._tick = 0
        self._tick_step = 10
        self._vel_scale = 1.0
        self._sim_time = 0.0
        self._syn_pos0 = np.zeros((0, 2))
        self._syn_vel = np.zeros((0, 2))
        self._syn_amp = np.zeros((0, 2))
        self._syn_omega = np.zeros((0, 1))
        self._syn_phase = np.zeros((0, 2))
        self._ep_polar_range = self.polar_max_range
        self._ep_thin_polar = False
        self._last_nav_dense = None
        self._cyl_centers = np.zeros((0, 2))
        self._cyl_radii = np.zeros((0,))
        self._wall_centers = np.zeros((0, 2))
        self._wall_half = np.zeros((0, 2))
        self._min_v = -1.0
        self._delay_steps = 0
        self._cmd_queue = deque()
        self._drop_vel = False
        self._previous = np.zeros(2, dtype=float)
        self._dt_star = 0.15
        self._discount = 0.985
        self._max_steps = 200
        self._steps = 0
        self._goal_dist = 0.0
        self._done = True

    def _current_obstacles_norm(self, tick=None, sim_time=None):
        """Return dimensionless (cyl_centers, cyl_radii, cyl_vels, wall_centers, wall_half)."""
        if self._mode == "barn":
            vels = np.zeros_like(self._cyl_centers)
            return self._cyl_centers, self._cyl_radii, vels, self._wall_centers, self._wall_half
        if self._mode == "crossing":
            t_now = self._sim_time if sim_time is None else float(sim_time)
            if len(self._syn_pos0) == 0:
                return self._cyl_centers, self._cyl_radii, np.zeros_like(self._cyl_centers), self._wall_centers, self._wall_half
            pos = self._syn_pos0 + t_now * self._syn_vel
            vel = self._syn_vel
            if len(self._syn_amp) == len(self._syn_pos0) and np.any(self._syn_amp != 0.0):
                ph = self._syn_omega * t_now + self._syn_phase
                pos = pos + self._syn_amp * (np.sin(ph) - np.sin(self._syn_phase))
                vel = vel + self._syn_amp * self._syn_omega * np.cos(ph)
            return pos, self._cyl_radii, vel, self._wall_centers, self._wall_half
        tk = (self._tick if tick is None else tick) % len(self._world.positions)
        # Convert official DynaBARN world meters -> dimensionless L units
        pos = self._world.positions[tk] / self._scale
        vel = self._world.velocities[tk] * self._vel_scale
        if self._mirror_x < 0:
            pos = pos.copy()
            vel = vel.copy()
            pos[:, 0] *= -1.0
            vel[:, 0] *= -1.0
        return pos, self._cyl_radii, vel, self._wall_centers, self._wall_half

    def _build_crossing_episode(self, rng: np.random.Generator):
        """Purely dimensionless abstract dynamic-crossing, curved-crowd, wall-pinch, braking-corner & clutter worlds."""
        self._world = None
        self._sim_time = 0.0
        self._syn_amp = np.zeros((0, 2), dtype=float)
        self._syn_omega = np.zeros((0, 1), dtype=float)
        self._syn_phase = np.zeros((0, 2), dtype=float)
        if self.hard_dr:
            sub = str(rng.choice(
                ("fast_cut_in", "curved_spline_crowd", "diagonal_oncoming", "braking_corner", "narrow_clutter_pass"),
                p=[0.28, 0.30, 0.16, 0.12, 0.14],
            ))
        else:
            sub = str(rng.choice(
                ("fast_cut_in", "diagonal_oncoming", "braking_corner", "narrow_clutter_pass"),
                p=[0.35, 0.25, 0.20, 0.20],
            ))
        a = self._aspect
        # Corridor half-width safely scales with robot aspect ratio in L units
        min_hw = max(0.66, 0.50 * a + 0.32)
        direction = 1.0 if rng.random() < 0.5 else -1.0

        def make_wall_box(x0, x1, y0, y1):
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            hx, hy = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0)
            return [cx, cy], [hx, hy]

        wc, wh = [], []
        if sub == "fast_cut_in":
            hw = float(min_hw * rng.uniform(0.98 if self.hard_dr else 1.0, 1.32))
            gap_x = float(rng.uniform(2.7, 4.3))
            half_gap = float(rng.uniform(0.55, 0.85))
            # Top & bottom corridor walls with a side crossing gap
            for x0, x1 in ((0.0, gap_x - half_gap), (gap_x + half_gap, 8.8)):
                for y0, y1 in ((-hw - 0.6, -hw), (hw, hw + 0.6)):
                    c_xy, h_xy = make_wall_box(x0, x1, y0, y1)
                    wc.append(c_xy); wh.append(h_xy)
            # 1 or 2 fast perpendicular movers cutting across the gap
            n_m = 1 if rng.random() < (0.55 if self.hard_dr else 0.7) else 2
            pos0, vel0, rads = [], [], []
            v_hi = 1.40 if self.hard_dr else 1.15
            v_lo = 0.65 if self.hard_dr else 0.55
            for k in range(n_m):
                d_k = direction if k == 0 else -direction
                rad = float(rng.uniform(0.28, 0.42))
                vy = d_k * float(rng.uniform(v_lo, v_hi))
                vx = float(rng.uniform(-0.20, 0.20))
                # Start mover so it reaches centerline around when robot arrives
                mx = gap_x + (0.0 if k == 0 else float(rng.uniform(1.4, 2.5)))
                my = -d_k * float(rng.uniform(1.2, 2.5))
                pos0.append([mx, my]); vel0.append([vx, vy]); rads.append(rad)
            self._syn_pos0 = np.asarray(pos0, dtype=float)
            self._syn_vel = np.asarray(vel0, dtype=float)
            self._cyl_radii = np.asarray(rads, dtype=float)
            self._cyl_centers = self._syn_pos0.copy()
            init_v = float(rng.uniform(0.50 if self.hard_dr else 0.45, 0.95 if self.hard_dr else 0.90))
            self._state = np.array([1.0, float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.08, 0.08)), init_v, 0.0], dtype=float)
            self._goal = np.array([7.6, 0.0], dtype=float)
            ep_time = 22.0
        elif sub == "curved_spline_crowd":
            # Curved/accelerating crowd in a long corridor with wall-pinch movers -> teaches long-horizon 12L lane selection!
            hw = float(max(min_hw * 2.2, 2.4) * rng.uniform(1.0, 1.85))
            corridor_len = float(rng.uniform(11.5, 14.5))
            for y0, y1 in ((-hw - 0.6, -hw), (hw, hw + 0.6)):
                c_xy, h_xy = make_wall_box(-0.5, corridor_len + 1.5, y0, y1)
                wc.append(c_xy); wh.append(h_xy)
            n_m = int(rng.integers(5, 9))
            sx = 1.0
            sy = float(rng.uniform(-0.55 * hw, 0.55 * hw))
            gx = corridor_len
            gy = float(rng.uniform(-0.45 * hw, 0.45 * hw))
            pos0, vel0, amps, omegas, phases, rads = [], [], [], [], [], []
            for k in range(n_m):
                rad = float(rng.uniform(0.26, 0.48))
                for _ in range(12):
                    mx = float(rng.uniform(2.6, corridor_len + 0.5))
                    # Put 2 movers near corridor walls (wall-pinch) and rest across interior
                    if k < 2:
                        wall_side = 1.0 if (k == 0) else -1.0
                        my = wall_side * float(rng.uniform(max(0.2, hw - rad - 1.3), max(0.3, hw - rad - 0.35)))
                    else:
                        my = float(rng.uniform(-hw + rad + 0.25, hw - rad - 0.25))
                    if np.hypot(mx - sx, my - sy) >= rad + 1.35:
                        break
                vx = float(rng.uniform(-0.78, 0.20))
                vy = float(rng.uniform(-0.35, 0.35))
                # Smooth sinusoidal curvature/acceleration mimicking B-spline crowd trajectories
                ax = float(rng.uniform(0.10, 0.45)) * (1.0 if rng.random() < 0.5 else -1.0)
                ay = float(rng.uniform(0.22, 0.72)) * (1.0 if rng.random() < 0.5 else -1.0)
                w_freq = float(rng.uniform(0.28, 0.85))
                ph_xy = rng.uniform(-np.pi, np.pi, size=2)
                pos0.append([mx, my]); vel0.append([vx, vy])
                amps.append([ax, ay]); omegas.append([w_freq]); phases.append(ph_xy.tolist())
                rads.append(rad)
            self._syn_pos0 = np.asarray(pos0, dtype=float)
            self._syn_vel = np.asarray(vel0, dtype=float)
            self._syn_amp = np.asarray(amps, dtype=float)
            self._syn_omega = np.asarray(omegas, dtype=float)
            self._syn_phase = np.asarray(phases, dtype=float)
            self._cyl_radii = np.asarray(rads, dtype=float)
            self._cyl_centers = self._syn_pos0.copy()
            init_v = float(rng.uniform(0.25, 0.85))
            self._state = np.array([sx, sy, float(rng.uniform(-0.22, 0.22)), init_v, 0.0], dtype=float)
            self._goal = np.array([gx, gy], dtype=float)
            ep_time = 28.0
        elif sub == "diagonal_oncoming":
            hw = float(max(min_hw * 1.35, 1.05) * rng.uniform(0.95 if self.hard_dr else 1.0, 1.45))
            for y0, y1 in ((-hw - 0.5, -hw), (hw, hw + 0.5)):
                c_xy, h_xy = make_wall_box(0.0, 9.5, y0, y1)
                wc.append(c_xy); wh.append(h_xy)
            n_m = int(rng.integers(3 if self.hard_dr else 2, 6 if self.hard_dr else 5))
            pos0, vel0, rads = [], [], []
            for k in range(n_m):
                rad = float(rng.uniform(0.24, 0.42))
                mx = float(rng.uniform(3.2, 8.6))
                if self.hard_dr and k == 0:
                    # Force a wall-hugging oncoming mover
                    my = direction * max(0.0, hw - rad - float(rng.uniform(0.18, 0.55)))
                else:
                    my = float(rng.uniform(-hw + rad + 0.15, hw - rad - 0.15))
                vx = -float(rng.uniform(0.35, 0.95 if self.hard_dr else 0.85))
                vy = float(rng.uniform(-0.40 if self.hard_dr else -0.35, 0.40 if self.hard_dr else 0.35))
                pos0.append([mx, my]); vel0.append([vx, vy]); rads.append(rad)
            self._syn_pos0 = np.asarray(pos0, dtype=float)
            self._syn_vel = np.asarray(vel0, dtype=float)
            self._cyl_radii = np.asarray(rads, dtype=float)
            self._cyl_centers = self._syn_pos0.copy()
            init_v = float(rng.uniform(0.35, 0.85))
            self._state = np.array([1.0, float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.15, 0.15)), init_v, 0.0], dtype=float)
            self._goal = np.array([8.2, float(rng.uniform(-0.35, 0.35))], dtype=float)
            ep_time = 24.0
        elif sub == "braking_corner":
            hw = float(min_hw * rng.uniform(1.0, 1.25))
            corner_x = float(rng.uniform(3.2, 5.2))
            goal_y = direction * float(rng.uniform(2.6, 3.6))
            far_y = goal_y + direction * 1.1
            y_lo_out, y_hi_out = sorted((-direction * hw, -direction * (hw + 0.6)))
            wc.append(make_wall_box(0.0, corner_x + hw + 0.6, y_lo_out, y_hi_out)[0])
            wh.append(make_wall_box(0.0, corner_x + hw + 0.6, y_lo_out, y_hi_out)[1])
            y_lo_s, y_hi_s = sorted((-direction * hw, far_y))
            c1, h1 = make_wall_box(corner_x + hw, corner_x + hw + 0.6, y_lo_s, y_hi_s)
            wc.append(c1); wh.append(h1)
            y_lo_i, y_hi_i = sorted((direction * hw, far_y))
            c2, h2 = make_wall_box(0.0, corner_x - hw, y_lo_i, y_hi_i)
            wc.append(c2); wh.append(h2)
            self._syn_pos0 = np.zeros((0, 2), dtype=float)
            self._syn_vel = np.zeros((0, 2), dtype=float)
            self._cyl_radii = np.zeros((0,), dtype=float)
            self._cyl_centers = np.zeros((0, 2), dtype=float)
            init_v = float(rng.uniform(0.50, 0.95))
            self._state = np.array([1.0, float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1)), init_v, 0.0], dtype=float)
            self._goal = np.array([corner_x, goal_y], dtype=float)
            ep_time = 22.0
        else:
            # narrow_clutter_pass: open dimensionless arena with static pillars + crossing movers
            n_st = int(rng.integers(2, 6))
            n_mv = int(rng.integers(2, 5))
            sx, sy = 0.8, 0.0
            gx, gy = float(rng.uniform(6.5, 8.2)), float(rng.uniform(-1.2, 1.2))
            pos0, vel0, rads = [], [], []
            for _ in range(n_st * 6):
                if len(pos0) >= n_st:
                    break
                rad = float(rng.uniform(0.28, 0.52))
                mx = float(rng.uniform(2.0, gx - rad - 0.85))
                my = float(rng.uniform(-2.0, 2.0))
                if np.hypot(mx - sx, my - sy) < rad + 0.90 or np.hypot(mx - gx, my - gy) < rad + 0.85:
                    continue
                pos0.append([mx, my]); vel0.append([0.0, 0.0]); rads.append(rad)
            for _ in range(n_mv):
                rad = float(rng.uniform(0.22, 0.36))
                ang = float(rng.uniform(-np.pi, np.pi))
                spd = float(rng.uniform(0.35, 0.90))
                tx, ty = float(rng.uniform(2.5, 6.0)), float(rng.uniform(-1.2, 1.2))
                lead = float(rng.uniform(1.8, 3.2))
                mx, my = tx - lead * spd * np.cos(ang), ty - lead * spd * np.sin(ang)
                if np.hypot(mx - sx, my - sy) < rad + 1.1:
                    continue
                pos0.append([mx, my]); vel0.append([spd * np.cos(ang), spd * np.sin(ang)]); rads.append(rad)
            self._syn_pos0 = np.asarray(pos0, dtype=float).reshape(-1, 2)
            self._syn_vel = np.asarray(vel0, dtype=float).reshape(-1, 2)
            self._cyl_radii = np.asarray(rads, dtype=float)
            self._cyl_centers = self._syn_pos0.copy()
            self._state = np.array([sx, sy, float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.0, 0.55)), 0.0], dtype=float)
            self._goal = np.array([gx, gy], dtype=float)
            ep_time = 24.0

        self._wall_centers = np.asarray(wc, dtype=float).reshape(-1, 2) if wc else np.zeros((0, 2))
        self._wall_half = np.asarray(wh, dtype=float).reshape(-1, 2) if wh else np.zeros((0, 2))
        return ep_time

    def _body_clearance_exact(self, pose_xy, yaw, cyl_c, cyl_r, wall_c, wall_h):
        """Exact polygon-to-obstacles clearance in dimensionless L units (<=0 is collision)."""
        c, s = np.cos(yaw), np.sin(yaw)
        best = np.inf
        if len(cyl_c):
            d = cyl_c - pose_xy
            local = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
            # Filter nearby cylinders first for speed
            r2 = local[:, 0] ** 2 + local[:, 1] ** 2
            near = r2 <= (self._fp.circumradius + cyl_r + 1.5) ** 2
            if np.any(near):
                clr = self._fp.signed_distance(local[near]) - cyl_r[near]
                best = min(best, float(np.min(clr)))
        if len(wall_c):
            # Transform robot boundary vertices into world frame and test against axis-aligned wall boxes
            verts = self._fp._start  # (V, 2)
            vx = c * verts[:, 0] - s * verts[:, 1] + pose_xy[0]
            vy = s * verts[:, 0] + c * verts[:, 1] + pose_xy[1]
            # Distance from each vertex to each wall box
            dx = np.abs(vx[:, None] - wall_c[None, :, 0]) - wall_h[None, :, 0]
            dy = np.abs(vy[:, None] - wall_c[None, :, 1]) - wall_h[None, :, 1]
            d_vw = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)
            best = min(best, float(np.min(d_vw)))
        return best

    def _lidar_scan(self, *, dense: bool = False, range_max: float | None = None):
        """Exact vectorized 360-deg LiDAR in dimensionless L units."""
        pose_xy = self._state[:2]
        yaw = float(self._state[2])
        cyl_c, cyl_r, cyl_v, wall_c, wall_h = self._current_obstacles_norm()
        r_max = float(6.0 if range_max is None else range_max)
        range_min = 0.02

        if dense:
            n_b = self._far_scan_size
            r_ang = self._far_ray_angles
            r_cos = self._far_ray_cos
            r_sin = self._far_ray_sin
        else:
            n_b = self.scan_size
            r_ang = self._ray_angles
            r_cos = self._ray_cos
            r_sin = self._ray_sin

        angles = yaw + r_ang
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))  # (B, 2)
        best_dist = np.full(n_b, np.inf)
        hit_vel_world = np.zeros((n_b, 2), dtype=float)

        if len(cyl_c):
            delta = cyl_c - pose_xy  # (N, 2)
            norm_sq = np.sum(delta * delta, axis=-1)
            # Pre-filter cylinders within r_max + radius
            in_r = norm_sq <= (r_max + cyl_r + 0.1) ** 2
            if np.any(in_r):
                d_sub = delta[in_r]
                r_sub = cyl_r[in_r]
                v_sub = cyl_v[in_r]
                nsq_sub = norm_sq[in_r]
                along = dirs @ d_sub.T  # (B, M)
                radicand = r_sub[None, :] ** 2 - (nsq_sub[None, :] - along * along)
                reach = np.sqrt(np.maximum(radicand, 0.0))
                entry = along - reach
                leave = along + reach
                near = np.where((radicand >= 0.0) & (leave >= 0.0), np.where(entry >= 0.0, entry, leave), np.inf)
                idx = np.argmin(near, axis=1)
                dist = near[np.arange(n_b), idx]
                better = dist < best_dist
                best_dist = np.where(better, dist, best_dist)
                hit_vel_world[better] = v_sub[idx[better]]

        if len(wall_c):
            limits = wall_c - pose_xy  # (W, 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                left = (limits - wall_h)[None, :, :] / dirs[:, None, :]
                right = (limits + wall_h)[None, :, :] / dirs[:, None, :]
            t_in = np.minimum(left, right).max(axis=-1)
            t_out = np.maximum(left, right).min(axis=-1)
            w_dist = np.where((t_out >= t_in) & (t_out >= 0.0), np.where(t_in >= 0.0, t_in, t_out), np.inf)
            w_min = np.min(w_dist, axis=1)
            better = w_min < best_dist
            best_dist = np.where(better, w_min, best_dist)
            hit_vel_world[better] = 0.0

        hit = np.isfinite(best_dist) & (best_dist >= range_min) & (best_dist < r_max)
        ranges = np.where(hit, best_dist, r_max)
        pts_body = ranges[hit, None] * np.column_stack((r_cos[hit], r_sin[hit]))
        c, s = np.cos(yaw), np.sin(yaw)
        R_w2b = np.array([[c, s], [-s, c]])
        vels_body = hit_vel_world[hit] @ R_w2b.T
        if self._drop_vel:
            vels_body = np.zeros_like(vels_body)
        elif self.obs_vel_noise_std > 0.0 and len(vels_body) > 0:
            moving = np.linalg.norm(vels_body, axis=-1) > 1e-6
            if np.any(moving):
                vels_body = vels_body.copy()
                vels_body[moving] += self._rng.normal(0.0, self.obs_vel_noise_std, size=vels_body[moving].shape)
        return pts_body, vels_body, ranges, hit, r_max

    def _observe(self):
        c, s = np.cos(self._state[2]), np.sin(self._state[2])
        dg = self._goal - self._state[:2]
        g_body = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
        if self.include_polar:
            # Cast ONE 64-beam long-range scan; reuse exact ::2 near-field subset for DCSVF & full scan for teacher/polar!
            pts_f, vels_f, ranges_f, hit_f, _ = self._lidar_scan(dense=True, range_max=self._ep_polar_range)
            nav_dense = Observation(
                points=pts_f,
                velocity=self._state[3:].copy(),
                goal=g_body,
                obstacle_velocity=vels_f,
                safety_clearance=self.safety_clearance,
            )
            self._last_nav_dense = nav_dense
            # Subsample 32-beam near-field (<= 6.0 L) matching standard scan_size for DCSVF
            step_sub = max(1, self._far_scan_size // self.scan_size)
            ranges_sub = ranges_f[::step_sub]
            hit_sub = hit_f[::step_sub] & (ranges_sub < 6.0)
            ranges = np.where(hit_sub, ranges_sub, 6.0)
            range_max = 6.0
            # Map dense hit vectors to full array so ::step_sub preserves exact noisy velocities
            vel_full = np.zeros((self._far_scan_size, 2), dtype=float)
            vel_full[hit_f] = vels_f
            pts = ranges[hit_sub, None] * np.column_stack((self._ray_cos[hit_sub], self._ray_sin[hit_sub]))
            vels = vel_full[::step_sub][hit_sub]
            hit = hit_sub
            if self._ep_thin_polar:
                # Sensor-resolution DR: simulate 32-beam sensor (like IR-SIM) inside 64-bin polar map
                pts_pol = ranges_sub[hit_f[::step_sub], None] * np.column_stack((
                    self._ray_cos[hit_f[::step_sub]], self._ray_sin[hit_f[::step_sub]]
                ))
                nav_pol = Observation(
                    points=pts_pol,
                    velocity=self._state[3:].copy(),
                    goal=g_body,
                    obstacle_velocity=vel_full[::step_sub][hit_f[::step_sub]],
                    safety_clearance=self.safety_clearance,
                )
            else:
                nav_pol = nav_dense
            polar = far_polar_map(nav_pol, n_bins=self.polar_bins, max_range=self.polar_max_range)
        else:
            pts, vels, ranges, hit, range_max = self._lidar_scan()
            self._last_nav_dense = None
            polar = None

        nav = Observation(
            points=pts,
            velocity=self._state[3:].copy(),
            goal=g_body,
            obstacle_velocity=vels,
            safety_clearance=self.safety_clearance,
        )
        dist = float(np.linalg.norm(g_body))
        heading = float(np.arctan2(g_body[1], g_body[0]))
        m = self._drive
        aux = np.r_[
            nav.velocity, dist, np.sin(heading), np.cos(heading),
            m.turn, m.acceleration, m.braking, m.angular_acceleration,
            m.linear_lag, m.angular_lag, self._aspect, self._dt_star, self._previous,
        ].astype(np.float32)
        lidar_clr = float(np.min(self._fp.signed_distance(pts) - self.safety_clearance, initial=np.inf))

        if self.encoding == "lidar_vel":
            scan = np.zeros((self.scan_size, 4), dtype=np.float32)
            scan[:, 0] = ranges / range_max
            scan[hit, 1:3] = vels
            scan[:, 3] = hit
            obs_out = {"aux": aux, "scan": scan}
        else:
            field = viability_field(
                m, self._fp, nav, grid_size=self.grid_size,
                horizon=self.field_horizon, steps_per_phase=self.backup_steps,
                clearance_scale=self.clearance_scale, backup_model=self.backup_model,
                terminal_hold=self.terminal_hold, min_linear_command=self._min_v,
                dyn_const_buffer=self.dyn_const_buffer,
                dyn_conformal_q=self.dyn_conformal_q,
                obs_packet_age=self.obs_packet_age,
                dt_ref_star=self.dt_ref_star,
                dyn_conformal_t_cap=self.dyn_conformal_t_cap,
                dyn_conformal_cap=self.dyn_conformal_cap,
                split_static_dynamic=self.split_static_dynamic,
            )
            obs_out = {"aux": aux, "field": field.channels.astype(np.float32)}
        if self.include_polar:
            obs_out["polar"] = polar
        return obs_out, dist, lidar_clr

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        options = options or {}

        # 1. Sample dimensionless capability & shape
        cap: Capability = options.get("capability") or sample_universal_capability(rng)
        self._phys = cap.drive_parameters()
        self._drive = self._phys.dimensionless()
        eff_aspect = float(options.get("aspect", cap.aspect))
        if "custom_footprint" in options:
            self._fp, self._aspect, self._shape_name = options["custom_footprint"]
        else:
            self._fp, self._aspect, self._shape_name = sample_shape_footprint(
                rng, eff_aspect, shape_dr=options.get("shape_dr", self.shape_dr)
            )
        if self.dt_star_range is not None and "dt_star" not in options:
            lo_dt, hi_dt = self.dt_star_range
            # Log-uniform sampling spans microrobot (0.033), IR-SIM (0.13), and 2 m/s Jackal (0.476) evenly
            self._dt_star = float(np.exp(rng.uniform(np.log(max(lo_dt, 1e-3)), np.log(max(hi_dt, lo_dt + 1e-3)))))
        else:
            self._dt_star = float(options.get("dt_star", self.dt_physical / self._phys.time_scale))
        self._discount = float(continuous_discount(self.beta, self._dt_star))
        if "min_linear_command" in options:
            self._min_v = float(options["min_linear_command"])
        elif self.forward_only_prob > 0.0 and rng.random() < self.forward_only_prob:
            self._min_v = 0.0
        elif self.dt_star_range is not None and rng.random() < 0.35:
            # Asymmetric reverse (e.g., Jackal -0.25 to -0.60)
            self._min_v = float(rng.uniform(-0.65, -0.20))
        else:
            self._min_v = -1.0
        self._delay_steps = int(options.get(
            "command_delay_steps",
            1 if (self.delay_prob > 0.0 and rng.random() < self.delay_prob) else 0,
        ))
        self._cmd_queue = deque([np.zeros(2, dtype=float) for _ in range(self._delay_steps)])
        self._drop_vel = bool(
            options.get("drop_vel", self.obs_vel_dropout > 0.0 and rng.random() < self.obs_vel_dropout)
        )
        # Sensor range & beam-count DR for far_polar_map (handles both 32-beam/6L IR-SIM and 96-100-beam/12L+ Jackal/MagRobot!)
        if self.include_polar and self.hard_dr and self.split == "train":
            self._ep_polar_range = 6.0 if (rng.random() < 0.25) else self.polar_max_range
            self._ep_thin_polar = bool(rng.random() < 0.25)
        else:
            self._ep_polar_range = self.polar_max_range
            self._ep_thin_polar = False
        self._previous = np.zeros(2, dtype=float)

        # 2. Sample official BARN static local segment, official DynaBARN dynamic episode,
        #    or abstract dimensionless crossing/cut-in episode
        mode = options.get("mode")
        if mode is None:
            u_mode = float(rng.random())
            if u_mode < self.barn_prob:
                mode = "barn"
            elif u_mode < self.barn_prob + self.crossing_prob:
                mode = "crossing"
            else:
                mode = "dyna"
        self._mode = str(mode)
        self._is_barn = (self._mode == "barn")
        self._mirror_x = -1.0 if rng.random() < 0.5 else 1.0

        if self._mode == "crossing":
            episode_time = self._build_crossing_episode(rng)
        elif self._mode == "barn":
            pool = _BARN_TRAIN_WORLDS if self.split == "train" else _BARN_VAL_WORLDS
            w_idx = int(options.get("world_index", rng.choice(pool)))
            w = _cached_barn_world(self.barn_root, w_idx)
            self._world = w
            # Scale BARN coordinates proportionally to robot footprint width so wider/non-convex
            # robots stay physically navigable (official BARN was built for 0.33m-wide Jackal -> aspect 0.786,
            # length 0.42m). Using width_ratio ensures tight-but-solvable passages without wedging!
            width_ratio = max(1.0, self._aspect / 0.55)
            extra = float(rng.uniform(1.10, 1.32)) if self._shape_name != "rectangle" else float(rng.uniform(0.95, 1.28))
            self._scale = _JACKAL_LENGTH / (width_ratio * extra)
            self._cyl_centers = w.centers / self._scale
            if self._mirror_x < 0:
                self._cyl_centers = self._cyl_centers.copy()
                self._cyl_centers[:, 0] *= -1.0
            self._cyl_radii = w.radii / self._scale
            self._wall_centers = np.zeros((0, 2))
            self._wall_half = np.zeros((0, 2))

            # Sample a clean local sub-goal segment along the official BARN Dijkstra path
            route = w.navigation_path  # (M, 3)
            placed = False
            for _ in range(40):
                i0 = int(rng.integers(0, max(1, len(route) - 25)))
                hi = max(23, min(46, len(route) - i0))
                seg_len = int(rng.integers(22, hi))
                i1 = min(len(route) - 1, i0 + seg_len)
                p0 = route[i0, :2] / self._scale
                p1 = route[i1, :2] / self._scale
                yaw0 = float(route[i0, 2])
                if self._mirror_x < 0:
                    p0 = np.array([-p0[0], p0[1]])
                    p1 = np.array([-p1[0], p1[1]])
                    yaw0 = float(np.pi - yaw0)
                full_turn = bool(rng.random() < 0.25)
                yaw0 += float(rng.uniform(-np.pi, np.pi) if full_turn else rng.uniform(-0.45, 0.45))
                yaw0 = float((yaw0 + np.pi) % (2 * np.pi) - np.pi)
                clr = self._body_clearance_exact(
                    p0, yaw0, self._cyl_centers, self._cyl_radii, self._wall_centers, self._wall_half
                )
                if clr >= 0.12 and np.linalg.norm(p1 - p0) >= 3.5:
                    init_v = float(rng.uniform(0.45, 0.85)) if ((not full_turn) and clr >= 0.28 and rng.random() < 0.35) else 0.0
                    self._state = np.array([p0[0], p0[1], yaw0, init_v, 0.0], dtype=float)
                    self._goal = p1.copy()
                    placed = True
                    break
            if not placed:
                p0 = route[0, :2] / self._scale
                p1 = route[min(30, len(route) - 1), :2] / self._scale
                yaw0 = float(route[0, 2])
                if self._mirror_x < 0:
                    p0 = np.array([-p0[0], p0[1]])
                    p1 = np.array([-p1[0], p1[1]])
                    yaw0 = float(np.pi - yaw0)
                self._state = np.array([p0[0], p0[1], yaw0, 0.0, 0.0], dtype=float)
                self._goal = p1.copy()
            episode_time = 24.0
        else:
            pool = _DYNA_TRAIN_WORLDS if self.split == "train" else _DYNA_VAL_WORLDS
            w_idx = int(options.get("world_index", rng.choice(pool)))
            w = _cached_dyna_world(self.barn_root, w_idx)
            self._world = w
            self._scale = _JACKAL_LENGTH * float(rng.uniform(0.95, 1.35))
            self._cyl_radii = w.radii / self._scale
            self._wall_centers = w.wall_centers / self._scale
            self._wall_half = w.wall_half / self._scale
            if self._mirror_x < 0:
                self._wall_centers = self._wall_centers.copy()
                self._wall_centers[:, 0] *= -1.0
            # Scale obstacle playback speed into dimensionless [0.25, 0.90] range
            time_ratio = float(rng.uniform(0.55, 1.25))
            self._tick_step = max(2, int(round(10 * time_ratio)))
            # Dimensionless obstacle velocity = (v_world / scale) * (dt_world / dt_star)
            dt_world_per_step = self._tick_step * 0.01
            self._vel_scale = (dt_world_per_step / self._dt_star) / self._scale

            placed = False
            for _ in range(50):
                self._tick = int(rng.integers(0, len(w.positions) // 2))
                sx = float(rng.uniform(-3.0, 10.5)) / self._scale
                sy = float(rng.uniform(-3.5, 3.5)) / self._scale
                dist_g = float(rng.uniform(4.5, 8.5))
                ang_g = float(rng.uniform(-np.pi, np.pi))
                gx = float(np.clip(sx + dist_g * np.cos(ang_g), -8.5 / self._scale, 10.5 / self._scale))
                gy = float(np.clip(sy + dist_g * np.sin(ang_g), -3.8 / self._scale, 3.8 / self._scale))
                if np.hypot(gx - sx, gy - sy) < 4.0:
                    continue
                if self._mirror_x < 0:
                    sx, gx = -sx, -gx
                yaw0 = float(np.arctan2(gy - sy, gx - sx) + rng.uniform(-0.8, 0.8))
                yaw0 = float((yaw0 + np.pi) % (2 * np.pi) - np.pi)
                cyl_c, cyl_r, _, wall_c, wall_h = self._current_obstacles_norm()
                clr = self._body_clearance_exact(np.array([sx, sy]), yaw0, cyl_c, cyl_r, wall_c, wall_h)
                if clr >= 0.18:
                    init_v = float(rng.uniform(0.0, 0.5)) if rng.random() < 0.35 else 0.0
                    self._state = np.array([sx, sy, yaw0, init_v, 0.0], dtype=float)
                    self._goal = np.array([gx, gy], dtype=float)
                    placed = True
                    break
            if not placed:
                self._tick = 0
                sx, sy = (10.5 / self._scale) * self._mirror_x, 0.0
                gx, gy = (3.0 / self._scale) * self._mirror_x, 0.0
                yaw0 = np.pi if self._mirror_x > 0 else 0.0
                self._state = np.array([sx, sy, yaw0, 0.0, 0.0], dtype=float)
                self._goal = np.array([gx, gy], dtype=float)
            episode_time = 26.0

        self._max_steps = int(np.ceil(episode_time / self._dt_star))
        self._steps = 0
        self._done = False
        obs, self._goal_dist, _ = self._observe()
        return obs, {
            "discount": self._discount,
            "is_static_course": self._is_barn,
            "shape_name": self._shape_name,
            "min_linear_command": self._min_v,
        }

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset the environment after an episode")
        action = np.asarray(action, dtype=float)
        executed = np.array(
            [np.clip(action[0], self._min_v, 1.0), np.clip(action[1], -1.0, 1.0)],
            dtype=float,
        )
        if self._delay_steps > 0:
            self._cmd_queue.append(executed)
            applied = self._cmd_queue.popleft()
        else:
            applied = executed

        # 4-substep exact dimensionless dynamics + exact non-convex polygon collision check
        substeps = 4
        dt_sub = self._dt_star / substeps
        collided = False
        st = self._state.copy()
        for k in range(1, substeps + 1):
            st = self._drive.step(st, applied, dt_sub)
            st[2] = float((st[2] + np.pi) % (2 * np.pi) - np.pi)
            sub_tick = self._tick + int(round(self._tick_step * (k / substeps)))
            sub_time = self._sim_time + k * dt_sub
            cyl_c, cyl_r, _, wall_c, wall_h = self._current_obstacles_norm(tick=sub_tick, sim_time=sub_time)
            clr = self._body_clearance_exact(st[:2], float(st[2]), cyl_c, cyl_r, wall_c, wall_h)
            if clr <= 0.0:
                collided = True
                break
        self._state = st
        if self._mode == "dyna":
            self._tick += self._tick_step
        elif self._mode == "crossing":
            self._sim_time += self._dt_star

        previous = self._previous
        self._previous = executed.copy()
        self._steps += 1
        obs, dist, lidar_clr = self._observe()
        reached = bool(dist <= self.goal_radius and not collided)
        reward = self.reward_model.evaluate(
            dt=self._dt_star, progress=self._goal_dist - dist, clearance=lidar_clr,
            reached=reached, collided=collided, command=executed, previous_command=previous,
        )
        # Mild anti-stall shaping when far from goal to prevent passive freezing under forward-only + non-convex DR
        if (not reached) and (not collided) and dist > 0.75 and abs(self._state[3]) < 0.08:
            reward -= 0.04 * self._dt_star
        self._goal_dist = dist
        terminated = collided or reached
        truncated = self._steps >= self._max_steps and not terminated
        self._done = terminated or truncated
        return obs, reward, terminated, truncated, {
            "is_success": reached,
            "collision": collided,
            "discount": self._discount,
            "clearance": lidar_clr,
            "goal_distance": dist,
            "is_static_course": self._is_barn,
            "shape_name": self._shape_name,
        }
