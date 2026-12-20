"""Zero-shot & fine-tuning adapter for Zhou's 6.0 mm MagRobotNavGym simulator.

Observation modes (all expressed in the current body frame):
  - Pure Range-Only mode (`vel_mode="none"`)
  - Pure 2-frame ego-centric scan-difference estimator (`vel_mode="scan_diff"`)
  - External tracker velocities assigned to current visible hits (`vel_mode="known"`)
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
from shapely.geometry import box

from .._paths import MAG_CONFIG_BASE, MAG_CONFIG_ORIG, ensure_simulators_on_path
from ..capabilities import UNIVERSAL_RANGES
from ..dwa import PhysicalDWA
from ..dynamics import DriveParameters
from ..flow_policy import DCSVFFlowPolicy, FlowMPPIController
from ..geometry import PolygonFootprint
from ..representation import Observation, far_polar_map, viability_field
from ..scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig
from ..study.field_policy import FieldGateController, field_action
from ..study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

_VFG_KINDS = ("vfg_full", "vfg_analytic", "vfg_no_guide", "vfg_s1_only", "analytic_guided", "cold_guided")

ensure_simulators_on_path()

from mag_robot_nav.envs.config import (  # noqa: E402
    MAX_ACCELERATION,
    MAX_ANGULAR_ACCELERATION,
    MAX_ANGULAR_VELOCITY,
    MAX_VELOCITY,
    MIN_ANGULAR_VELOCITY,
    MIN_VELOCITY,
    EnvType,
    ObstacleShape,
)
from mag_robot_nav.envs.mag_robot_nav_env import MagRobotNavigationSimEnv  # noqa: E402
from mag_robot_nav.envs.utils import load_config  # noqa: E402
from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv  # noqa: E402


STRESS_SCENARIOS = {
    "static_1x": {"is_static": True, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.0, "env_type": "circle"},
    "delay02": {"is_static": True, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.2, "env_type": "circle"},
    "dyngoal_static": {"is_static": True, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.0, "env_type": "circle", "dynamic_goal": True},
    "scale_1.5x": {"is_static": True, "obstacle_num": 10, "robot_scale": 1.5, "delay": 0.0, "env_type": "circle"},
    "square_1x": {"is_static": True, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.0, "env_type": "square"},
    "dynamic_1x_scandiff": {"is_static": False, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.0, "env_type": "circle", "vel_mode": "scan_diff"},
    "dyngoal_dyn_scandiff": {"is_static": False, "obstacle_num": 10, "robot_scale": 1.0, "delay": 0.0, "env_type": "circle", "dynamic_goal": True, "vel_mode": "scan_diff"},
    "vessel_subgoal": {"is_static": True, "obstacle_num": 6, "robot_scale": 1.0, "delay": 0.0, "env_type": "vessel"},
    "maze_subgoal": {"is_static": True, "obstacle_num": 0, "robot_scale": 1.0, "delay": 0.0, "env_type": "maze"},
}


def normalize_action(linear_velocity: float, angular_velocity: float) -> np.ndarray:
    """Map physical velocity commands [mm/s, rad/s] to MagRobotNavGym's [-1, 1] action space."""
    linear = 2.0 * ((linear_velocity - MIN_VELOCITY) / (MAX_VELOCITY - MIN_VELOCITY)) - 1.0
    angular = 2.0 * (
        (angular_velocity - MIN_ANGULAR_VELOCITY) / (MAX_ANGULAR_VELOCITY - MIN_ANGULAR_VELOCITY)
    ) - 1.0
    return np.clip(np.array([linear, angular], dtype=np.float32), -1.0, 1.0)


class LocalScanDiffVelocityEstimator:
    """Strictly local, zero-ground-truth 2-frame scan-difference obstacle velocity estimator.

    Uses ONLY consecutive local laser scans and ego body odometry (v, w, dt).
    """

    def __init__(self, n_dense: int = 96, deadzone_mm_s: float = 0.14, max_speed_mm_s: float = 0.80, cluster_rad_mm: float = 1.0, *, uniform=False, euler=False):
        self.n_dense = int(n_dense)
        self.uniform = uniform
        self.euler = euler
        self.deadzone = float(deadzone_mm_s)
        self.max_speed = float(max_speed_mm_s)
        self.cluster_rad = float(cluster_rad_mm)
        self.prev_pts = None
        self.prev_vw = (0.0, 0.0)

    def reset(self) -> None:
        self.prev_pts = None
        self.prev_vw = (0.0, 0.0)

    def update_and_estimate(self, env, query_pts_body: np.ndarray) -> np.ndarray:
        raw = np.asarray(env.laser_data, dtype=float)
        step = max(1, len(raw) // self.n_dense)
        idx = (np.linspace(0, len(raw), self.n_dense, endpoint=False, dtype=int)
               if self.uniform else np.arange(0, len(raw), step)[: self.n_dense])
        ranges = raw[idx]
        angles = np.deg2rad(-90.0 + idx * (360.0 / len(raw)))
        hit = np.isfinite(ranges) & (ranges < env.laser_max - 1e-6) & (ranges >= 0.0)
        dense_pts = ranges[hit, None] * np.column_stack((np.cos(angles[hit]), np.sin(angles[hit])))

        est = np.zeros_like(query_pts_body)
        if self.prev_pts is not None and len(self.prev_pts) > 0 and len(query_pts_body) > 0:
            v_mid = 0.5 * (self.prev_vw[0] + float(env.robot.vx))
            w_mid = 0.5 * (self.prev_vw[1] + float(env.robot.vw))
            dt = float(env.dt)
            dth = w_mid * dt
            dx = v_mid * dt * np.cos(0.5 * dth)
            dy = v_mid * dt * np.sin(0.5 * dth)
            c, s = np.cos(dth), np.sin(dth)
            R_t = np.array([[c, -s], [s, c]])
            prev_in_cur = (self.prev_pts - np.array([dx, dy])) @ R_t

            if self.euler:
                from ..study.arc_sensor import previous_in_body
                prev_in_cur = previous_in_body(self.prev_pts, env.robot, dt)

            diff = query_pts_body[:, None, :] - prev_in_cur[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            nn_idx = np.argmin(dist2, axis=1)
            nn_dist = np.sqrt(dist2[np.arange(len(query_pts_body)), nn_idx])
            max_disp = self.max_speed * dt + 0.15
            valid = nn_dist < max_disp
            raw_v = np.zeros_like(query_pts_body)
            raw_v[valid] = diff[np.arange(len(query_pts_body))[valid], nn_idx[valid]] / dt
            spd = np.linalg.norm(raw_v, axis=-1)
            raw_v[spd < self.deadzone] = 0.0

            qdiff = query_pts_body[:, None, :] - query_pts_body[None, :, :]
            qdist = np.hypot(qdiff[..., 0], qdiff[..., 1])
            for i in range(len(query_pts_body)):
                nbr = qdist[i] < self.cluster_rad
                v_patch = np.median(raw_v[nbr], axis=0)
                s_patch = float(np.linalg.norm(v_patch))
                if s_patch >= self.deadzone:
                    if s_patch > self.max_speed:
                        v_patch = v_patch * (self.max_speed / s_patch)
                    est[i] = v_patch

        self.prev_pts = dense_pts
        self.prev_vw = (float(env.robot.vx), float(env.robot.vw))
        return est


def local_estimator(mode):
    if mode == "scan_arc":
        from ..study.arc_sensor import ArcVelocity
        return ArcVelocity()
    return LocalScanDiffVelocityEstimator(uniform=mode in ("scan_uniform", "scan_odom"), euler=mode=="scan_odom")


def known_hit_velocities(env, points):
    """Inject current disc velocities on visible boundaries; do not reveal hidden geometry.

    The simulator stores obstacle vx and vy in the obstacle frame. Rotate these
    to the robot frame without subtracting ego motion, as required by Observation.
    Positions are in mm and velocities in mm/s.
    """
    out = np.zeros_like(points, dtype=float)
    if env.is_static or not len(points) or not env.obstacles:
        return out
    theta = env.robot.yaw
    c,s = np.cos(theta),np.sin(theta)
    rot = np.array([[c,-s],[s,c]])
    for b in env.obstacles:
        if b.shape != ObstacleShape.circle:
            raise ValueError("Known-hit adapter requires disc obstacles")
        xy = (np.array([b.x,b.y])-[env.robot.x,env.robot.y])@rot
        hit = np.abs(np.linalg.norm(points-xy,axis=1)-b.radius) < 1.e-5
        yaw = b.yaw-theta
        out[hit] = (np.cos(yaw)*b.vx - np.sin(yaw)*b.vy,
                    np.sin(yaw)*b.vx + np.cos(yaw)*b.vy)
    return out


def extract_scan(env, n_rays: int = 32, vel_mode: str = "none", scan_diff_est=None, align_irsim: bool = False):
    """Extract ego-centric 2D range points (and optional 2-frame scan-diff velocities)."""
    raw = np.asarray(env.laser_data, dtype=float)
    n_raw = len(raw)
    if align_irsim:
        target_deg = np.linspace(-180.0, 180.0, n_rays, endpoint=False)
        idx = np.round(((target_deg + 90.0) % 360.0) / 360.0 * n_raw).astype(int) % n_raw
        angles = np.deg2rad(target_deg)
    else:
        idx = np.linspace(0, n_raw, n_rays, endpoint=False, dtype=int)
        angles = np.deg2rad(-90.0 + idx * (360.0 / n_raw))
    ranges = raw[idx]
    hit = np.isfinite(ranges) & (ranges < env.laser_max - 1e-6) & (ranges >= 0.0)
    pts = ranges[hit, None] * np.column_stack((np.cos(angles[hit]), np.sin(angles[hit])))
    vels = np.zeros_like(pts)
    if vel_mode in ("scan_diff", "scan_uniform", "scan_arc", "scan_odom") and scan_diff_est is not None:
        vels = scan_diff_est.update_and_estimate(env, pts)
    elif vel_mode == "known":
        vels = known_hit_velocities(env, pts)
    elif vel_mode not in ("scan_diff", "scan_uniform", "none"):
        raise ValueError(f"Unknown velocity source {vel_mode!r}")
    return pts, vels, ranges, hit


def make_magrobot_schema_env():
    """Create Zhou's Official Schema-3 OriginalComparisonEnv (6.0 mm forward-only microrobot)."""
    cfg = load_config(MAG_CONFIG_ORIG)
    cfg["env"]["cv_show"] = False
    cfg["env"]["verbose"] = False
    base = OriginalComparisonEnv(cfg, disable_shield=True)
    env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
    return env, base


def make_magrobot_stress_env(
    *,
    is_static: bool = True,
    obstacle_num: int = 10,
    robot_scale: float = 1.0,
    delay: float = 0.0,
    env_type: str = "circle",
    dynamic_goal: bool = False,
):
    """Create a MagRobotNavigationSimEnv stress-test or scale-sweep scenario."""
    cfg = load_config(MAG_CONFIG_BASE)
    cfg["env"]["cv_show"] = False
    cfg["env"]["verbose"] = False
    cfg["env"]["delay"] = float(delay)
    cfg["env"]["env_seed_base"] = 1
    cfg["evaluation"] = {"robot_scale": float(robot_scale)}
    etype_map = {
        "circle": EnvType.circle,
        "square": EnvType.square,
        "vessel": EnvType.vessel,
        "maze": EnvType.maze,
    }
    etype = etype_map.get(env_type, EnvType.circle)
    env = MagRobotNavigationSimEnv(
        config=cfg,
        evaluation=False,
        env_type=etype,
        obstacle_shape=ObstacleShape.circle,
        verbose=False,
    )
    env.is_static = bool(is_static)
    env.obstacle_num = int(obstacle_num)
    env.dynamic_goal = bool(dynamic_goal)
    env.curr_stage_steps_limit = 1e12
    return env


class FlowMicroController:
    """Zero-shot DCSVF-FlowMPPI v4 (or Cold-MPPI / DWA baseline) controller for MagRobotNavGym."""

    def __init__(
        self,
        ckpt_path: str | Path | None,
        *,
        kind: str = "flow",
        min_linear_command: float = 0.0,
        vel_mode: str = "none",
        use_system2: bool = True,
        mppi_samples: int = 64,
        mppi_iters: int = 2,
        k_proposals: int = 16,
        force_s2: bool = False,
        seed: int = 7,
        matched_screen: bool = False,
        transfer: bool = False,
        mppi_config: ScaleFreeMPPIConfig | None = None,
        field_kwargs: dict | None = None,
        gate_mode: str = "magic",
    ):
        self.kind = kind
        self.min_v = float(min_linear_command)
        self.vel_mode = vel_mode
        self.use_system2 = bool(use_system2)
        self.force_s2 = bool(force_s2)
        self.matched_screen = bool(matched_screen)
        self.transfer = bool(transfer)
        self.field_kwargs = dict(field_kwargs or {})
        self.policy = None
        self.ctrl = None
        self.cold_mppi = None
        self.dwa = None
        self.use_field_argmax = False

        if kind == "flow" and ckpt_path is not None:
            self.policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
            cfg = mppi_config or ScaleFreeMPPIConfig(horizon=self.policy.horizon, n_samples=mppi_samples, n_iters=mppi_iters)
            self.ctrl = FlowMPPIController(
                self.policy,
                mppi_config=cfg,
                use_system2=use_system2,
                k_proposals=k_proposals,
                n_ode_steps=4,
                seed=seed,
            )
        elif kind == "cold_mppi" or (kind == "flow" and ckpt_path is None):
            cfg = mppi_config or ScaleFreeMPPIConfig(horizon=8, n_samples=mppi_samples, n_iters=mppi_iters)
            self.cold_mppi = ScaleFreeModalMPPI(cfg, seed=seed)
        elif kind == "field":
            self.use_field_argmax = True
        elif kind in ("s1_gate", "field_gate", "s1_dense", "field_dense", "progress_gate", "analytic_progress_gate"):
            if kind in ("s1_gate", "s1_dense", "progress_gate"):
                self.policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
            cfg = mppi_config or ScaleFreeMPPIConfig(horizon=8, n_samples=mppi_samples, n_iters=mppi_iters)
            self.ctrl = FieldGateController(
                self.policy,
                mppi_config=cfg,
                seed=seed,
                dense_check=kind.endswith("_dense"),
                progress_check=kind.endswith("progress_gate"),
                gate_mode=gate_mode,
                field_kwargs=self.field_kwargs,
            )
        elif kind in _VFG_KINDS:
            pol_u = None if kind in ("analytic_guided", "cold_guided") else UnifiedDCSVFPolicy.load(ckpt_path, device="cpu")
            self.policy = None if pol_u is None else pol_u.backbone
            cfg = mppi_config or ScaleFreeMPPIConfig(horizon=8, n_samples=mppi_samples, n_iters=mppi_iters)
            self.ctrl = UnifiedScaleFreeController(
                pol_u,
                mppi_config=cfg,
                seed=seed,
                use_guidance=kind != "vfg_no_guide",
                use_warm_start=kind not in ("analytic_guided", "cold_guided"),
                use_dyn_screen=True,
                use_vor_gate=kind == "vfg_full",
                use_learned_frontier=kind == "vfg_full",
                enable_goal_lead=True,
                gate_mode=gate_mode,
                field_kwargs=self.field_kwargs,
            )
        elif kind == "dwa_known":
            self.dwa = PhysicalDWA(fixed_reference=False)
        elif kind == "dwa_fixed":
            self.dwa = PhysicalDWA(fixed_reference=True)
        else:
            raise ValueError(f"Unknown micro controller kind: {kind}")

        self.previous = np.zeros(2, dtype=float)
        self.prev_seq = None
        self.vel_est_pol = local_estimator(vel_mode)
        self.vel_est_flt = local_estimator(vel_mode)

    def reset(self) -> None:
        self.previous = np.zeros(2, dtype=float)
        self.prev_seq = None
        self.vel_est_pol.reset()
        self.vel_est_flt.reset()
        if self.ctrl is not None:
            self.ctrl.reset()

    def _drive_fp(self, env):
        L = float(env.robot_length)
        W = float(env.robot_width)
        aspect = W / L
        fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
        phys = DriveParameters(
            L,
            MAX_VELOCITY,
            MAX_ANGULAR_VELOCITY,
            MAX_ACCELERATION,
            MAX_ACCELERATION,
            MAX_ANGULAR_ACCELERATION,
            1.0,
            1.0,
        )
        return phys, phys.dimensionless(), fp, aspect

    def _goal_body(self, env) -> np.ndarray:
        c, s = np.cos(env.robot.yaw), np.sin(env.robot.yaw)
        tgt = getattr(env, "sub_goal", env.goal)
        g_w = np.array([tgt.x - env.robot.x, tgt.y - env.robot.y])
        return np.array([c * g_w[0] + s * g_w[1], -s * g_w[0] + c * g_w[1]])

    def predict(self, _obs, env) -> np.ndarray:
        phys, d_model, fp, aspect = self._drive_fp(env)
        g_b = self._goal_body(env)
        dt_star = env.dt / phys.time_scale
        pts_d, vels_d, _, _ = extract_scan(env, n_rays=96, vel_mode=self.vel_mode, scan_diff_est=self.vel_est_flt)
        nav_dense = Observation.from_physical(
            phys,
            pts_d,
            [env.robot.vx, env.robot.vw],
            g_b,
            obstacle_velocity=vels_d,
            safety_clearance=max(env.safe_dist, 0.075 * phys.length) if self.transfer else env.safe_dist,
        )

        if self.dwa is not None:
            u = self.dwa.act(phys, aspect, nav_dense, min_linear_command=0.0, prev_u=self.previous)
            u_fwd = np.array([np.clip(float(u[0]), 0.0, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
            self.previous = u_fwd.copy()
            return normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)

        if self.cold_mppi is not None:
            out = self.cold_mppi.solve(
                d_model,
                fp,
                nav_dense,
                min_linear_command=0.0,
                prev_u=self.previous,
                warm_start=self.prev_seq,
                dt_sim_star=dt_star if self.matched_screen else None,
            )
            u_cert, _, _ = self.cold_mppi.certify_action_with_brake(
                d_model, fp, nav_dense, out["action"], dt_sim_star=dt_star, min_linear_command=0.0,
                extra_candidates=out["candidate_actions"] if self.matched_screen else None,
            )
            u_fwd = np.array([np.clip(float(u_cert[0]), 0.0, 1.0), np.clip(float(u_cert[1]), -1.0, 1.0)])
            self.prev_seq = np.vstack([out["sequence"][1:], out["sequence"][-1:]])
            self.previous = u_fwd.copy()
            return normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)

        pts32, v32, _, _ = extract_scan(env, n_rays=32, vel_mode=self.vel_mode, scan_diff_est=self.vel_est_pol)
        nav32 = Observation.from_physical(
            phys,
            pts32,
            [env.robot.vx, env.robot.vw],
            g_b,
            obstacle_velocity=v32,
            safety_clearance=max(env.safe_dist, 0.075 * phys.length) if self.transfer else env.safe_dist,
        )
        keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
        pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in keys]
        dist = float(np.linalg.norm(nav32.goal))
        heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
        aux = np.r_[
            nav32.velocity,
            dist,
            np.sin(heading),
            np.cos(heading),
            pi_vals,
            float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])),
            dt_star,
            self.previous,
        ].astype(np.float32)

        field = viability_field(
            d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=self.min_v,
            **self.field_kwargs,
        )
        self.last_backup_raw = field.backup_clearance
        self.last_backup_zero_raw = field.backup_zero_clearance
        self.last_feasible = field.feasible
        if self.use_field_argmax:
            u = field_action(field.channels, d_model.turn, nav32, self.previous, self.min_v)
            u_fwd = np.array([np.clip(float(u[0]), 0.0, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
            self.previous = u_fwd.copy()
            return normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)
        obs_dict = {
            "aux": aux,
            "field": field.channels.astype(np.float32),
            "backup_raw": field.backup_clearance,
        }
        if field.backup_zero_clearance is not None:
            obs_dict["backup_zero_raw"] = field.backup_zero_clearance

        if self.transfer and self.policy is not None and self.policy.use_far_polar:
            obs_dict["polar"] = far_polar_map(nav_dense, n_bins=self.policy.polar_bins,
                                              max_range=self.policy.polar_max_range)
        if self.kind in _VFG_KINDS:
            if self.kind == "vfg_s1_only":
                chunk, _ = self.ctrl.policy.propose_chunk(
                    obs_dict["field"], obs_dict["aux"], obs_polar=obs_dict.get("polar"), min_linear_command=0.0
                )
                u = chunk[0]
            else:
                u, _ = self.ctrl.act(
                    obs_dict,
                    d_model,
                    fp,
                    nav_dense,
                    aspect=aspect,
                    min_linear_command=0.0,
                    prev_u=self.previous,
                    dt_star=dt_star,
                    force_s2=(self.force_s2 or self.kind == "cold_guided"),
                )
        else:
            u, _ = self.ctrl.act(
                obs_dict,
                d_model,
                fp,
                nav_dense,
                min_linear_command=0.0,
                prev_u=self.previous,
                dt_star=dt_star,
                force_s2=self.force_s2,
            )
        u_fwd = np.array([np.clip(float(u[0]), 0.0, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
        self.previous = u_fwd.copy()
        return normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)


def eval_magrobot_orig(
    ckpt_path: str | Path | None,
    *,
    kind: str = "flow",
    episodes: int = 100,
    seed_base: int = 1000,
    use_system2: bool = True,
    mppi_samples: int = 64,
):
    """Evaluate on Zhou's Official Schema-3 orig100 benchmark."""
    env, base = make_magrobot_schema_env()
    ctrl = FlowMicroController(
        ckpt_path, kind=kind, use_system2=use_system2, mppi_samples=mppi_samples
    )
    succ = coll = to = overlap = 0
    step_ms = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed_base + ep)
            ctrl.reset()
            ep_c = ep_o = False
            while True:
                t0 = perf_counter()
                act = ctrl.predict(obs, base)
                step_ms.append((perf_counter() - t0) * 1e3)
                obs, _, term, trunc, info = env.step(act)
                ep_c |= bool(info.get("collision", False))
                ep_o |= bool(info.get("contact_or_overlap", False))
                if term or trunc:
                    if info.get("is_success", False):
                        succ += 1
                    elif ep_c:
                        coll += 1
                    else:
                        to += 1
                    overlap += int(ep_o)
                    break
    finally:
        env.close()
    out = {
        "episodes": episodes,
        "success": succ,
        "collision": coll,
        "timeout": to,
        "sr": succ / max(1, episodes),
        "cr": coll / max(1, episodes),
        "overlap_rate": overlap / max(1, episodes),
        "median_ms": float(np.median(step_ms)) if step_ms else 0.0,
    }
    if ctrl.ctrl is not None and ctrl.ctrl.total_steps > 0:
        out["s2_trigger_rate"] = ctrl.ctrl.s2_triggers / ctrl.ctrl.total_steps
    return out


def eval_magrobot_stress(
    ckpt_path: str | Path | None,
    scenario: dict,
    *,
    kind: str = "flow",
    episodes: int = 50,
    seed_base: int = 100,
    use_system2: bool = True,
    mppi_samples: int = 64,
):
    """Evaluate on a MagRobotNavGym stress-test or scale-sweep scenario."""
    env = make_magrobot_stress_env(
        is_static=scenario.get("is_static", True),
        obstacle_num=scenario.get("obstacle_num", 10),
        robot_scale=scenario.get("robot_scale", 1.0),
        delay=scenario.get("delay", 0.0),
        env_type=scenario.get("env_type", "circle"),
        dynamic_goal=scenario.get("dynamic_goal", False),
    )
    ctrl = FlowMicroController(
        ckpt_path,
        kind=kind,
        vel_mode=scenario.get("vel_mode", "none"),
        use_system2=use_system2,
        mppi_samples=mppi_samples,
    )
    succ = coll = to = 0
    step_ms = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(
                seed=seed_base + ep,
                obstacle_num=env.obstacle_num,
                dynamic_goal=env.dynamic_goal,
            )
            ctrl.reset()
            steps = 0
            while True:
                t0 = perf_counter()
                act = ctrl.predict(obs, env)
                step_ms.append((perf_counter() - t0) * 1e3)
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                if term or trunc or steps >= env.max_episode_steps:
                    if info.get("is_success", False):
                        succ += 1
                    elif trunc:
                        coll += 1
                    else:
                        to += 1
                    break
    finally:
        env.close()
    out = {
        "episodes": episodes,
        "success": succ,
        "collision": coll,
        "timeout": to,
        "sr": succ / max(1, episodes),
        "cr": coll / max(1, episodes),
        "median_ms": float(np.median(step_ms)) if step_ms else 0.0,
    }
    if ctrl.ctrl is not None and ctrl.ctrl.total_steps > 0:
        out["s2_trigger_rate"] = ctrl.ctrl.s2_triggers / ctrl.ctrl.total_steps
    return out
