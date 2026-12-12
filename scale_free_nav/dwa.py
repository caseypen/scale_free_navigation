"""Classical Physical-Scale Baselines for Fair IR-SIM Comparison:
  1. KnownScaleDWA: Textbook Dynamic Window Approach (Fox, Burgard, Thrun 1997)
     given exact known robot geometry (L, W) and physical actuator limits, operating
     in physical meters/seconds with vectorized rectangular SDF and dynamic-obstacle
     constant-velocity projection.
  2. FixedScaleDWA: Identical DWA calibrated once for a reference 0.60 m x 0.30 m
     nominal rover and transferred without re-tuning across scales/aspect ratios.
  3. FixedScalePhysicalMPPI: Standard physical-unit (meter/second) MPPI calibrated
     once for the reference 0.60 m x 0.30 m nominal rover and transferred without
     Buckingham-Pi dimensionless rescaling.
"""

from dataclasses import dataclass
import numpy as np
from shapely.geometry import box

from .dynamics import DriveParameters
from .geometry import PolygonFootprint
from .representation import Observation
from .scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig


# Nominal 0.60 m rover calibration reference (used by FixedScale baselines)
NOMINAL_REF_DRIVE = DriveParameters(
    length=0.60,
    v_max=0.80,
    omega_max=1.60,
    acceleration=1.20,
    braking=1.20,
    angular_acceleration=3.20,
    linear_lag=0.18,
    angular_lag=0.12,
)
NOMINAL_REF_ASPECT = 0.50


@dataclass(frozen=True)
class DWAConfig:
    pred_time: float = 1.05        # Physical prediction horizon (seconds)
    n_steps: int = 10              # Integration steps over pred_time
    n_v: int = 11                  # Linear velocity grid samples inside dynamic window
    n_w: int = 15                  # Angular velocity grid samples inside dynamic window
    dt_window: float = 0.25        # Effective dynamic-window step (seconds)
    safety_margin: float = 0.03    # Physical safety padding (meters)
    clearance_cap: float = 0.55    # Clearance saturation radius (meters)
    w_heading: float = 2.4         # Goal progress & alignment weight
    w_clearance: float = 1.2       # Obstacle clearance weight
    w_velocity: float = 0.45       # Forward speed incentive weight
    w_smooth: float = 0.15         # Smoothness penalty vs previous command
    use_dynamic_obs: bool = True   # Project moving obstacles at constant velocity


class PhysicalDWA:
    """Vectorized physical-unit Dynamic Window Approach (Known-Scale or Fixed-Scale)."""

    def __init__(
        self,
        config: DWAConfig | None = None,
        *,
        fixed_reference: bool = False,
        ref_drive: DriveParameters = NOMINAL_REF_DRIVE,
        ref_aspect: float = NOMINAL_REF_ASPECT,
    ):
        self.cfg = config or DWAConfig()
        self.fixed_reference = bool(fixed_reference)
        self.ref_drive = ref_drive
        self.ref_aspect = float(ref_aspect)
        self._ref_fp_phys = PolygonFootprint(
            box(-0.5 * ref_drive.length, -0.5 * ref_drive.length * ref_aspect,
                0.5 * ref_drive.length, 0.5 * ref_drive.length * ref_aspect)
        )

    def act(
        self,
        true_drive: DriveParameters,
        true_aspect: float,
        nav_dimless: Observation,
        *,
        min_linear_command: float = -1.0,
        prev_u: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return normalized command u in [min_linear_command, 1] x [-1, 1].

        Converts dimensionless local observation back to true physical meters/seconds,
        runs physical-unit DWA (using either true known parameters or fixed 0.60 m
        reference parameters), and maps the physical velocity command back to [-1, 1]^2.
        """
        cfg = self.cfg
        L_true = float(true_drive.length)
        v_max_true = float(true_drive.v_max)
        w_max_true = float(true_drive.omega_max)

        # True physical sensor observations (in meters & m/s, body frame)
        pts_m = nav_dimless.points * L_true
        vels_ms = (nav_dimless.obstacle_velocity * v_max_true) if cfg.use_dynamic_obs else np.zeros_like(pts_m)
        goal_m = nav_dimless.goal * L_true
        v0_ms = float(nav_dimless.velocity[0]) * v_max_true
        w0_rs = float(nav_dimless.velocity[1]) * w_max_true

        if self.fixed_reference:
            d_use = self.ref_drive
            fp_m = self._ref_fp_phys
        else:
            d_use = true_drive
            hl = 0.5 * L_true
            hw = hl * float(true_aspect)
            fp_m = PolygonFootprint(box(-hl, -hw, hl, hw))

        # Dynamic window in physical units (m/s, rad/s)
        v_min_cmd = float(min_linear_command) * d_use.v_max
        v_lo = max(v_min_cmd, v0_ms - d_use.braking * cfg.dt_window)
        v_hi = min(d_use.v_max, v0_ms + d_use.acceleration * cfg.dt_window)
        w_lo = max(-d_use.omega_max, w0_rs - d_use.angular_acceleration * cfg.dt_window)
        w_hi = min(d_use.omega_max, w0_rs + d_use.angular_acceleration * cfg.dt_window)

        vs = np.linspace(v_lo, v_hi, cfg.n_v)
        ws = np.linspace(w_lo, w_hi, cfg.n_w)
        vg, wg = np.meshgrid(vs, ws, indexing="ij")
        cand_v = vg.ravel()
        cand_w = wg.ravel()
        # Always include pure stop & max braking / pure rotation anchors inside dynamic window
        anchors_v = np.clip([0.0, v_lo, 0.0, 0.0], v_lo, v_hi)
        anchors_w = np.clip([0.0, 0.0, w_lo, w_hi], w_lo, w_hi)
        cand_v = np.concatenate([cand_v, anchors_v])
        cand_w = np.concatenate([cand_w, anchors_w])
        N = len(cand_v)

        # Forward unicycle arc integration over physical pred_time
        dt = cfg.pred_time / cfg.n_steps
        x = np.zeros(N, dtype=float)
        y = np.zeros(N, dtype=float)
        yaw = np.zeros(N, dtype=float)
        min_clr = np.full(N, np.inf, dtype=float)
        has_pts = len(pts_m) > 0
        if has_pts:
            # Prefilter points within max physical reach
            max_obs_v = float(np.max(np.linalg.norm(vels_ms, axis=-1))) if len(vels_ms) else 0.0
            max_reach = fp_m.circumradius + cfg.pred_time * (d_use.v_max + max_obs_v) + cfg.clearance_cap + 0.3
            keep = np.sum(pts_m * pts_m, axis=-1) <= max_reach * max_reach
            pts_f = pts_m[keep]
            vels_f = vels_ms[keep]
            has_pts = len(pts_f) > 0
            obs_spd = np.linalg.norm(vels_f, axis=-1) if has_pts else np.zeros(0)

        safety_m = (
            cfg.safety_margin if self.fixed_reference
            else max(0.015, float(nav_dimless.safety_clearance) * L_true + 0.015 * L_true)
        )

        # Lagged velocity ramp inside physical rollout (matches realistic actuator inertia)
        v_cur = np.full(N, v0_ms, dtype=float)
        w_cur = np.full(N, w0_rs, dtype=float)
        for s_i in range(1, cfg.n_steps + 1):
            t_now = s_i * dt
            # Simple rate-limited first-order step toward (cand_v, cand_w)
            dv = np.clip(cand_v - v_cur, -d_use.braking * dt, d_use.acceleration * dt)
            dw = np.clip(cand_w - w_cur, -d_use.angular_acceleration * dt, d_use.angular_acceleration * dt)
            v_cur = v_cur + dv
            w_cur = w_cur + dw
            yaw_mid = yaw + 0.5 * w_cur * dt
            x = x + v_cur * np.cos(yaw_mid) * dt
            y = y + v_cur * np.sin(yaw_mid) * dt
            yaw = yaw + w_cur * dt

            if has_pts:
                p_now = pts_f + t_now * vels_f  # (M, 2)
                off_x = p_now[None, :, 0] - x[:, None]
                off_y = p_now[None, :, 1] - y[:, None]
                cc = np.cos(yaw)[:, None]
                ss = np.sin(yaw)[:, None]
                lx = cc * off_x + ss * off_y
                ly = -ss * off_x + cc * off_y
                dyn_pad = 0.08 * t_now * obs_spd[None, :]
                d_mat = fp_m.signed_distance(np.stack((lx, ly), axis=-1)) - (safety_m + dyn_pad)
                min_clr = np.minimum(min_clr, np.min(d_mat, axis=-1))

        # Stopping-distance admissibility check (Fox et al. Eq. 10)
        stop_dist = (np.maximum(cand_v, 0.0) ** 2) / max(2.0 * d_use.braking, 1e-6)
        admissible = (min_clr > 0.0) & (min_clr >= 0.45 * stop_dist)
        if not np.any(admissible):
            admissible = min_clr > 0.0

        # Score candidates: progress toward goal + terminal heading + clearance + forward speed
        g_dist0 = float(np.linalg.norm(goal_m))
        g_dist1 = np.hypot(goal_m[0] - x, goal_m[1] - y)
        prog = (g_dist0 - g_dist1) / max(d_use.v_max * cfg.pred_time, 1e-6)
        goal_ang = np.arctan2(goal_m[1] - y, goal_m[0] - x)
        ang_err = np.abs((goal_ang - yaw + np.pi) % (2.0 * np.pi) - np.pi)
        head_score = 1.0 - ang_err / np.pi
        clr_score = np.clip(min_clr, 0.0, cfg.clearance_cap) / max(cfg.clearance_cap, 1e-6)
        vel_score = cand_v / max(d_use.v_max, 1e-6)

        smooth_pen = np.zeros(N, dtype=float)
        if prev_u is not None:
            pv = float(prev_u[0]) * v_max_true
            pw = float(prev_u[1]) * w_max_true
            smooth_pen = (
                ((cand_v - pv) / max(d_use.v_max, 1e-6)) ** 2
                + 0.5 * ((cand_w - pw) / max(d_use.omega_max, 1e-6)) ** 2
            )

        score = (
            cfg.w_heading * (prog + 0.35 * head_score)
            + cfg.w_clearance * clr_score
            + cfg.w_velocity * vel_score
            - cfg.w_smooth * smooth_pen
        )

        if np.any(admissible):
            score_adm = np.where(admissible, score, -1e9)
            best = int(np.argmax(score_adm))
        else:
            # Emergency fallback: pick trajectory maximizing minimum physical clearance (braking/evasion)
            best = int(np.argmax(min_clr + 0.05 * score))

        # Map chosen physical velocity command to true robot's normalized [-1, 1]^2 interface
        u_v = float(np.clip(cand_v[best] / max(v_max_true, 1e-9), min_linear_command, 1.0))
        u_w = float(np.clip(cand_w[best] / max(w_max_true, 1e-9), -1.0, 1.0))
        return np.array([u_v, u_w], dtype=float)


class FixedScalePhysicalMPPI:
    """Standard physical-unit (meter/second) MPPI calibrated ONCE for a 0.60 m nominal rover.

    Demonstrates why meter/second MPPI degrades when deployed across different robot scales
    or rectangle aspect ratios without Buckingham-Pi dimensionless rescaling.
    """

    def __init__(
        self,
        *,
        n_samples: int = 64,
        n_iters: int = 2,
        ref_drive: DriveParameters = NOMINAL_REF_DRIVE,
        ref_aspect: float = NOMINAL_REF_ASPECT,
        seed: int = 7,
    ):
        self.ref_drive = ref_drive
        self.ref_dimless = ref_drive.dimensionless()
        self.ref_aspect = float(ref_aspect)
        self.ref_fp = PolygonFootprint(box(-0.5, -ref_aspect / 2, 0.5, ref_aspect / 2))
        self.mppi = ScaleFreeModalMPPI(
            ScaleFreeMPPIConfig(horizon=8, n_samples=n_samples, n_iters=n_iters),
            seed=seed,
        )
        self.prev_seq: np.ndarray | None = None

    def reset(self):
        self.prev_seq = None

    def act(
        self,
        true_drive: DriveParameters,
        nav_dimless: Observation,
        *,
        min_linear_command: float = -1.0,
        prev_u: np.ndarray | None = None,
        dt_physical: float = 0.10,
    ) -> np.ndarray:
        """Convert true physical sensor readings into the FIXED 0.60 m reference frame (no scale adaptation)."""
        L_true = float(true_drive.length)
        v_true = float(true_drive.v_max)
        w_true = float(true_drive.omega_max)
        L_ref = float(self.ref_drive.length)
        v_ref = float(self.ref_drive.v_max)
        w_ref = float(self.ref_drive.omega_max)

        # True physical sensor observations divided by FIXED reference (L_ref, v_ref, w_ref)
        pts_ref = (nav_dimless.points * L_true) / L_ref
        vels_ref = (nav_dimless.obstacle_velocity * v_true) / v_ref
        goal_ref = (nav_dimless.goal * L_true) / L_ref
        vel_ref = np.array([
            np.clip(nav_dimless.velocity[0] * v_true / v_ref, -1.0, 1.0),
            np.clip(nav_dimless.velocity[1] * w_true / w_ref, -1.0, 1.0),
        ], dtype=float)
        nav_ref = Observation(
            points=pts_ref,
            velocity=vel_ref,
            goal=goal_ref,
            obstacle_velocity=vels_ref,
            safety_clearance=float(nav_dimless.safety_clearance) * L_true / L_ref,
        )
        p_u_ref = np.zeros(2, dtype=float) if prev_u is None else np.array([
            np.clip(prev_u[0] * v_true / v_ref, min_linear_command, 1.0),
            np.clip(prev_u[1] * w_true / w_ref, -1.0, 1.0),
        ], dtype=float)

        res = self.mppi.solve(
            self.ref_dimless, self.ref_fp, nav_ref,
            min_linear_command=min_linear_command,
            prev_u=p_u_ref,
            warm_start=self.prev_seq,
        )
        u_ref, _, _ = self.mppi.certify_action_with_brake(
            self.ref_dimless, self.ref_fp, nav_ref, res["action"],
            dt_sim_star=dt_physical / self.ref_drive.time_scale,
            min_linear_command=min_linear_command,
        )
        self.prev_seq = np.vstack([res["sequence"][1:], res["sequence"][-1:]])
        # Convert planned physical velocity (u_ref * [v_ref, w_ref]) into true robot's normalized command
        u_v = float(np.clip((u_ref[0] * v_ref) / max(v_true, 1e-9), min_linear_command, 1.0))
        u_w = float(np.clip((u_ref[1] * w_ref) / max(w_true, 1e-9), -1.0, 1.0))
        return np.array([u_v, u_w], dtype=float)
