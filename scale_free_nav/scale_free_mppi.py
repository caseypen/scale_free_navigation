"""Dimensionless Homotopy-Modal Relative-ESS MPPI (ScaleFreeModalMPPI).

Unifies Buckingham-Pi dimensionless navigation with the core high-efficiency mechanisms
of Modal-RC-BRMPPI:
  1. Strict scale invariance: all coordinates in body lengths L, times in T = L / v_max,
     velocities in (v_max, omega_max), zero meter/second hyperparameters.
  2. Exact non-convex footprint SDF (_rect_cover) + terminal braking-backup certification.
  3. Homotopy-modal elite-ball filtering to prevent bimodal left/right averaging across
     obstacles (critical for non-convex T/F shapes and forward-only microrobots).
  4. Scale-invariant relative ESS (RC-PropESS) adaptive temperature bisection.
  5. Multimodal proposal interface: accepts K warm-start trajectories from a Flow Matching
     policy (deployment) or canonical left/right/straight templates (expert collection).
"""

from dataclasses import dataclass
import numpy as np

from . import native
from .dynamics import DimensionlessDrive
from .geometry import PolygonFootprint
from .representation import (
    Observation,
    _batch_box_or_poly_terms,
    _conformal_radius,
    _project_kinematic_scalar,
    hocbf_safe_closing_speed,
)


@dataclass(frozen=True)
class ScaleFreeMPPIConfig:
    horizon: int = 8
    dt_star: float = 0.17          # Crisp static lookahead T*_H = 1.36 L (optimal for tight static gaps)
    dt_star_dyn: float = 0.22      # Deeper dynamic lookahead T*_H = 1.76 L + multi-backup = 2.41 L
    substeps: int = 3              # Integration substeps per control segment (fine clearance fidelity)
    brake_duration: float = 0.40   # Dimensionless braking-backup duration
    multibackup_horizon: float = 0.65  # BR-V8.6 dimensionless multi-backup escape screen horizon (L units)
    adaptive_brake: bool = False   # Optional analytical t_stop*(Pi) brake horizon
    brake_steps: int = 5
    dyn_speed_thresh: float = 0.06 # Dimensionless threshold |v_obs*| for per-ray dynamic buffer (BR-V8.6)
    rollout_dyn_buffer_L: float = 0.17 # Crisp hard per-ray dynamic padding in rollouts (0 for static!)
    rollout_dyn_accel_coeff: float = 0.02
    rollout_dyn_accel_cap: float = 0.08
    dyn_soft_band: float = 1.10    # BR-V8.6 dimensionless soft repulsion band for moving obstacles
    dyn_br3_band: float = 0.32     # BR-V8.6 dimensionless BR3 short-horizon dynamic cushion
    w_dyn_br3: float = 28.0        # Soft barrier weight for BR3 dynamic cushion violation
    dyn_buffer_L: float = 0.19     # Full BR-V8.6 per-ray dynamic buffer in 3-hold multi-backup screen (=0.08m/0.42m; 0 for static!)
    dyn_accel_coeff: float = 0.07  # Dimensionless 0.5*a_unc*t*^2 dynamic uncertainty inflation in backup screen
    dyn_accel_cap: float = 0.24    # Cap on dynamic acceleration inflation (L units)
    n_samples: int = 96            # Total trajectory rollouts per iteration
    n_iters: int = 2               # Refinement iterations
    noise_std_v: float = 0.30
    noise_std_w: float = 0.55
    temporal_corr: float = 0.55    # AR(1) temporal correlation for smooth trajectories
    ess_ratio: float = 0.22        # RC-PropESS target fraction for dynamic scenes
    ess_ratio_static: float = 0.14 # Sharper RC-PropESS target fraction for static narrow gaps (BR-V8.6)
    lambda_min: float = 0.05
    lambda_max: float = 50.0
    homotopy_xy_radius: float = 0.55   # Terminal position ball radius (in L units)
    homotopy_yaw_radius: float = 0.85  # Terminal heading ball radius (rad)
    homotopy_u_radius: float = 0.75    # Mean control RMS ball radius
    ray_margin: float = 0.011          # Extra safety padding for finite-ray chord error
    clr_band: float = 0.24             # Soft clearance repulsion band (in L units)
    w_prog: float = 3.2                # Terminal goal-distance reduction weight
    w_mid: float = 0.9                 # Mid-horizon goal-distance reduction weight
    w_head: float = 0.25               # Gentle terminal heading alignment weight
    w_clr: float = 4.0                 # Soft clearance quadratic penalty weight
    w_coll: float = 1200.0             # Hard violation/collision penalty
    w_smooth: float = 0.28             # Action smoothness penalty
    w_ang: float = 0.06                # Angular effort penalty
    w_rev: float = 0.22                # Mild preference for forward over reverse (when bidirectional)
    w_speed: float = 0.12              # Mild incentive to avoid zero-speed stalling far from goal
    # Unified theory-v2 static/dynamic conformal margin mode ("legacy" keeps exact BR-V8.6)
    dyn_margin_mode: str = "legacy"    # "legacy" | "unified"
    static_extra_buffer: float = 0.0   # Extra buffer on BOTH static & dynamic obstacles (D1)
    dyn_const_buffer: float = 0.0      # Dynamic-only constant buffer Delta_dyn (D2)
    dyn_conformal_q: float = 0.0       # 2D dimensionless split-conformal quantile q_{1-alpha} (D3/D4)
    obs_packet_age: float = 0.0        # Packet age a*
    dt_ref_star: float = 0.15          # Reference step delta* in conformal formula
    dyn_conformal_t_cap: float | None = None
    dyn_conformal_cap: float | None = None
    # P4: Dimensionless closed-form HOCBF-projected rollout sampling (0.0 = disabled / legacy)
    proj_frac: float = 0.0             # Fraction of rollout samples to project (e.g. 0.50)
    proj_horizon: int = 4              # Number of initial horizon segments to project
    proj_hocbf_scale: float = 0.85     # HOCBF deceleration safety factor
    proj_cbf_margin: float = 0.035     # Dimensionless HOCBF clearance margin (in L)
    proj_weights: tuple[float, float] = (1.0, 0.35)


def _solve_rc_propess_weights(
    costs: np.ndarray, ess_ratio: float, lam_min: float, lam_max: float
) -> tuple[np.ndarray, float]:
    """Scale-invariant relative ESS temperature bisection (Theorem 5.1, RC-PropESS).

    Normalizes shifted costs by their exact range before geometric bisection so that
    positive affine cost transformations J' = a*J + b (a > 0) produce identical weights
    and scaled temperature lambda' = a*lambda up to floating-point rounding.
    """
    n = len(costs)
    if n == 1:
        return np.ones(1, dtype=float), float(lam_min)
    c = np.asarray(costs, dtype=float)
    c_min = float(np.min(c))
    c_shift = c - c_min
    c_max = float(np.max(c_shift))
    c_scale_ref = float(np.max(np.abs(c)))
    if c_max <= 0.0 or c_max <= 1e-13 * c_scale_ref:
        return np.full(n, 1.0 / n, dtype=float), float(lam_max)

    c_norm = c_shift / c_max
    target_ess = float(np.clip(ess_ratio * n, 2.0, float(n)))

    def weights_and_ess(tau: float):
        z = -c_norm / tau
        z -= float(np.max(z))
        w = np.exp(z)
        w /= float(np.sum(w))
        ess = 1.0 / float(np.sum(w * w))
        return w, ess

    min_mask = c_norm <= 1e-12
    n_min = int(np.sum(min_mask))
    if n_min >= target_ess:
        w_tie = np.where(min_mask, 1.0 / n_min, 0.0)
        return w_tie, float(c_max * 1e-12)
    if target_ess >= n - 1e-9:
        return np.full(n, 1.0 / n, dtype=float), float(c_max * 1e12)

    lo = 1e-4
    w_lo, ess_lo = weights_and_ess(lo)
    while ess_lo > target_ess and lo > 1e-12:
        lo *= 0.1
        w_lo, ess_lo = weights_and_ess(lo)
    if ess_lo >= target_ess:
        return w_lo, float(c_max * lo)

    hi = 1.0
    w_hi, ess_hi = weights_and_ess(hi)
    while ess_hi < target_ess and hi < 1e12:
        hi *= 2.0
        w_hi, ess_hi = weights_and_ess(hi)
    if ess_hi <= target_ess:
        return w_hi, float(c_max * hi)

    w_best, tau_best = w_hi, hi
    for _ in range(48):
        mid = float(np.sqrt(lo * hi))
        w_m, ess_m = weights_and_ess(mid)
        if ess_m < target_ess:
            lo = mid
        else:
            hi = mid
            w_best, tau_best = w_m, mid
    return w_best, float(c_max * tau_best)


def _correlated_noise(rng: np.random.Generator, n: int, h: int, std_v: float, std_w: float, rho: float) -> np.ndarray:
    """Temporally correlated AR(1) Gaussian noise in (N, H, 2) dimensionless action space."""
    eps = rng.standard_normal((n, h, 2))
    out = np.empty_like(eps)
    scale = np.sqrt(max(1e-6, 1.0 - rho * rho))
    out[:, 0, :] = eps[:, 0, :]
    for t in range(1, h):
        out[:, t, :] = rho * out[:, t - 1, :] + scale * eps[:, t, :]
    out[..., 0] *= std_v
    out[..., 1] *= std_w
    return out


def _canonical_templates(h: int, min_v: float, goal_body: np.ndarray) -> np.ndarray:
    """Diverse multimodal deterministic templates (straight, left/right curves, brake-yield, reverse)."""
    heading = float(np.arctan2(goal_body[1], goal_body[0]))
    w_goal = float(np.clip(heading / 1.2, -1.0, 1.0))
    t_frac = np.linspace(0.0, 1.0, h)
    specs = [
        (1.0, w_goal),
        (0.85, 0.0),
        (0.95, 0.55),
        (0.95, -0.55),
        (0.65, 1.0),
        (0.65, -1.0),
        (0.25, 1.0),
        (0.25, -1.0),
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
    ]
    templates = []
    for v0, w0 in specs:
        seq = np.zeros((h, 2), dtype=float)
        seq[:, 0] = np.clip(v0, min_v, 1.0)
        seq[:, 1] = w0
        templates.append(seq)
    # High-priority brake-and-yield templates (placed early so N=64 never truncates them!)
    half = h // 2
    if min_v < -0.1:
        # Active full reverse-braking to yield for fast perpendicular cut-ins, then resume forward
        for brk_steps, resume_v in ((max(3, half), 0.75), (h, -0.85)):
            seq_b = np.zeros((h, 2), dtype=float)
            seq_b[:brk_steps, 0] = -1.0
            if brk_steps < h:
                seq_b[brk_steps:, 0] = resume_v
            templates.append(seq_b)
        for w0 in (0.75, -0.75):
            seq_r = np.zeros((h, 2), dtype=float)
            seq_r[: max(2, h // 3), 0] = -0.80
            seq_r[: max(2, h // 3), 1] = w0
            seq_r[max(2, h // 3) :, 0] = 0.50
            seq_r[max(2, h // 3) :, 1] = -w0
            templates.append(seq_r)
    else:
        # Forward-only yield: stop first half to let mover pass, then accelerate
        seq_y = np.zeros((h, 2), dtype=float)
        seq_y[half:, 0] = 0.80
        seq_y[half:, 1] = w_goal
        templates.append(seq_y)
    # 2-stage S-curve detour templates: turn hard first half, then straighten forward
    for sgn in (1.0, -1.0):
        seq1 = np.zeros((h, 2), dtype=float)
        seq1[:half, 0] = 0.25
        seq1[:half, 1] = sgn * 1.0
        seq1[half:, 0] = 0.95
        seq1[half:, 1] = -sgn * 0.25
        templates.append(seq1)

        seq2 = np.zeros((h, 2), dtype=float)
        seq2[:half, 0] = 0.70
        seq2[:half, 1] = sgn * 0.85
        seq2[half:, 0] = 0.95
        seq2[half:, 1] = -sgn * 0.45
        templates.append(seq2)

        # Wide smooth detour arc
        seq3 = np.zeros((h, 2), dtype=float)
        seq3[:, 0] = 0.85
        seq3[:, 1] = sgn * (1.0 - 0.8 * t_frac)
        templates.append(seq3)
    return np.asarray(templates, dtype=float)


class ScaleFreeModalMPPI:
    """Dimensionless Homotopy-Modal RC-PropESS MPPI controller & multimodal expert."""

    def __init__(self, config: ScaleFreeMPPIConfig | None = None, *, seed: int = 0):
        self.cfg = config or ScaleFreeMPPIConfig()
        self.rng = np.random.default_rng(seed)

    def _brake_horizon(self, drive: DimensionlessDrive) -> tuple[float, int]:
        """Physics-adaptive dimensionless stopping duration from known Pi_braking and linear_lag."""
        if not self.cfg.adaptive_brake:
            return float(self.cfg.brake_duration), int(self.cfg.brake_steps)
        t_brk = float(np.clip(
            1.05 / max(float(drive.braking), 0.4) + 0.50 * min(float(drive.linear_lag), 1.0),
            0.35, 1.25,
        ))
        n_steps = max(int(self.cfg.brake_steps), int(np.ceil(t_brk / 0.14)))
        return t_brk, n_steps

    def _horizon_dt_schedule(
        self, drive: DimensionlessDrive, *, has_dyn: bool, dt_sim_star: float | None = None
    ) -> np.ndarray:
        """Strictly dimensionless per-step dt* schedule aligned to physical hold dt_sim_star."""
        cfg = self.cfg
        H = cfg.horizon
        base_dt = cfg.dt_star_dyn if has_dyn else cfg.dt_star
        dt0 = max(base_dt, float(dt_sim_star)) if dt_sim_star is not None else base_dt
        return np.full(H, dt0, dtype=float)

    def _prefilter_points(
        self, drive: DimensionlessDrive, fp: PolygonFootprint, obs: Observation, *, seg_dt: float | np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        pts = obs.points
        vels = obs.obstacle_velocity
        acc = obs.obstacle_accel
        tube = obs.obstacle_tube
        if len(pts) == 0:
            return pts, vels, acc, tube
        if seg_dt is None:
            horizon_t = self.cfg.horizon * self.cfg.dt_star
            dt_ref = self.cfg.dt_star
        elif np.ndim(seg_dt) > 0:
            arr = np.asarray(seg_dt, dtype=float)
            horizon_t = float(np.sum(arr))
            dt_ref = float(arr[0])
        else:
            horizon_t = self.cfg.horizon * float(seg_dt)
            dt_ref = float(seg_dt)
        t_brk, _ = self._brake_horizon(drive)
        total_t = horizon_t + max(t_brk, self.cfg.multibackup_horizon, 3.0 * dt_ref)
        max_obs_v = float(np.max(np.linalg.norm(vels, axis=-1))) if len(vels) else 0.0
        extra_pad = self.cfg.static_extra_buffer + self.cfg.dyn_const_buffer
        if self.cfg.dyn_conformal_q > 0.0:
            t_max_eff = total_t + self.cfg.obs_packet_age
            if self.cfg.dyn_conformal_t_cap is not None:
                t_max_eff = min(t_max_eff, float(self.cfg.dyn_conformal_t_cap))
            r_max = 0.5 * self.cfg.dyn_conformal_q * t_max_eff * (t_max_eff + self.cfg.dt_ref_star)
            if self.cfg.dyn_conformal_cap is not None:
                r_max = min(r_max, float(self.cfg.dyn_conformal_cap))
            extra_pad += r_max
        max_reach = (
            fp.circumradius + total_t * (1.0 + max_obs_v)
            + obs.safety_clearance + self.cfg.ray_margin + self.cfg.dyn_buffer_L + extra_pad + 0.65 + 0.35
        )
        keep = np.sum(pts * pts, axis=-1) <= max_reach * max_reach
        return (
            pts[keep],
            vels[keep],
            None if acc is None else acc[keep],
            None if tube is None else tube[keep],
        )

    def _dynamic_ray_inflation(
        self,
        obs_speed: np.ndarray,
        is_dyn: np.ndarray,
        t_now: float,
        *,
        for_screen: bool = False,
        obs_accel: np.ndarray | None = None,
        obs_tube: np.ndarray | None = None,
    ) -> np.ndarray:
        """BR-V8.6 (legacy) or unified theory-v2 dynamic ray padding (0 for static rays)."""
        cfg = self.cfg
        if not np.any(is_dyn):
            return np.zeros_like(obs_speed)
        tube_term = obs_tube if obs_tube is not None else 0.0
        if cfg.dyn_margin_mode == "unified":
            r_conf = _conformal_radius(
                t_now,
                dyn_conformal_q=cfg.dyn_conformal_q,
                obs_packet_age=cfg.obs_packet_age,
                dt_ref_star=cfg.dt_ref_star,
                dyn_conformal_t_cap=cfg.dyn_conformal_t_cap,
                dyn_conformal_cap=cfg.dyn_conformal_cap,
            )
            return np.where(is_dyn, cfg.dyn_const_buffer + r_conf + tube_term, tube_term)
        if for_screen:
            if obs_accel is not None:
                # Exact BR-V8.6 dimensionless backup inflation: 0.19 L + tube* + min(0.60 L, 0.5 * a* * t*^2)
                accel_inf = np.minimum(0.60, 0.5 * obs_accel * (t_now * t_now))
                return np.where(is_dyn, cfg.dyn_buffer_L + tube_term + accel_inf, tube_term)
            ramp = min(1.0, t_now / 0.25)
            accel_inf = np.minimum(cfg.dyn_accel_cap, cfg.dyn_accel_coeff * (t_now * t_now))
            return np.where(
                is_dyn,
                ramp * cfg.dyn_buffer_L + 0.08 * t_now * obs_speed + accel_inf + tube_term,
                tube_term,
            )
        ramp = np.minimum(1.0, t_now / 0.35)
        if obs_accel is not None:
            accel_inf = np.minimum(0.35, 0.25 * obs_accel * (t_now * t_now))
        else:
            accel_inf = np.minimum(cfg.rollout_dyn_accel_cap, cfg.rollout_dyn_accel_coeff * (t_now * t_now))
        return np.where(
            is_dyn,
            ramp * cfg.rollout_dyn_buffer_L + 0.04 * t_now * obs_speed + accel_inf + tube_term,
            tube_term,
        )

    def _backup_policy_targets(self, min_v: float) -> np.ndarray:
        """Dimensionless BR-V8.6 escape backup targets strictly within [min_v, 1.0]."""
        mv = float(min_v)
        targets = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.85, 1.0],
            [0.85, -1.0],
            [0.35, 1.0],
            [0.35, -1.0],
        ]
        if mv < -0.05:
            targets.append([mv, 0.0])
            targets.append([mv, 1.0])
            targets.append([mv, -1.0])
        return np.asarray(targets, dtype=float)

    def _evaluate_batch(
        self,
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        obs: Observation,
        pts: np.ndarray,
        vels: np.ndarray,
        controls: np.ndarray,
        prev_u: np.ndarray,
        min_v: float,
        waypoints: np.ndarray | None = None,
        seg_dt: float | np.ndarray | None = None,
        obs_accel: np.ndarray | None = None,
        obs_tube: np.ndarray | None = None,
        guide_goal: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Vectorized dimensionless rollout + per-ray dynamic buffer + multi-backup terminal certification."""
        cfg = self.cfg
        N, H, _ = controls.shape
        state = np.zeros((N, 5), dtype=float)
        state[:, 3:] = obs.velocity

        safety = obs.safety_clearance + cfg.ray_margin + cfg.static_extra_buffer
        min_clr = np.full(N, np.inf)
        min_phys_clr = np.full(N, np.inf)
        clr_pen = np.zeros(N, dtype=float)
        br3_pen = np.zeros(N, dtype=float)
        elapsed = 0.0
        if seg_dt is None:
            dt_sched = np.full(H, cfg.dt_star, dtype=float)
        elif np.ndim(seg_dt) > 0:
            dt_sched = np.asarray(seg_dt, dtype=float)
        else:
            dt_sched = np.full(H, float(seg_dt), dtype=float)
        mid_idx = max(0, H // 2 - 1)
        mid_xy = np.zeros((N, 2), dtype=float)
        wp_cost = np.zeros(N, dtype=float)
        has_pts = len(pts) > 0
        obs_speed = np.linalg.norm(vels, axis=-1) if has_pts else np.zeros((0,), dtype=float)
        is_dyn = (
            ((obs_speed >= cfg.dyn_speed_thresh) | (obs_accel > 0.0))
            if (has_pts and obs_accel is not None)
            else ((obs_speed >= cfg.dyn_speed_thresh) if has_pts else np.zeros((0,), dtype=bool))
        )
        has_dyn = bool(np.any(is_dyn))
        inv_2brk = 0.5 / max(float(drive.braking), 0.35)

        def step_clearances_full(st: np.ndarray, t_now: float):
            p_now = pts + t_now * vels
            off = p_now[None, :, :] - st[:, None, :2]
            cc = np.cos(st[:, 2])[:, None]
            ss = np.sin(st[:, 2])[:, None]
            lx = cc * off[..., 0] + ss * off[..., 1]
            ly = -ss * off[..., 0] + cc * off[..., 1]
            raw_d = fp.signed_distance(np.stack((lx, ly), axis=-1))
            dyn_pad = self._dynamic_ray_inflation(
                obs_speed, is_dyn, t_now, for_screen=False, obs_accel=obs_accel, obs_tube=obs_tube,
            )
            hard_d = raw_d - (safety + dyn_pad[None, :])
            return hard_d, raw_d, lx, ly, cc, ss

        def step_clearances(st: np.ndarray, t_now: float) -> tuple[np.ndarray, np.ndarray]:
            hard_d, raw_d, _, _, _, _ = step_clearances_full(st, t_now)
            return np.min(hard_d, axis=-1), np.min(raw_d - safety, axis=-1)

        def check_clr(st, t_now, weight_soft: bool):
            nonlocal min_clr, min_phys_clr, clr_pen, br3_pen
            if not has_pts:
                return
            hard_d, raw_d, lx, ly, cc, ss = step_clearances_full(st, t_now)
            step_min = np.min(hard_d, axis=-1)
            min_clr = np.minimum(min_clr, step_min)
            min_phys_clr = np.minimum(min_phys_clr, np.min(raw_d - safety, axis=-1))
            if weight_soft:
                if not has_dyn:
                    margin_def = np.maximum(0.0, cfg.clr_band - np.maximum(step_min, 0.0))
                    clr_pen += margin_def * margin_def
                else:
                    # Dimensionless BR-V8.6 closing-speed stopping margin + BR3 dynamic cushion
                    # Robot body-frame relative velocity of each ray: v_obs_body - [v*, 0] - w* x r_body
                    vx_b = cc * vels[None, :, 0] + ss * vels[None, :, 1] - st[:, None, 3]
                    vy_b = -ss * vels[None, :, 0] + cc * vels[None, :, 1]
                    # Unit direction from robot toward ray (approximate outward normal)
                    rn = np.hypot(lx, ly) + 1e-6
                    v_close = np.maximum(0.0, -(lx * vx_b + ly * vy_b) / rn)
                    stop_d = (v_close * v_close) * inv_2brk
                    soft_band = np.where(
                        is_dyn[None, :],
                        np.clip(cfg.dyn_soft_band + stop_d, cfg.dyn_soft_band, 2.40),
                        np.clip(cfg.clr_band + 0.5 * stop_d, cfg.clr_band, 0.70),
                    )
                    soft_def = np.max(np.maximum(0.0, soft_band - np.maximum(raw_d - safety, 0.0)), axis=-1)
                    clr_pen += soft_def * soft_def
                    # Short-horizon BR3 dynamic protective tube (soft, never falsely invalidates tight corridors!)
                    if t_now <= 3.6:
                        br3_thresh = cfg.dyn_br3_band + np.minimum(0.55, 0.25 * v_close * t_now + 0.06 * (t_now * t_now))
                        dyn_def = np.where(
                            is_dyn[None, :],
                            np.maximum(0.0, br3_thresh - np.maximum(raw_d - safety, 0.0)),
                            0.0,
                        )
                        max_dyn_def = np.max(dyn_def, axis=-1)
                        br3_pen += max_dyn_def * max_dyn_def

        controls_eff = controls.copy()
        do_proj = (cfg.proj_frac > 0.0) and (N > 2) and (cfg.proj_horizon > 0) and has_pts
        n_keep = max(2, N - int(round(N * cfg.proj_frac))) if do_proj else N
        proj_h = min(int(cfg.proj_horizon), H) if do_proj else 0
        if (native.active() and fp.axis_aligned_box is not None and has_pts
                and np.ndim(safety) == 0 and waypoints is None):
            proj_cfg = None
            if do_proj and n_keep < N:
                proj_cfg = np.array(
                    [
                        float(n_keep),
                        float(proj_h),
                        float(min_v),
                        float(cfg.proj_hocbf_scale),
                        float(cfg.proj_cbf_margin),
                        float(cfg.proj_weights[0]),
                        float(cfg.proj_weights[1]),
                        float(fp.circumradius),
                    ],
                    dtype=float,
                )
            end_state, mid_xy, min_clr, clr_pen, br3_pen, min_phys_clr, controls_eff = native.rollout(
                self, drive, fp, obs, controls_eff, pts, vels, obs_speed, is_dyn,
                dt_sched, obs_accel, obs_tube, min_v, proj_cfg=proj_cfg,
            )
        else:
            inv_w0 = 1.0 / float(cfg.proj_weights[0])
            inv_w1 = 1.0 / float(cfg.proj_weights[1])
            ell_body = 0.5 * float(fp.circumradius)
            for t in range(H):
                dt_t = float(dt_sched[t])
                n_sub = max(cfg.substeps, int(np.ceil(dt_t / 0.14)))
                dt_sub = dt_t / n_sub
                if do_proj and t < proj_h and n_keep < N:
                    # Reference Python HOCBF projection matching C++17 project_rollout_cmd (<1e-12)
                    st_p = state[n_keep:]
                    r_n = len(st_p)
                    pts_t = pts + elapsed * vels
                    dx = pts_t[None, :, 0] - st_p[:, None, 0]
                    dy = pts_t[None, :, 1] - st_p[:, None, 1]
                    cc_p = np.cos(st_p[:, 2])[:, None]
                    ss_p = np.sin(st_p[:, 2])[:, None]
                    lpts = np.stack((cc_p * dx + ss_p * dy, -ss_p * dx + cc_p * dy), axis=-1)
                    lvel = np.stack(
                        (
                            cc_p * vels[None, :, 0] + ss_p * vels[None, :, 1],
                            -ss_p * vels[None, :, 0] + cc_p * vels[None, :, 1],
                        ),
                        axis=-1,
                    )
                    dyn_pad0 = self._dynamic_ray_inflation(
                        obs_speed, is_dyn, elapsed + dt_sub, for_screen=False, obs_accel=obs_accel, obs_tube=obs_tube,
                    )
                    pad_vec = np.broadcast_to(safety + dyn_pad0, (len(pts),)).astype(float)
                    eff_clr, a_raw, v_obs_r = _batch_box_or_poly_terms(drive, fp, lpts, lvel, pad_vec)
                    v_fwd = np.maximum(st_p[:, 3:4], 0.0)
                    l_look = ell_body + v_fwd * (0.5 * float(drive.linear_lag) + v_fwd / (2.5 * float(drive.braking)))
                    r_norm = np.hypot(lpts[..., 0], lpts[..., 1]) + 1e-6
                    front_flat = (a_raw[..., 0] < -0.5) & (lpts[..., 0] > 0.0) & (v_fwd > 0.05)
                    a_steer = a_raw.copy()
                    a_steer[..., 1] = np.where(front_flat, -float(drive.turn) * l_look * (lpts[..., 1] / r_norm), a_raw[..., 1])
                    v_safe, _ = hocbf_safe_closing_speed(
                        drive, a_raw, eff_clr, dt_hold=dt_t, safety_scale=cfg.proj_hocbf_scale
                    )
                    b_mat = v_obs_r + v_safe - float(cfg.proj_cbf_margin)
                    u_seg = controls_eff[n_keep:, t, :]
                    u_seg[:, 0] = np.clip(u_seg[:, 0], float(min_v), 1.0)
                    u_seg[:, 1] = np.clip(u_seg[:, 1], -1.0, 1.0)
                    m0_mat = np.einsum("rmi,ri->rm", a_steer, u_seg) + b_mat
                    viol_idx = np.flatnonzero(np.min(m0_mat, axis=-1) < 0.0)
                    for r_i in viol_idx:
                        m_row = m0_mat[r_i]
                        idx_k = np.argsort(m_row, kind="stable")[:4] if len(m_row) > 4 else np.arange(len(m_row))
                        a_s = a_steer[r_i, idx_k]
                        b_s = b_mat[r_i, idx_k]
                        u0, u1 = float(u_seg[r_i, 0]), float(u_seg[r_i, 1])
                        uo0, uo1 = u0, u1
                        n_c = len(idx_k)
                        ih0, ih1 = [0.0] * n_c, [0.0] * n_c
                        iu0, iu1 = 0.0, 0.0
                        for _ in range(3):
                            for m_i in range(n_c):
                                y0, y1 = u0 + ih0[m_i], u1 + ih1[m_i]
                                a0, a1 = float(a_s[m_i, 0]), float(a_s[m_i, 1])
                                val = a0 * y0 + a1 * y1 + float(b_s[m_i])
                                if val < 0.0:
                                    den = a0 * a0 * inv_w0 + a1 * a1 * inv_w1 + 1e-9
                                    st_p_val = val / den
                                    un0, un1 = y0 - st_p_val * (inv_w0 * a0), y1 - st_p_val * (inv_w1 * a1)
                                else:
                                    un0, un1 = y0, y1
                                ih0[m_i], ih1[m_i] = y0 - un0, y1 - un1
                                u0, u1 = un0, un1
                            yb0, yb1 = u0 + iu0, u1 + iu1
                            un0, un1 = _project_kinematic_scalar(yb0, yb1, float(min_v), False, None)
                            iu0, iu1 = yb0 - un0, yb1 - un1
                            u0, u1 = un0, un1
                        sh = float(np.hypot(u0 - uo0, u1 - uo1))
                        if sh > 0.90:
                            sc = 0.90 / sh
                            u0, u1 = _project_kinematic_scalar(uo0 + sc * (u0 - uo0), uo1 + sc * (u1 - uo1), float(min_v), False, None)
                        u_seg[r_i, 0], u_seg[r_i, 1] = u0, u1
                    controls_eff[n_keep:, t, :] = u_seg
                u_t = controls_eff[:, t, :]
                for s_i in range(n_sub):
                    state = drive.step(state, u_t, dt_sub)
                    elapsed += dt_sub
                    # Evaluate exact SDF at every substep for zero tunneling
                    check_clr(state, elapsed, weight_soft=(s_i == n_sub - 1))
                if t == mid_idx:
                    mid_xy = state[:, :2].copy()
                if waypoints is not None and len(waypoints) > 0:
                    # Distance to nearest waypoint along local path (optional BARN teacher guidance)
                    diff = state[:, None, :2] - waypoints[None, :, :]
                    wp_cost += np.min(np.linalg.norm(diff, axis=-1), axis=-1)

            end_state = state.copy()

            # Terminal multi-backup certification:
            # - Static scenes: verify robot can safely brake to zero (0, 0).
            # - Dynamic scenes (BR-V8.6): verify AT LEAST ONE escape policy (stop, swerve-L, swerve-R, [reverse])
            #   survives, preventing false rejection of valid dynamic evasive trajectories!
            t_brk, n_brk = self._brake_horizon(drive)
            dt_brk = t_brk / n_brk
            if has_pts:
                if not has_dyn:
                    zero_u = np.zeros((N, 2), dtype=float)
                    brake_state = state
                    t_b = elapsed
                    for _ in range(n_brk):
                        brake_state = drive.step(brake_state, zero_u, dt_brk)
                        t_b += dt_brk
                        check_clr(brake_state, t_b, weight_soft=False)
                else:
                    b_targets = [[0.0, 0.0], [0.85, 1.0], [0.85, -1.0]]
                    if min_v < -0.05:
                        b_targets.append([float(min_v), 0.0])
                    P = len(b_targets)
                    b_u = np.repeat(np.asarray(b_targets, dtype=float)[None, :, :], N, axis=0).reshape(N * P, 2)
                    b_st = np.repeat(state[:, None, :], P, axis=1).reshape(N * P, 5)
                    b_min = np.full(N * P, np.inf, dtype=float)
                    b_phys_min = np.full(N * P, np.inf, dtype=float)
                    t_b = elapsed
                    for _ in range(n_brk):
                        b_st = drive.step(b_st, b_u, dt_brk)
                        t_b += dt_brk
                        c_conf, c_phys = step_clearances(b_st, t_b)
                        b_min = np.minimum(b_min, c_conf)
                        b_phys_min = np.minimum(b_phys_min, c_phys)
                    best_backup = np.max(b_min.reshape(N, P), axis=1)
                    best_phys_backup = np.max(b_phys_min.reshape(N, P), axis=1)
                    min_clr = np.minimum(min_clr, best_backup)
                    min_phys_clr = np.minimum(min_phys_clr, best_phys_backup)

        # Strictly dimensionless cost assembly (units: L and T = L / v_max)
        target = obs.goal if guide_goal is None else np.asarray(guide_goal, dtype=float)
        g_dist0 = float(np.linalg.norm(target))
        true_g_dist0 = float(np.linalg.norm(obs.goal))
        g_vec_end = target[None, :] - end_state[:, :2]
        g_dist_end = np.linalg.norm(g_vec_end, axis=-1)
        g_dist_mid = np.linalg.norm(target[None, :] - mid_xy, axis=-1)

        # Progress cost (negative = good)
        cost = cfg.w_prog * (g_dist_end - g_dist0) + cfg.w_mid * (g_dist_mid - g_dist0)

        # Gentle heading alignment when not already at goal
        if g_dist0 > 0.45:
            g_ang = np.arctan2(g_vec_end[:, 1], g_vec_end[:, 0])
            ang_err = (end_state[:, 2] - g_ang + np.pi) % (2.0 * np.pi) - np.pi
            cost += cfg.w_head * (1.0 - np.cos(ang_err))

        # Optional local-path adherence (used only when teacher provides BARN local path waypoints)
        if waypoints is not None and len(waypoints) > 0:
            cost += 0.35 * (wp_cost / H)

        # Soft clearance, BR3 dynamic cushion, & hard violation/collision
        cost += cfg.w_clr * (clr_pen / H)
        if has_dyn:
            cost += cfg.w_dyn_br3 * (br3_pen / H)
        viol = np.maximum(0.0, -min_clr)
        unsafe = min_clr < 0.0
        if cfg.dyn_margin_mode == "unified":
            phys_viol = np.maximum(0.0, -min_phys_clr)
            phys_unsafe = min_phys_clr < 0.0
            # Lexicographic penalty separation: real physical static/mover collision strictly
            # outweighs virtual dynamic conformal halo penetration (prevents wall-slamming!).
            cost += np.where(phys_unsafe, 5.0 * cfg.w_coll * (1.0 + 12.0 * phys_viol), 0.0)
            cost += np.where(unsafe, cfg.w_coll * (0.25 + 3.0 * viol), 0.0)
        else:
            cost += np.where(unsafe, cfg.w_coll * (1.0 + 12.0 * viol), 0.0)

        # Smoothness & effort (computed on ACTUAL executed/projected controls_eff!)
        du0 = controls_eff[:, 0, :] - prev_u[None, :]
        du = np.diff(controls_eff, axis=1)
        smooth = (np.sum(du0 * du0, axis=-1) + np.sum(du * du, axis=(1, 2))) / H
        cost += cfg.w_smooth * smooth
        cost += cfg.w_ang * np.mean(controls_eff[..., 1] ** 2, axis=-1)
        if min_v < 0.0:
            cost += cfg.w_rev * np.mean(np.maximum(0.0, -controls_eff[..., 0]) ** 2, axis=-1)
        if true_g_dist0 > 0.65:
            cost += cfg.w_speed * np.mean(np.maximum(0.0, 0.35 - np.abs(controls_eff[..., 0])), axis=-1)

        return {
            "cost": cost,
            "min_clr": min_clr,
            "min_phys_clr": min_phys_clr,
            "clear": ~unsafe,
            "end_state": end_state,
            "controls": controls_eff,
        }

    def certify_sequence(
        self,
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        obs: Observation,
        sequence: np.ndarray,
        *,
        prev_u: np.ndarray | None = None,
        min_linear_command: float = -1.0,
        dt_sim_star: float | None = None,
    ) -> tuple[bool, float]:
        """Exact dimensionless safety + braking-backup check for a single (H, 2) or (1, 2) sequence."""
        seq = np.asarray(sequence, dtype=float)
        if seq.ndim == 1:
            seq = np.repeat(seq.reshape(1, 1, 2), self.cfg.horizon, axis=1)
        elif seq.ndim == 2:
            seq = seq[None, :, :]
        obs_speed = np.linalg.norm(obs.obstacle_velocity, axis=-1) if len(obs.obstacle_velocity) else np.zeros(0)
        has_dyn_obs = bool(
            (len(obs_speed) > 0 and np.any(obs_speed >= self.cfg.dyn_speed_thresh))
            or (obs.obstacle_accel is not None and np.any(obs.obstacle_accel > 0.0))
        )
        dt_sched = self._horizon_dt_schedule(drive, has_dyn=has_dyn_obs, dt_sim_star=dt_sim_star)
        h_seq = seq.shape[1]
        if len(dt_sched) < h_seq:
            dt_sched = np.concatenate([dt_sched, np.full(h_seq - len(dt_sched), dt_sched[-1], dtype=float)])
        else:
            dt_sched = dt_sched[:h_seq]
        pts, vels, acc, tube = self._prefilter_points(drive, fp, obs, seg_dt=dt_sched)
        p_u = np.zeros(2, dtype=float) if prev_u is None else np.asarray(prev_u, dtype=float)
        res = self._evaluate_batch(
            drive, fp, obs, pts, vels, seq, p_u, min_linear_command,
            seg_dt=dt_sched, obs_accel=acc, obs_tube=tube,
        )
        return bool(res["clear"][0]), float(res["min_clr"][0])

    def certify_action_with_brake(
        self,
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        obs: Observation,
        u_nom: np.ndarray,
        *,
        dt_sim_star: float = 0.05,
        min_linear_command: float = -1.0,
        extra_candidates: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, float]:
        """BR-V8.6 Dimensionless 4/5-Policy Multi-Backup Evasive Safety Screen.

        Advances candidate first-step command for dt_sim_star (exact hold duration, clipped
        to the dimensionless reachable acceleration box), then checks whether AT LEAST ONE
        escape backup policy (stop, straight-punch, swerve-left, swerve-right, and active
        reverse when bidirectional) maintains positive clearance over
        max(multibackup_horizon, 3 * dt_sim_star) with per-ray dynamic obstacle buffering.
        """
        # Reachable command box: ZOH per-hold box when fast_zoh (linear_lag <= 0.12),
        # full command box [min_v, 1] x [-1, 1] for lagged actuators so (u - v)/tau reaches full braking/turning authority!
        v_cur, w_cur = float(obs.velocity[0]), float(obs.velocity[1])
        dv_dn = float(drive.braking) * float(dt_sim_star)
        dv_up = float(drive.acceleration) * float(dt_sim_star)
        dw_lim = float(drive.angular_acceleration) * float(dt_sim_star)
        fast_zoh = bool(float(drive.linear_lag) <= 0.12 and float(drive.angular_lag) <= 0.12)
        if fast_zoh:
            v_lo = max(float(min_linear_command), v_cur - max(dv_dn, 0.25))
            v_hi = min(1.0, v_cur + max(dv_up, 0.25))
            w_lo = max(-1.0, w_cur - max(dw_lim, 0.45))
            w_hi = min(1.0, w_cur + max(dw_lim, 0.45))
        else:
            v_lo, v_hi = float(min_linear_command), 1.0
            w_lo, w_hi = -1.0, 1.0
        u_nom = np.array([
            np.clip(float(u_nom[0]), v_lo, v_hi),
            np.clip(float(u_nom[1]), w_lo, w_hi),
        ], dtype=float)
        if len(obs.points) == 0:
            return u_nom, False, np.inf

        pts, vels, acc, tube = self._prefilter_points(drive, fp, obs, seg_dt=max(self.cfg.dt_star_dyn, float(dt_sim_star)))
        if len(pts) == 0:
            return u_nom, False, np.inf

        t_brk, n_brk = self._brake_horizon(drive)
        obs_speed = np.linalg.norm(vels, axis=-1)
        is_dyn = (obs_speed >= self.cfg.dyn_speed_thresh) | (acc > 0.0) if acc is not None else (obs_speed >= self.cfg.dyn_speed_thresh)
        has_dyn = bool(np.any(is_dyn))
        # Static scenes use crisp brake_duration; dynamic scenes use BR-V8.6 3-hold multi-backup screen!
        t_bak = max(t_brk, float(self.cfg.multibackup_horizon), 3.0 * float(dt_sim_star)) if has_dyn else t_brk
        n_bak = max(n_brk, 6, int(np.ceil(t_bak / 0.16))) if has_dyn else max(n_brk, 6)
        n_step1 = max(2, int(np.ceil(float(dt_sim_star) / 0.10)))
        safety = obs.safety_clearance + self.cfg.ray_margin + self.cfg.static_extra_buffer
        b_targets = (
            self._backup_policy_targets(float(min_linear_command))
            if has_dyn else np.zeros((1, 2), dtype=float)
        )
        P = len(b_targets)

        def _zoh_arc(st_in: np.ndarray, cmd: np.ndarray, dt_arc: float) -> np.ndarray:
            """Exact dimensionless unicycle ZOH arc for fast-lag actuators (linear_lag <= 0.12)."""
            w_rad = float(drive.turn) * cmd[..., 1]
            half_turn = 0.5 * dt_arc * w_rad
            dist = dt_arc * cmd[..., 0] * np.sinc(half_turn / np.pi)
            hdg = st_in[..., 2] + half_turn
            out = st_in.copy()
            out[..., 0] += dist * np.cos(hdg)
            out[..., 1] += dist * np.sin(hdg)
            out[..., 2] += 2.0 * half_turn
            out[..., 3] = cmd[..., 0]
            out[..., 4] = cmd[..., 1]
            return out

        # Dimensionless beam angular coverage radius (use exact obstacle_tube if provided)
        if tube is not None:
            coverage_pad = tube
        elif has_dyn:
            n_rays = max(16, len(obs.points))
            ray_r = np.linalg.norm(pts, axis=-1)
            coverage_pad = np.where(is_dyn, np.minimum(0.10, 0.5 * ray_r * (2.0 * np.pi / n_rays)), 0.0)
        else:
            coverage_pad = np.zeros(len(pts), dtype=float)
        step1_dyn_pad = np.where(is_dyn, 0.015, 0.0)

        def eval_multibackup(cmds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            M = len(cmds)
            st = np.zeros((M, 5), dtype=float)
            st[:, 3:] = obs.velocity
            st_zoh = st.copy()
            step1_min = np.full(M, np.inf, dtype=float)
            step1_phys = np.full(M, np.inf, dtype=float)
            elapsed = 0.0

            def clr_vec(s_cur: np.ndarray, t_cur: float, *, use_screen_pad: bool) -> tuple[np.ndarray, np.ndarray]:
                p_now = pts + t_cur * vels
                off = p_now[None, :, :] - s_cur[:, None, :2]
                cc = np.cos(s_cur[:, 2])[:, None]
                ss = np.sin(s_cur[:, 2])[:, None]
                lx = cc * off[..., 0] + ss * off[..., 1]
                ly = -ss * off[..., 0] + cc * off[..., 1]
                if use_screen_pad or self.cfg.dyn_margin_mode == "unified":
                    dyn_pad = self._dynamic_ray_inflation(
                        obs_speed,
                        is_dyn,
                        t_cur,
                        for_screen=use_screen_pad,
                        obs_accel=acc,
                        obs_tube=(
                            coverage_pad
                            if (use_screen_pad or tube is not None)
                            else 0.5 * coverage_pad
                        ),
                    )
                else:
                    acc_s1 = (0.5 * acc * (t_cur * t_cur)) if acc is not None else 0.0
                    dyn_pad = step1_dyn_pad + acc_s1 + (coverage_pad if tube is not None else 0.5 * coverage_pad)
                raw_d = fp.signed_distance(np.stack((lx, ly), axis=-1))
                d_phys = raw_d - safety
                d_conf = d_phys - dyn_pad[None, :]
                return np.min(d_conf, axis=-1), np.min(d_phys, axis=-1)

            # First hold: exact dt_sim_star with fine substeps (worst-case of actuator lag + ZOH arc)
            dt_1 = float(dt_sim_star) / n_step1
            for _ in range(n_step1):
                st = drive.step(st, cmds, dt_1)
                elapsed += dt_1
                c_conf, c_phys = clr_vec(st, elapsed, use_screen_pad=False)
                step1_min = np.minimum(step1_min, c_conf)
                step1_phys = np.minimum(step1_phys, c_phys)
                if fast_zoh:
                    st_zoh = _zoh_arc(st_zoh, cmds, dt_1)
                    z_conf, z_phys = clr_vec(st_zoh, elapsed, use_screen_pad=False)
                    step1_min = np.minimum(step1_min, z_conf)
                    step1_phys = np.minimum(step1_phys, z_phys)

            # Branch into P backup escape policies over t_bak (with dynamic buffer + coverage)
            st_branch = st_zoh if fast_zoh else st
            b_u = np.repeat(b_targets[None, :, :], M, axis=0).reshape(M * P, 2)
            b_st = np.repeat(st_branch[:, None, :], P, axis=1).reshape(M * P, 5)
            b_prev = np.repeat(cmds[:, None, :], P, axis=1).reshape(M * P, 2)
            b_min = np.full(M * P, np.inf, dtype=float)
            b_phys = np.full(M * P, np.inf, dtype=float)
            t_cur = elapsed
            if fast_zoh and has_dyn:
                # Exact BR-V8.6 3-hold multi-backup: step by dt_sim_star with per-hold reachable box clipping
                n_holds = max(3, int(np.ceil(t_bak / max(float(dt_sim_star), 1e-3))))
                for _ in range(n_holds):
                    lo_v = np.maximum(float(min_linear_command), b_prev[:, 0] - dv_dn)
                    hi_v = np.minimum(1.0, b_prev[:, 0] + dv_up)
                    lo_w = np.maximum(-1.0, b_prev[:, 1] - dw_lim)
                    hi_w = np.minimum(1.0, b_prev[:, 1] + dw_lim)
                    b_prev = np.column_stack((np.clip(b_u[:, 0], lo_v, hi_v), np.clip(b_u[:, 1], lo_w, hi_w)))
                    b_st = _zoh_arc(b_st, b_prev, float(dt_sim_star))
                    t_cur += float(dt_sim_star)
                    c_conf, c_phys = clr_vec(b_st, t_cur, use_screen_pad=True)
                    b_min = np.minimum(b_min, c_conf)
                    b_phys = np.minimum(b_phys, c_phys)
            else:
                dt_b = t_bak / n_bak
                for _ in range(n_bak):
                    b_st = drive.step(b_st, b_u, dt_b)
                    t_cur += dt_b
                    c_conf, c_phys = clr_vec(b_st, t_cur, use_screen_pad=True)
                    b_min = np.minimum(b_min, c_conf)
                    b_phys = np.minimum(b_phys, c_phys)

            best_bak = np.max(b_min.reshape(M, P), axis=1)
            best_bak_phys = np.max(b_phys.reshape(M, P), axis=1)
            return step1_min, best_bak, step1_phys, best_bak_phys

        nom_s1, nom_bak, nom_s1_p, nom_bak_p = eval_multibackup(u_nom.reshape(1, 2))
        nom_s1_f, nom_bak_f = float(nom_s1[0]), float(nom_bak[0])
        nom_s1_pf, nom_bak_pf = float(nom_s1_p[0]), float(nom_bak_p[0])
        nom_clr = min(nom_s1_f, nom_bak_f)
        if nom_s1_f >= 0.0 and nom_bak_f >= 0.0:
            return u_nom, False, nom_clr

        v_ax = np.linspace(v_lo, v_hi, 9)
        w_ax = np.linspace(w_lo, w_hi, 11)
        grid = np.stack(np.meshgrid(v_ax, w_ax, indexing="ij"), axis=-1).reshape(-1, 2)
        b_clipped = np.column_stack((np.clip(b_targets[:, 0], v_lo, v_hi), np.clip(b_targets[:, 1], w_lo, w_hi)))
        cands_list = [grid, b_clipped]
        if extra_candidates is not None and len(extra_candidates) > 0:
            ec = np.asarray(extra_candidates, dtype=float).reshape(-1, 2).copy()
            ec[:, 0] = np.clip(ec[:, 0], v_lo, v_hi)
            ec[:, 1] = np.clip(ec[:, 1], w_lo, w_hi)
            cands_list.append(ec)
        cand_all = np.vstack(cands_list)
        s1_all, bak_all, s1_phys_all, bak_phys_all = eval_multibackup(cand_all)
        both_ok = (s1_all >= 0.0) & (bak_all >= 0.0)
        if np.any(both_ok):
            idx_ok = np.flatnonzero(both_ok)
            cands = cand_all[idx_ok]
            best_local = int(np.argmin(np.sum((cands - u_nom[None, :]) ** 2, axis=-1)))
            bi = int(idx_ok[best_local])
            return cand_all[bi].copy(), True, float(min(s1_all[bi], bak_all[bi]))
        if self.cfg.dyn_margin_mode == "unified":
            # Lexicographic physical-first recovery: NEVER trade real static/mover collision
            # (or sparse-ray wall grazing) for reducing penetration into a virtual conformal halo!
            phys_min_all = np.minimum(s1_phys_all, bak_phys_all)
            safe_wall_band = (s1_phys_all >= 0.04) & (bak_phys_all >= 0.04)
            both_phys = (s1_phys_all >= 0.0) & (bak_phys_all >= 0.0)
            if np.any(safe_wall_band):
                idx_p = np.flatnonzero(safe_wall_band)
                conf_score = np.minimum(s1_all[idx_p], bak_all[idx_p]) - 0.02 * (cand_all[idx_p, 1] ** 2)
                bi = int(idx_p[int(np.argmax(conf_score))])
                nom_safe_ok = (nom_s1_pf >= 0.04) and (nom_bak_pf >= 0.04)
                if (not nom_safe_ok) or (float(min(s1_all[bi], bak_all[bi])) > nom_clr + 1e-6):
                    return cand_all[bi].copy(), True, float(min(s1_all[bi], bak_all[bi]))
                return u_nom, False, nom_clr
            if np.any(both_phys):
                idx_p = np.flatnonzero(both_phys)
                # Prefer physical clearance margin before chasing virtual conformal halo
                score_p = phys_min_all[idx_p] + 0.15 * np.minimum(s1_all[idx_p], bak_all[idx_p])
                bi = int(idx_p[int(np.argmax(score_p))])
                nom_phys_ok = (nom_s1_pf >= 0.0) and (nom_bak_pf >= 0.0)
                if (not nom_phys_ok) or (float(phys_min_all[bi]) > min(nom_s1_pf, nom_bak_pf) + 1e-6):
                    return cand_all[bi].copy(), True, float(min(s1_all[bi], bak_all[bi]))
                return u_nom, False, nom_clr
            s1_p_ok = s1_phys_all >= 0.0
            if np.any(s1_p_ok):
                idx_p1 = np.flatnonzero(s1_p_ok)
                bi = int(idx_p1[int(np.argmax(bak_phys_all[idx_p1]))])
                if (nom_s1_pf < 0.0) or (float(bak_phys_all[bi]) > nom_bak_pf + 1e-6):
                    return cand_all[bi].copy(), True, float(min(s1_phys_all[bi], bak_phys_all[bi]))
                return u_nom, False, nom_clr
            bi = int(np.argmax(s1_phys_all))
            if float(s1_phys_all[bi]) > nom_s1_pf + 1e-6:
                return cand_all[bi].copy(), True, float(s1_phys_all[bi])
            return u_nom, False, nom_clr
        s1_ok = s1_all >= 0.0
        if np.any(s1_ok):
            idx_s1 = np.flatnonzero(s1_ok)
            best_local = int(np.argmax(bak_all[idx_s1]))
            bi = int(idx_s1[best_local])
            if (nom_s1_f < 0.0) or (float(bak_all[bi]) > nom_bak_f + 1e-6):
                return cand_all[bi].copy(), True, float(min(s1_all[bi], bak_all[bi]))
            return u_nom, False, nom_clr
        bi = int(np.argmax(s1_all))
        if float(s1_all[bi]) > nom_s1_f + 1e-6:
            return cand_all[bi].copy(), True, float(s1_all[bi])
        return u_nom, False, nom_clr

    def _modal_update(
        self,
        controls: np.ndarray,
        res: dict[str, np.ndarray],
        min_v: float,
        *,
        is_dynamic: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Homotopy-modal elite-ball filtering + RC-PropESS weighted update."""
        cfg = self.cfg
        costs = res["cost"]
        clear = res["clear"]
        end_st = res["end_state"]

        pool_idx = np.flatnonzero(clear)
        if len(pool_idx) == 0:
            # No strictly clear rollout: prioritize safety-first recovery!
            k_safe = max(1, len(costs) // 6)
            if cfg.dyn_margin_mode == "unified" and "min_phys_clr" in res:
                phys_idx = np.flatnonzero(res["min_phys_clr"] >= 0.0)
                if len(phys_idx) > 0:
                    order = np.argsort(-res["min_clr"][phys_idx])[:k_safe]
                    pool_idx = phys_idx[order]
                else:
                    pool_idx = np.argsort(-res["min_phys_clr"])[:k_safe]
            else:
                pool_idx = np.argsort(-res["min_clr"])[:k_safe]
            best_i = int(pool_idx[0])
        else:
            best_local = int(np.argmin(costs[pool_idx]))
            best_i = int(pool_idx[best_local])
        best_u = controls[best_i]
        best_xy = end_st[best_i, :2]
        best_yaw = float(end_st[best_i, 2])

        # Homotopy-modal elite ball around best_i (eliminates bimodal left/right averaging!)
        d_xy = np.linalg.norm(end_st[pool_idx, :2] - best_xy[None, :], axis=-1)
        d_yaw = np.abs((end_st[pool_idx, 2] - best_yaw + np.pi) % (2.0 * np.pi) - np.pi)
        d_u = np.sqrt(np.mean((controls[pool_idx] - best_u[None, :, :]) ** 2, axis=(1, 2)))
        in_ball = (
            (d_xy <= cfg.homotopy_xy_radius)
            & (d_yaw <= cfg.homotopy_yaw_radius)
            & (d_u <= cfg.homotopy_u_radius)
        )
        cluster_idx = pool_idx[in_ball]
        if len(cluster_idx) == 0:
            cluster_idx = np.array([best_i], dtype=int)

        ess_target = cfg.ess_ratio if is_dynamic else cfg.ess_ratio_static
        w, _ = _solve_rc_propess_weights(costs[cluster_idx], ess_target, cfg.lambda_min, cfg.lambda_max)
        u_mean = np.tensordot(w, controls[cluster_idx], axes=(0, 0))
        u_mean[:, 0] = np.clip(u_mean[:, 0], min_v, 1.0)
        u_mean[:, 1] = np.clip(u_mean[:, 1], -1.0, 1.0)
        return u_mean, best_u.copy(), cluster_idx, best_i

    def solve(
        self,
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        obs: Observation,
        *,
        min_linear_command: float = -1.0,
        prev_u: np.ndarray | None = None,
        warm_start: np.ndarray | None = None,
        proposals: np.ndarray | None = None,
        waypoints: np.ndarray | None = None,
        n_samples: int | None = None,
        n_iters: int | None = None,
        return_distinct_modes: bool = False,
        dt_sim_star: float | None = None,
        guide_goal: np.ndarray | None = None,
    ) -> dict:
        """Solve for an optimal safe dimensionless control sequence U* of shape (H, 2).

        Args:
            warm_start: optional single (H, 2) mean trajectory (e.g., shifted previous solution).
            proposals: optional (K, H, 2) multimodal proposals (e.g., from DCSVF-FlowPolicy).
            waypoints: optional (W, 2) local path waypoints in body frame (BARN teacher only).
            return_distinct_modes: if True, also return up to 2 distinct viable homotopy modes
                (e.g., left & right detours) for multimodal Flow Matching training!
        """
        cfg = self.cfg
        H = cfg.horizon
        N = int(cfg.n_samples if n_samples is None else n_samples)
        iters = int(cfg.n_iters if n_iters is None else n_iters)
        min_v = float(min_linear_command)
        p_u = np.zeros(2, dtype=float) if prev_u is None else np.asarray(prev_u, dtype=float)
        obs_speed_all = np.linalg.norm(obs.obstacle_velocity, axis=-1) if len(obs.obstacle_velocity) else np.zeros(0)
        has_dyn_all = bool(
            (len(obs_speed_all) > 0 and np.any(obs_speed_all >= cfg.dyn_speed_thresh))
            or (obs.obstacle_accel is not None and np.any(obs.obstacle_accel > 0.0))
        )
        dt_sched = self._horizon_dt_schedule(drive, has_dyn=has_dyn_all, dt_sim_star=dt_sim_star)

        pts, vels, acc, tube = self._prefilter_points(drive, fp, obs, seg_dt=dt_sched)
        has_dyn = bool(
            (len(vels) > 0 and np.any(np.linalg.norm(vels, axis=-1) >= cfg.dyn_speed_thresh))
            or (acc is not None and np.any(acc > 0.0))
        )
        if has_dyn != has_dyn_all:
            dt_sched = self._horizon_dt_schedule(drive, has_dyn=has_dyn, dt_sim_star=dt_sim_star)
        target_goal = obs.goal if guide_goal is None else np.asarray(guide_goal, dtype=float)
        templates = _canonical_templates(H, min_v, target_goal)

        def _align_h(arr: np.ndarray, target_h: int) -> np.ndarray:
            h_cur = arr.shape[-2]
            if h_cur == target_h:
                return arr
            if h_cur < target_h:
                pad = np.repeat(arr[..., -1:, :], target_h - h_cur, axis=-2)
                return np.concatenate([arr, pad], axis=-2)
            return arr[..., :target_h, :]

        # Build initial seed set from proposals + warm_start + canonical templates
        seed_list = []
        prop_aligned = None
        has_ws = False
        if proposals is not None and len(proposals) > 0:
            prop = _align_h(np.asarray(proposals, dtype=float).copy(), H)
            prop[..., 0] = np.clip(prop[..., 0], min_v, 1.0)
            prop[..., 1] = np.clip(prop[..., 1], -1.0, 1.0)
            prop_aligned = prop
            seed_list.append(prop)
        if warm_start is not None:
            ws_raw = np.asarray(warm_start, dtype=float).copy()
            if ws_raw.ndim == 2 and ws_raw.shape[1] == 2 and ws_raw.shape[0] >= 1:
                ws = _align_h(ws_raw, H)
                ws[:, 0] = np.clip(ws[:, 0], min_v, 1.0)
                ws[:, 1] = np.clip(ws[:, 1], -1.0, 1.0)
                seed_list.append(ws[None, :, :])
                has_ws = True
        seed_list.append(templates)
        seeds = np.concatenate(seed_list, axis=0)

        all_modes = []
        cand_actions = np.zeros((0, 2), dtype=float)
        u_mean = seeds[0].copy()
        best_u = seeds[0].copy()
        best_clear = False
        best_clr = -np.inf

        for it in range(iters):
            if it == 0:
                if prop_aligned is not None and len(prop_aligned) > 0:
                    # Guarantee Flow multimodal proposals + warm_start + key S-curve templates are all evaluated
                    n_prop = min(len(prop_aligned), max(4, N // 4))
                    det_list = [prop_aligned[:n_prop]]
                    if has_ws:
                        det_list.append(seed_list[1])
                    det_list.append(templates[: min(len(templates), max(12, N // 3))])
                    det_u = np.concatenate(det_list, axis=0)
                    n_rand = max(1, N - len(det_u))
                    n_rand_flow = max(1, int(0.70 * n_rand))
                    n_rand_tmpl = n_rand - n_rand_flow
                    flow_pool = np.concatenate(seed_list[:-1], axis=0)
                    noise_f = _correlated_noise(
                        self.rng, n_rand_flow, H,
                        cfg.noise_std_v * 0.65, cfg.noise_std_w * 0.65, cfg.temporal_corr,
                    )
                    rand_f = flow_pool[np.arange(n_rand_flow) % len(flow_pool)] + noise_f
                    if n_rand_tmpl > 0:
                        noise_t = _correlated_noise(
                            self.rng, n_rand_tmpl, H,
                            cfg.noise_std_v, cfg.noise_std_w, cfg.temporal_corr,
                        )
                        rand_t = templates[np.arange(n_rand_tmpl) % len(templates)] + noise_t
                        controls = np.concatenate([det_u, rand_f, rand_t], axis=0)
                    else:
                        controls = np.concatenate([det_u, rand_f], axis=0)
                else:
                    n_det = min(len(seeds), max(1, N // 2))
                    n_rand = max(1, N - n_det)
                    base_pool = seeds[: min(len(seeds), 10)]
                    idx_base = np.arange(n_rand) % len(base_pool)
                    noise = _correlated_noise(
                        self.rng, n_rand, H,
                        cfg.noise_std_v, cfg.noise_std_w, cfg.temporal_corr,
                    )
                    rand_u = base_pool[idx_base] + noise
                    controls = np.concatenate([seeds[:n_det], rand_u], axis=0)
            else:
                # Refinement iteration centered tightly around the elite mode u_mean & best_u
                n_rand = max(1, N - 2)
                noise = _correlated_noise(
                    self.rng, n_rand, H,
                    cfg.noise_std_v * 0.50, cfg.noise_std_w * 0.50, cfg.temporal_corr,
                )
                rand_u = u_mean[None, :, :] + noise
                controls = np.concatenate([u_mean[None, :, :], best_u[None, :, :], rand_u], axis=0)

            controls[..., 0] = np.clip(controls[..., 0], min_v, 1.0)
            controls[..., 1] = np.clip(controls[..., 1], -1.0, 1.0)

            res = self._evaluate_batch(
                drive, fp, obs, pts, vels, controls, p_u, min_v,
                waypoints=waypoints, seg_dt=dt_sched, obs_accel=acc, obs_tube=tube,
                guide_goal=guide_goal,
            )
            controls = res["controls"]
            u_mean, best_u, cluster_idx, best_i = self._modal_update(controls, res, min_v, is_dynamic=has_dyn)
            best_clear = bool(res["clear"][best_i])
            best_clr = float(res["min_clr"][best_i])
            if it == iters - 1:
                clr_i = np.flatnonzero(res["clear"])
                top_i = clr_i[np.argsort(res["cost"][clr_i])[:24]] if len(clr_i) > 0 else np.argsort(-res["min_clr"])[:16]
                cand_actions = controls[top_i, 0, :].copy()

            # On iteration 0, optionally harvest a second distinct viable homotopy mode (e.g. opposite detour side)
            if return_distinct_modes and it == 0:
                clear_idx = np.flatnonzero(res["clear"])
                if len(clear_idx) > 0:
                    all_modes.append(best_u.copy())
                    best_c = float(res["cost"][best_i])
                    best_xy = res["end_state"][best_i, :2]
                    d_xy_all = np.linalg.norm(res["end_state"][clear_idx, :2] - best_xy[None, :], axis=-1)
                    far_mask = (d_xy_all >= 0.70) & (res["cost"][clear_idx] <= best_c + 0.85)
                    if np.any(far_mask):
                        far_idx = clear_idx[far_mask]
                        alt_i = int(far_idx[int(np.argmin(res["cost"][far_idx]))])
                        all_modes.append(controls[alt_i].copy())

        # Final Theorem-3 forward-invariance certification: verify u_mean itself is strictly safe;
        # if convex averaging slightly grazed clearance, fall back losslessly to best_u!
        mean_res = self._evaluate_batch(
            drive, fp, obs, pts, vels, u_mean[None, :, :], p_u, min_v,
            waypoints=waypoints, seg_dt=dt_sched, obs_accel=acc, obs_tube=tube,
            guide_goal=guide_goal,
        )
        if bool(mean_res["clear"][0]):
            chosen = u_mean
            chosen_clear = True
            chosen_clr = float(mean_res["min_clr"][0])
        elif best_clear or float(mean_res["min_clr"][0]) < best_clr:
            chosen = best_u
            chosen_clear = best_clear
            chosen_clr = best_clr
        else:
            chosen = u_mean
            chosen_clear = False
            chosen_clr = float(mean_res["min_clr"][0])

        if return_distinct_modes and len(all_modes) == 0:
            all_modes = [chosen.copy()]

        return {
            "sequence": chosen,
            "action": chosen[0].copy(),
            "clear": chosen_clear,
            "min_clr": chosen_clr,
            "modes": all_modes,
            "candidate_actions": cand_actions,
        }
