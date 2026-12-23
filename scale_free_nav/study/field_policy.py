"""Data-free scalarization and an optional cheap MPPI trigger on the same field.

The four grid neighbours reflect local clearance sensitivity to a command.
This test samples a discretized predictive field. It is not a safety certificate.
"""

import numpy as np


def field_action(channels, turn, nav, previous, min_v):
    """Score the NxN velocity grid (4ch or 5ch). No hidden map, tracks or fitted weights."""
    reach, cbf, backup, progress = channels[:4]
    axis = np.linspace(-1.0, 1.0, reach.shape[0])
    v, w = np.meshgrid(axis, axis, indexing="ij")
    angle = np.arctan2(nav.goal[1], nav.goal[0])
    # Integrate yaw over the same 0.8 T* intent horizon approximately.
    yaw = turn * (0.2 * nav.velocity[1] + 0.6 * w)
    heading = np.cos(angle - yaw)
    change = (v - previous[0]) ** 2 + (w - previous[1]) ** 2
    merit = (
        1.0 * progress
        + 0.47 * heading
        + 0.20 * backup
        + 0.06 * cbf
        + 0.04 * reach
        - 0.035 * change
        - 0.045 * w * w
    )
    valid = v >= min_v - 1e-9
    positive = valid & (backup > np.tanh(0.035 / 0.15))
    if positive.any():
        score = np.where(positive, merit, -np.inf)
    else:
        # Prefer the least unsafe predicted stop if none clears the margin.
        score = np.where(valid, backup + 0.03 * merit, -np.inf)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    return np.array([axis[i], axis[j]])


def accepts(channels, action, nav, *, margin=0.055):
    """Check the enclosing cell of the action, including one-sided boundary cells."""
    if (
        np.linalg.norm(nav.goal) > 0.65
        and max(abs(action[0]), abs(nav.velocity[0])) < 0.16
    ):
        return False
    backup = channels[2]
    u = np.clip((action + 1.0) * 0.5 * (len(backup) - 1), 0.0, len(backup) - 1)
    i, j = np.minimum(np.floor(u).astype(int), len(backup) - 2)
    return bool(np.min(backup[i : i + 2, j : j + 2]) > np.tanh(margin / 0.15))


_CERT_KEYS = frozenset(
    {
        "clearance_scale",
        "horizon",
        "steps_per_phase",
        "stop_tolerance",
        "terminal_hold",
        "backup_model",
        "wheel_coupled",
        "ackermann_kappa",
        "use_exact_offset",
        "max_drift",
        "vel_gain",
        "dyn_speed_thresh",
        "dyn_const_buffer",
        "dyn_conformal_q",
        "obs_packet_age",
        "dt_ref_star",
        "dyn_conformal_t_cap",
        "dyn_conformal_cap",
        "stall_check",
        "proj_cbf_rate",
        "proj_dt_bak",
        "proj_steps",
        "proj_hocbf_scale",
        "proj_cbf_margin",
        "proj_weights",
    }
)


def _cert_kwargs(field_kwargs: dict) -> dict:
    return {k: v for k, v in field_kwargs.items() if k in _CERT_KEYS}


def _is_kinematically_feasible(
    action: np.ndarray,
    *,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    tol: float = 1e-9,
) -> bool:
    v, w = float(action[0]), float(action[1])
    if not (np.isfinite(v) and np.isfinite(w)):
        return False
    if v < float(min_linear_command) - tol or v > 1.0 + tol or abs(w) > 1.0 + tol:
        return False
    if wheel_coupled and (abs(v) + abs(w) > 1.0 + tol):
        return False
    if ackermann_kappa is not None and (abs(w) > float(ackermann_kappa) * abs(v) + tol):
        return False
    return True


def verify_candidate_tier2(
    action,
    nav,
    drive,
    footprint,
    *,
    backup_model: str = "full",
    horizon: float = 0.8,
    steps_per_phase: int = 12,
    stop_tolerance: float = 0.01,
    terminal_hold: float = 0.5,
    max_drift: float = 0.0,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    proj_cbf_rate: float | str = "hocbf",
    proj_dt_bak: float = 0.125,
    proj_steps: int = 6,
    proj_hocbf_scale: float = 0.80,
    proj_cbf_margin: float = 0.05,
    proj_weights: tuple[float, float] = (1.0, 0.25),
) -> tuple[bool, float, float]:
    """Direct single-command continuous-time Tier-2 verification (Eq. 3.10).

    Evaluates the candidate's full backup trajectory on `nav` and accounts for both
    geometric inter-sample clearance Lipschitz constant L_t and the exact time-rate
    upper bound of any active dynamic conformal inflation tube.
    Returns (passed, backup_clearance, required_eps).
    """
    from ..representation import (
        _dynamic_point_mask,
        backup_clearance_single,
        conformal_rate_upper_bound,
        lipschitz_constants,
    )

    u = np.asarray(action, dtype=float)
    if not _is_kinematically_feasible(
        u,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
    ):
        return False, float("-inf"), float("inf")
    u_clipped = np.clip(u, -1.0, 1.0)

    b_u, max_dt_sub, stop_t = backup_clearance_single(
        drive,
        footprint,
        nav,
        u_clipped,
        horizon=horizon,
        steps_per_phase=steps_per_phase,
        stop_tolerance=stop_tolerance,
        terminal_hold=terminal_hold,
        backup_model=backup_model,
        max_drift=max_drift,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
        vel_gain=vel_gain,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
        proj_cbf_rate=proj_cbf_rate,
        proj_dt_bak=proj_dt_bak,
        proj_steps=proj_steps,
        proj_hocbf_scale=proj_hocbf_scale,
        proj_cbf_margin=proj_cbf_margin,
        proj_weights=proj_weights,
    )
    max_obs_speed = (
        float(np.max(np.linalg.norm(nav.obstacle_velocity, axis=-1)))
        if len(nav.points) > 0
        else 0.0
    )
    _, _, l_t = lipschitz_constants(
        drive,
        footprint,
        horizon=horizon,
        stop_time_est=stop_t,
        terminal_hold=terminal_hold,
        stop_tolerance=stop_tolerance,
        max_obs_speed=max_obs_speed,
        max_drift=max_drift,
        vel_gain=vel_gain,
    )
    r_conf_rate = 0.0
    if float(dyn_conformal_q) > 0.0 and len(nav.points) > 0:
        is_dyn = _dynamic_point_mask(nav, dyn_speed_thresh)
        if bool(np.any(is_dyn)):
            t_total = float(horizon) + float(stop_t) + float(terminal_hold)
            r_conf_rate = conformal_rate_upper_bound(
                t_total,
                dyn_conformal_q=dyn_conformal_q,
                obs_packet_age=obs_packet_age,
                dt_ref_star=dt_ref_star,
                dyn_conformal_t_cap=dyn_conformal_t_cap,
                dyn_conformal_cap=dyn_conformal_cap,
            )
    tier2_eps_exact = 0.5 * (l_t + r_conf_rate) * max_dt_sub
    return bool(b_u > tier2_eps_exact), float(b_u), float(tier2_eps_exact)


def _grid_progress_candidates(
    channels: np.ndarray,
    *,
    min_linear_command: float = -1.0,
    top_k: int = 6,
) -> list[tuple[str, np.ndarray]]:
    """Extract top progress-maximizing positive-backup-margin actions from the 11x11 field."""
    backup_ch, prog_ch = channels[2], channels[3]
    n = len(backup_ch)
    axis = np.linspace(-1.0, 1.0, n)
    elig = (axis[:, None] >= float(min_linear_command) - 1e-9) & (backup_ch > 0.0)
    if not np.any(elig):
        return []
    ij = np.argwhere(elig)
    scores = prog_ch[ij[:, 0], ij[:, 1]]
    order = np.argsort(-scores)[: int(top_k)]
    return [
        (f"grid_{int(r)}_{int(c)}", np.array([float(axis[r]), float(axis[c])], dtype=float))
        for r, c in ij[order]
    ]


def certify_final_candidate_tier2(
    candidates: list[tuple[str, np.ndarray]],
    nav,
    drive,
    footprint,
    *,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    **tier2_kw,
) -> tuple[np.ndarray, bool, str, str, dict]:
    """Final Tier-2 veto arbitrator across an ordered candidate pool.

    Semantics (strict final veto):
      1. Evaluate the primary candidate (`candidates[0]`) first via exact Tier-2.
         If it passes, immediately accept it with zero extra overhead.
      2. If the primary candidate fails, evaluate every deduplicated fallback candidate
         in priority order (e.g., pre-occlusion action, diverse MPPI candidates closest to
         primary intent, zero-command brake, pure-turn, reverse brake). The first
         Tier-2-certified candidate is selected, vetoing the uncertified primary action.
      3. If NO candidate in the pool is Tier-2-certifiable, select the kinematically
         feasible candidate with minimum violation (`argmax(margin - required_eps)`),
         explicitly tagging the step as an uncertified event (`final_cert_ok=False`).

    Returns (u_final, final_cert_ok, final_cert_reason, final_source, audit_dict).
    """
    if not candidates:
        raise ValueError("Require at least one candidate action")

    primary_src, primary_raw = candidates[0]
    u_primary = np.asarray(primary_raw, dtype=float).reshape(2)
    p_ok, p_margin, p_eps = verify_candidate_tier2(
        u_primary,
        nav,
        drive,
        footprint,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
        **tier2_kw,
    )
    if p_ok:
        return (
            u_primary.copy(),
            True,
            "tier2",
            primary_src,
            {
                "veto_applied": False,
                "primary_source": primary_src,
                "primary_cert_ok": True,
                "primary_margin": p_margin,
                "primary_eps": p_eps,
                "final_margin": p_margin,
                "final_eps": p_eps,
                "n_candidates_checked": 1,
                "n_candidates_certified": 1,
                "uncertified_event": False,
                "rejected_primary_reason": None,
            },
        )

    p_feas = _is_kinematically_feasible(
        u_primary,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
    )
    p_reason = "reject_tier2" if p_feas else "reject_kinematic"
    seen: list[np.ndarray] = [u_primary]
    checked = 1
    best_u = u_primary.copy()
    best_src = primary_src
    best_margin = p_margin
    best_eps = p_eps
    best_excess = (p_margin - p_eps) if p_feas else float("-inf")
    best_feas = p_feas

    for src, raw_cand in candidates[1:]:
        u_c = np.asarray(raw_cand, dtype=float).reshape(2)
        if any(float(np.max(np.abs(u_c - s))) < 1e-6 for s in seen):
            continue
        if not _is_kinematically_feasible(
            u_c,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
        ):
            continue
        seen.append(u_c)
        checked += 1
        c_ok, c_margin, c_eps = verify_candidate_tier2(
            u_c,
            nav,
            drive,
            footprint,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
            **tier2_kw,
        )
        if c_ok:
            return (
                u_c.copy(),
                True,
                "tier2_veto_fallback",
                f"s2_veto_{src}",
                {
                    "veto_applied": True,
                    "primary_source": primary_src,
                    "primary_cert_ok": False,
                    "primary_margin": p_margin,
                    "primary_eps": p_eps,
                    "final_margin": c_margin,
                    "final_eps": c_eps,
                    "n_candidates_checked": checked,
                    "n_candidates_certified": 1,
                    "uncertified_event": False,
                    "rejected_primary_reason": p_reason,
                },
            )
        excess = c_margin - c_eps
        if (not best_feas) or (excess > best_excess):
            best_u = u_c.copy()
            best_src = src
            best_margin = c_margin
            best_eps = c_eps
            best_excess = excess
            best_feas = True

    return (
        best_u,
        False,
        "uncertified_min_violation",
        "s2_uncertified",
        {
            "veto_applied": bool(best_src != primary_src),
            "primary_source": primary_src,
            "primary_cert_ok": False,
            "primary_margin": p_margin,
            "primary_eps": p_eps,
            "final_margin": best_margin,
            "final_eps": best_eps,
            "n_candidates_checked": checked,
            "n_candidates_certified": 0,
            "uncertified_event": True,
            "rejected_primary_reason": p_reason,
            "min_violation_source": best_src,
        },
    )


def accepts_certified(
    channels,
    action,
    nav,
    drive,
    footprint,
    *,
    backup_raw=None,
    backup_zero_raw=None,
    backup_model: str = "full",
    clearance_scale: float = 0.15,
    horizon: float = 0.8,
    steps_per_phase: int = 12,
    stop_tolerance: float = 0.01,
    terminal_hold: float = 0.5,
    tier2: bool = True,
    use_exact_offset: bool = True,
    grid_obs_matched: bool = False,
    max_drift: float = 0.0,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    stall_check: bool = True,
    proj_cbf_rate: float | str = "hocbf",
    proj_dt_bak: float = 0.125,
    proj_steps: int = 6,
    proj_hocbf_scale: float = 0.80,
    proj_cbf_margin: float = 0.05,
    proj_weights: tuple[float, float] = (1.0, 0.25),
) -> tuple[bool, str]:
    """Two-tier closed-form Lipschitz continuous-time safety certificate (Theorem 3.4).

    Tier-1 (zero rollout): strictly restricted to static, drift-free, uninflated passive
    zero-command backup on the exact same observation point set (`grid_obs_matched=True`),
    covering both forward/reverse stop horizons and residual stop-tolerance motion.
    Tier-2 (direct single-command rollout): required whenever Tier-1 is ineligible
    (moving obstacles, conformal inflation, projected backup, packet age, or dense scan
    mismatch) or inconclusive; certifies u directly on `nav` via Eq. (3.10).
    """
    from ..representation import lipschitz_constants, static_residual_stop_margin

    if (
        stall_check
        and np.linalg.norm(nav.goal) > 0.65
        and max(abs(float(action[0])), abs(float(nav.velocity[0]))) < 0.16
    ):
        return False, "stall"

    u_raw = np.asarray(action, dtype=float)
    if not _is_kinematically_feasible(
        u_raw,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
    ):
        return False, "reject_kinematic"

    max_obs_speed = (
        float(np.max(np.linalg.norm(nav.obstacle_velocity, axis=-1)))
        if len(nav.points) > 0
        else 0.0
    )
    has_moving_obs = (max_obs_speed > 0.0) or (
        nav.obstacle_accel is not None and bool(np.any(nav.obstacle_accel > 0.0))
    )
    tier1_eligible = (
        bool(grid_obs_matched)
        and (backup_model == "full")
        and (not has_moving_obs)
        and (nav.obstacle_tube is None)
        and (float(max_drift) == 0.0)
        and (float(dyn_conformal_q) == 0.0)
        and (float(obs_packet_age) == 0.0)
    )

    if tier1_eligible:
        backup_grid = channels[2]
        n = len(backup_grid)
        axis = np.linspace(-1.0, 1.0, n)
        u = np.clip(u_raw, -1.0, 1.0)
        idx = np.clip(np.rint((u + 1.0) * 0.5 * (n - 1)).astype(int), 0, n - 1)
        c_star = np.array([axis[idx[0]], axis[idx[1]]], dtype=float)
        if backup_raw is not None:
            b_c = float(backup_raw[idx[0], idx[1]])
        else:
            val = float(backup_grid[idx[0], idx[1]])
            # Clamp strictly below 1.0 to remain conservative under float32 tanh saturation.
            val_clamped = float(np.clip(val, -1.0 + 1e-6, 1.0 - 1e-6))
            b_c = float(clearance_scale * np.arctanh(val_clamped))

        stop_t_max = max(
            float(drive.stop_time(np.array([1.0, 1.0]), stop_tolerance)),
            float(drive.stop_time(np.array([-1.0, 1.0]), stop_tolerance)),
        )
        l_v, l_w, l_t = lipschitz_constants(
            drive,
            footprint,
            horizon=horizon,
            stop_time_est=stop_t_max,
            terminal_hold=terminal_hold,
            stop_tolerance=stop_tolerance,
            max_obs_speed=0.0,
            max_drift=0.0,
            vel_gain=vel_gain,
        )
        dt_sub_grid = max(float(horizon), stop_t_max, float(terminal_hold)) / int(steps_per_phase)
        tier2_eps_grid = 0.5 * l_t * dt_sub_grid
        eps_res = static_residual_stop_margin(drive, footprint, stop_tolerance)
        if use_exact_offset:
            du = np.abs(u - c_star)
            lip_offset = float(du[0] * l_v + du[1] * l_w)
        else:
            h_g = 2.0 / (n - 1)
            lip_offset = 0.5 * h_g * (l_v + l_w)
        tier1_eps = lip_offset + tier2_eps_grid + eps_res
        if b_c > tier1_eps:
            return True, "tier1"
        if not tier2:
            return False, "reject_tier1"
        # Necessary condition strictly valid only in the Tier-1-eligible static regime.
        if b_c + lip_offset + eps_res <= 0.0:
            return False, "reject_tier2_pruned"
    elif not tier2:
        return False, "reject_tier1"

    passed, _, _ = verify_candidate_tier2(
        u_raw,
        nav,
        drive,
        footprint,
        backup_model=backup_model,
        horizon=horizon,
        steps_per_phase=steps_per_phase,
        stop_tolerance=stop_tolerance,
        terminal_hold=terminal_hold,
        max_drift=max_drift,
        vel_gain=vel_gain,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
        proj_cbf_rate=proj_cbf_rate,
        proj_dt_bak=proj_dt_bak,
        proj_steps=proj_steps,
        proj_hocbf_scale=proj_hocbf_scale,
        proj_cbf_margin=proj_cbf_margin,
        proj_weights=proj_weights,
    )
    if passed:
        return True, "tier2"
    return False, "reject_tier2"


def makes_progress(channels, action, *, margin=0.055, min_v=0.0):
    """Compare an action to the progress available among braking-feasible commands.

    Progress is reduction in current subgoal distance per unit normalized time.
    Only request planning when a forward alternative is predicted to make
    meaningful progress. This rule can veto a proposal, never authorize it.
    """
    backup, progress = channels[2:4]
    axis = np.linspace(-1.0, 1.0, len(backup))
    eligible = (axis[:, None] >= min_v) & (backup > np.tanh(margin / 0.15))
    best = np.max(progress, where=eligible, initial=0.0)
    if best <= 0.15:
        return True
    u = np.clip((np.asarray(action) + 1.0) * 0.5, 0.0, 1.0) * (len(axis) - 1)
    i, j = np.minimum(np.floor(u).astype(int), len(axis) - 2)
    a, b = u - (i, j)
    candidate = (
        np.array([1 - a, a]) @ progress[i : i + 2, j : j + 2] @ np.array([1 - b, b])
    )
    return bool(candidate >= 0.5 * best)


class FieldGateController:
    """One learned or analytic proposal, with cold MPPI in low-clearance cells.

    The grid uses the same 0.8 T* intent and 0.5 T* dwell as the student.
    The fallback receives the dense scan when the platform provides one.
    This gate is a heuristic, without continuous-time or unseen-object guarantees.
    """

    def __init__(
        self,
        policy,
        *,
        mppi_config=None,
        seed=7,
        margin=0.055,
        n_ode_steps=4,
        dense_check=False,
        progress_check=False,
        gate_mode="magic",
        field_kwargs=None,
    ):
        from ..flow_policy import FlowMPPIController
        from ..scale_free_mppi import ScaleFreeModalMPPI

        if gate_mode not in ("magic", "tier1", "tier1_tier2"):
            raise ValueError(f"Unknown gate_mode: {gate_mode}")
        self.dense_check = dense_check
        self.progress_check = progress_check
        self.margin = margin
        self.gate_mode = gate_mode
        self.field_kwargs = dict(field_kwargs or {})
        self.proposal = (
            None
            if policy is None
            else FlowMPPIController(
                policy,
                mppi_config=mppi_config,
                use_system2=False,
                n_ode_steps=n_ode_steps,
                seed=seed,
            )
        )
        self.mppi = ScaleFreeModalMPPI(mppi_config, seed=seed)
        self.reset()

    def reset(self):
        self.prev_seq = None
        self.total_steps = 0
        self.s2_triggers = 0
        self.s2_veto_interventions = 0
        self.uncertified_steps = 0
        self.last_trace = None
        if self.proposal is not None:
            self.proposal.reset()

    def act(
        self,
        obs_dict,
        drive,
        fp,
        nav_dense,
        *,
        min_linear_command,
        prev_u,
        dt_star,
        force_s2=False,
    ):
        self.total_steps += 1
        channels = obs_dict["field"]
        if self.proposal is None:
            u = field_action(
                channels, drive.turn, nav_dense, prev_u, min_linear_command
            )
        else:
            u, _ = self.proposal.act(
                obs_dict,
                drive,
                fp,
                nav_dense,
                min_linear_command=min_linear_command,
                prev_u=prev_u,
                dt_star=dt_star,
            )
        if force_s2:
            passed = False
        elif self.gate_mode == "magic":
            passed = accepts(channels, u, nav_dense, margin=self.margin)
        else:
            passed, _ = accepts_certified(
                channels,
                u,
                nav_dense,
                drive,
                fp,
                backup_raw=obs_dict.get("backup_raw"),
                backup_zero_raw=obs_dict.get("backup_zero_raw"),
                grid_obs_matched=bool(obs_dict.get("grid_obs_matched", False)),
                min_linear_command=min_linear_command,
                tier2=(self.gate_mode == "tier1_tier2"),
                **_cert_kwargs(self.field_kwargs),
            )
        if passed and self.progress_check:
            passed = makes_progress(
                channels, u, margin=self.margin, min_v=min_linear_command
            )
        if passed and self.dense_check:
            # Additional veto only. The policy/analytic proposal never sees this field.
            from ..representation import viability_field

            full = viability_field(
                drive,
                fp,
                nav_dense,
                steps_per_phase=12,
                terminal_hold=0.5,
                min_linear_command=min_linear_command,
            )
            passed = accepts(full.channels, u, nav_dense, margin=self.margin)
        if passed:
            self.prev_seq = None
            self.last_trace = {
                "u_final": np.asarray(u, dtype=float).copy(),
                "final_cert_ok": bool(self.gate_mode != "magic"),
                "final_cert_reason": "magic_heuristic" if self.gate_mode == "magic" else "tier1_tier2",
                "final_source": "s1",
                "veto_applied": False,
                "uncertified_event": False,
            }
            return u, False
        self.s2_triggers += 1
        kw = dict(min_linear_command=min_linear_command, dt_sim_star=dt_star)
        plan = self.mppi.solve(
            drive, fp, nav_dense, prev_u=prev_u, warm_start=self.prev_seq, **kw
        )
        self.prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
        u, _, _ = self.mppi.certify_action_with_brake(
            drive,
            fp,
            nav_dense,
            plan["action"],
            extra_candidates=plan["candidate_actions"],
            **kw,
        )
        if self.gate_mode != "magic":
            tier2_kw = {
                k: v for k, v in _cert_kwargs(self.field_kwargs).items()
                if k not in ("clearance_scale", "use_exact_offset", "stall_check")
            }
            cands: list[tuple[str, np.ndarray]] = [("s2_primary", u)]
            for scale in (0.75, 0.50, 0.25):
                cands.append((f"damp_{int(scale * 100)}", np.array([scale * float(u[0]), float(u[1])], dtype=float)))
            extra_cands = plan.get("candidate_actions")
            if extra_cands is not None and len(extra_cands) > 0:
                arr = np.asarray(extra_cands, dtype=float).reshape(-1, 2)
                order = np.argsort(np.linalg.norm(arr - u[None, :], axis=-1))
                for idx_k in order[:6]:
                    cands.append((f"mppi_{int(idx_k)}", arr[idx_k]))
            cands.extend(_grid_progress_candidates(channels, min_linear_command=min_linear_command, top_k=6))
            cands.append(("zero_steer", np.array([0.0, float(u[1])], dtype=float)))
            cands.append(("zero_brake", np.array([0.0, 0.0], dtype=float)))
            cands.append(("zero_turn_l", np.array([0.0, 1.0], dtype=float)))
            cands.append(("zero_turn_r", np.array([0.0, -1.0], dtype=float)))
            if min_linear_command < -1e-6:
                cands.append(("rev_brake", np.array([float(min_linear_command), 0.0], dtype=float)))
            u, cert_ok, cert_reason, final_src, audit = certify_final_candidate_tier2(
                cands, nav_dense, drive, fp, min_linear_command=min_linear_command, **tier2_kw
            )
            if audit["veto_applied"]:
                self.s2_veto_interventions += 1
            if not cert_ok:
                self.uncertified_steps += 1
            self.last_trace = {
                "u_final": u.copy(),
                "final_cert_ok": cert_ok,
                "final_cert_reason": cert_reason,
                "final_source": final_src,
                **audit,
            }
        else:
            self.last_trace = {
                "u_final": np.asarray(u, dtype=float).copy(),
                "final_cert_ok": False,
                "final_cert_reason": "magic_heuristic",
                "final_source": "s2_magic",
                "veto_applied": False,
                "uncertified_event": False,
            }
        return u, True
