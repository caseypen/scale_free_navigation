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

    Tier-1 (zero rollout): accepts if nearest grid cell c* clears the Lipschitz cell
    plus inter-sample bound.
    Tier-2 (narrow-gap single rollout): if Tier-1 is inconclusive, runs 1 exact backup
    rollout for the candidate continuous action u and accepts iff B_hat(u) > 0.5 * L_t * dt_sub.
    """
    from ..representation import backup_clearance_single, lipschitz_constants

    if (
        stall_check
        and np.linalg.norm(nav.goal) > 0.65
        and max(abs(float(action[0])), abs(float(nav.velocity[0]))) < 0.16
    ):
        return False, "stall"

    backup_grid = channels[2]
    n = len(backup_grid)
    axis = np.linspace(-1.0, 1.0, n)
    u = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    idx = np.clip(np.rint((u + 1.0) * 0.5 * (n - 1)).astype(int), 0, n - 1)
    c_star = np.array([axis[idx[0]], axis[idx[1]]], dtype=float)
    if backup_raw is not None:
        b_c = float(backup_raw[idx[0], idx[1]])
    else:
        val = float(backup_grid[idx[0], idx[1]])
        # Clamp strictly below 1.0 to remain conservative under float32 tanh saturation.
        val_clamped = float(np.clip(val, -1.0 + 1e-6, 1.0 - 1e-6))
        b_c = float(clearance_scale * np.arctanh(val_clamped))

    max_obs_speed = (
        float(np.max(np.linalg.norm(nav.obstacle_velocity, axis=-1)))
        if len(nav.points) > 0
        else 0.0
    )
    stop_t_max = float(drive.stop_time(np.array([1.0, 1.0]), stop_tolerance))
    l_v, l_w, l_t = lipschitz_constants(
        drive,
        footprint,
        horizon=horizon,
        stop_time_est=stop_t_max,
        terminal_hold=terminal_hold,
        stop_tolerance=stop_tolerance,
        max_obs_speed=max_obs_speed,
        max_drift=max_drift,
        vel_gain=vel_gain,
    )
    dt_sub_grid = max(float(horizon), stop_t_max, float(terminal_hold)) / int(steps_per_phase)
    tier2_eps_grid = 0.5 * l_t * dt_sub_grid
    if use_exact_offset:
        du = np.abs(u - c_star)
        lip_offset = float(du[0] * l_v + du[1] * l_w)
    else:
        h_g = 2.0 / (n - 1)
        lip_offset = 0.5 * h_g * (l_v + l_w)
    tier1_eps = lip_offset + tier2_eps_grid
    # For projected_cbf, keep Tier-1 Lipschitz bound strictly on passive zero-brake B_zero;
    # rescued collaborative cells are verified via exact single-command Tier-2 rollout.
    b_c_tier1 = (
        float(backup_zero_raw[idx[0], idx[1]])
        if (backup_model == "projected_cbf" and backup_zero_raw is not None)
        else b_c
    )

    if b_c_tier1 > tier1_eps:
        return True, "tier1"
    if not tier2:
        return False, "reject_tier1"
    # Necessary condition by Lipschitz continuity for u to possibly pass Tier-2 (open-loop models).
    if backup_model != "projected_cbf" and (b_c + lip_offset <= 0.0):
        return False, "reject_tier2_pruned"

    b_u, max_dt_sub, _ = backup_clearance_single(
        drive,
        footprint,
        nav,
        u,
        horizon=horizon,
        steps_per_phase=steps_per_phase,
        stop_tolerance=stop_tolerance,
        terminal_hold=terminal_hold,
        backup_model=backup_model,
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
    tier2_eps_exact = 0.5 * l_t * max_dt_sub
    if b_u > tier2_eps_exact:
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
        return u, True
