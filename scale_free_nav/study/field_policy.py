"""Data-free scalarization and an optional cheap MPPI trigger on the same field.

The four grid neighbours reflect local clearance sensitivity to a command.
This test samples a discretized predictive field. It is not a safety certificate.
"""

import numpy as np


def field_action(channels, turn, nav, previous, min_v):
    """Score the 11x11 velocity grid. No hidden map, tracks or fitted weights."""
    reach, cbf, backup, progress = channels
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
    ):
        from ..flow_policy import FlowMPPIController
        from ..scale_free_mppi import ScaleFreeModalMPPI

        self.dense_check = dense_check
        self.progress_check = progress_check
        self.margin = margin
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
        passed = not force_s2 and accepts(channels, u, nav_dense, margin=self.margin)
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
