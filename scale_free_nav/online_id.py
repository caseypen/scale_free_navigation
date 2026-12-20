"""Analytical decoupled Bayesian grid filter for online drive parameter identification.

Identifies unknown or drifting actuator dynamics (acceleration, braking, linear lag,
angular acceleration, angular lag) directly from command-velocity transitions using
the exact vectorized `_actuator_step` ODE in `dynamics.py`. Requires zero neural
training and produces both posterior-mean and safety-aware conservative estimates.
"""

from dataclasses import dataclass

import numpy as np

from .dynamics import DimensionlessDrive, _actuator_step


@dataclass(frozen=True)
class PriorSpec:
    """Multiplicative uncertainty bounds around a nominal DimensionlessDrive."""

    acc_range: tuple[float, float] = (0.70, 1.30)
    brk_range: tuple[float, float] = (0.50, 1.35)
    lin_lag_range: tuple[float, float] = (0.60, 1.65)
    ang_acc_range: tuple[float, float] = (0.65, 1.35)
    ang_lag_range: tuple[float, float] = (0.60, 1.65)
    n_acc: int = 5
    n_brk: int = 9
    n_lin_lag: int = 7
    n_ang_acc: int = 7
    n_ang_lag: int = 7


def _weighted_quantile(values, weights, q):
    """Exact weighted quantile of 1D values in [0, 1]."""
    order = np.argsort(values)
    sorted_vals = values[order]
    cdf = np.cumsum(weights[order])
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, sorted_vals))


class BayesianDriveID:
    """Decoupled linear (3D) and angular (2D) Bayesian HMM grid filter over Pi."""

    def __init__(
        self,
        nominal: DimensionlessDrive,
        *,
        prior: PriorSpec = PriorSpec(),
        obs_sigma_v: float = 0.025,
        obs_sigma_w: float = 0.035,
        forgetting: float = 0.96,
        jump_floor: float = 2e-3,
        min_spread: float = 2e-3,
    ):
        if obs_sigma_v <= 0 or obs_sigma_w <= 0:
            raise ValueError("Observation noise standard deviations must be positive")
        if not 0 < forgetting <= 1 or not 0 <= jump_floor < 1:
            raise ValueError("Invalid forgetting factor or jump floor")
        self.nominal = nominal
        self.prior = prior
        self.obs_sigma_v = float(obs_sigma_v)
        self.obs_sigma_w = float(obs_sigma_w)
        self.forgetting = float(forgetting)
        self.jump_floor = float(jump_floor)
        self.min_spread = float(min_spread)

        # Build decoupled deterministic grids around nominal parameters.
        acc = np.maximum(
            0.15, nominal.acceleration * np.linspace(*prior.acc_range, prior.n_acc)
        )
        brk = np.maximum(
            0.15, nominal.braking * np.linspace(*prior.brk_range, prior.n_brk)
        )
        llag = np.maximum(
            0.02,
            nominal.linear_lag * np.linspace(*prior.lin_lag_range, prior.n_lin_lag),
        )
        A, B, L = np.meshgrid(acc, brk, llag, indexing="ij")
        self._lin_acc = A.ravel()
        self._lin_brk = B.ravel()
        self._lin_lag = L.ravel()
        self._lin_prior = np.full(
            len(self._lin_acc), 1.0 / len(self._lin_acc), dtype=float
        )
        self._lin_weights = self._lin_prior.copy()

        aacc = np.maximum(
            0.20,
            nominal.angular_acceleration
            * np.linspace(*prior.ang_acc_range, prior.n_ang_acc),
        )
        alag = np.maximum(
            0.02,
            nominal.angular_lag * np.linspace(*prior.ang_lag_range, prior.n_ang_lag),
        )
        AA, AL = np.meshgrid(aacc, alag, indexing="ij")
        self._ang_acc = AA.ravel()
        self._ang_lag = AL.ravel()
        self._ang_prior = np.full(
            len(self._ang_acc), 1.0 / len(self._ang_acc), dtype=float
        )
        self._ang_weights = self._ang_prior.copy()

        self.updates = 0
        self.linear_excitations = 0
        self.angular_excitations = 0

    def reset(self):
        self._lin_weights = self._lin_prior.copy()
        self._ang_weights = self._ang_prior.copy()
        self.updates = 0
        self.linear_excitations = 0
        self.angular_excitations = 0

    def update(self, prev_velocity, command, next_velocity, dt):
        """Ingest one dimensionless transition (v_t, u_t, v_{t+1}, dt*)."""
        prev_v, prev_w = float(prev_velocity[0]), float(prev_velocity[1])
        cmd_v, cmd_w = float(command[0]), float(command[1])
        next_v, next_w = float(next_velocity[0]), float(next_velocity[1])
        dt = float(dt)
        self.updates += 1

        # Linear channel exact ODE prediction across all hypotheses.
        pred_v, _ = _actuator_step(
            prev_v, cmd_v, self._lin_lag, self._lin_acc, self._lin_brk, dt
        )
        if np.std(pred_v) >= self.min_spread:
            self.linear_excitations += 1
            self._lin_weights = self._bayes_step(
                self._lin_weights, self._lin_prior, pred_v, next_v, self.obs_sigma_v
            )

        # Angular channel exact ODE prediction across all hypotheses.
        pred_w, _ = _actuator_step(
            prev_w, cmd_w, self._ang_lag, self._ang_acc, self._ang_acc, dt
        )
        if np.std(pred_w) >= self.min_spread:
            self.angular_excitations += 1
            self._ang_weights = self._bayes_step(
                self._ang_weights, self._ang_prior, pred_w, next_w, self.obs_sigma_w
            )

    def _bayes_step(self, weights, prior, pred, obs, sigma):
        # Mix with a small prior jump floor to remain responsive to mid-episode drift.
        mixed = (1.0 - self.jump_floor) * weights + self.jump_floor * prior
        log_prior = self.forgetting * np.log(np.maximum(mixed, 1e-30))
        log_lik = -0.5 * ((obs - pred) / sigma) ** 2
        log_post = log_prior + log_lik
        log_post -= np.max(log_post)
        post = np.exp(log_post)
        post /= np.sum(post)
        return post

    def estimate_mean(self) -> DimensionlessDrive:
        """Posterior expected DimensionlessDrive."""
        lw, aw = self._lin_weights, self._ang_weights
        return DimensionlessDrive(
            turn=self.nominal.turn,
            acceleration=float(lw @ self._lin_acc),
            braking=float(lw @ self._lin_brk),
            angular_acceleration=float(aw @ self._ang_acc),
            linear_lag=float(lw @ self._lin_lag),
            angular_lag=float(aw @ self._ang_lag),
        )

    def estimate_safe(self, quantile: float = 0.15) -> DimensionlessDrive:
        """Safety-aware conservative estimate using lower capability / upper lag quantiles."""
        if not 0 < quantile <= 0.5:
            raise ValueError("Conservative quantile must lie in (0, 0.5]")
        lw, aw = self._lin_weights, self._ang_weights
        return DimensionlessDrive(
            turn=self.nominal.turn,
            acceleration=_weighted_quantile(self._lin_acc, lw, quantile),
            braking=_weighted_quantile(self._lin_brk, lw, quantile),
            angular_acceleration=_weighted_quantile(self._ang_acc, aw, quantile),
            linear_lag=_weighted_quantile(self._lin_lag, lw, 1.0 - quantile),
            angular_lag=_weighted_quantile(self._ang_lag, aw, 1.0 - quantile),
        )

    def credible_intervals(self, alpha: float = 0.10) -> dict[str, tuple[float, float]]:
        """Return (low, high) central (1 - alpha) credible intervals per parameter."""
        lo, hi = alpha / 2.0, 1.0 - alpha / 2.0
        lw, aw = self._lin_weights, self._ang_weights
        return {
            "acceleration": (
                _weighted_quantile(self._lin_acc, lw, lo),
                _weighted_quantile(self._lin_acc, lw, hi),
            ),
            "braking": (
                _weighted_quantile(self._lin_brk, lw, lo),
                _weighted_quantile(self._lin_brk, lw, hi),
            ),
            "linear_lag": (
                _weighted_quantile(self._lin_lag, lw, lo),
                _weighted_quantile(self._lin_lag, lw, hi),
            ),
            "angular_acceleration": (
                _weighted_quantile(self._ang_acc, aw, lo),
                _weighted_quantile(self._ang_acc, aw, hi),
            ),
            "angular_lag": (
                _weighted_quantile(self._ang_lag, aw, lo),
                _weighted_quantile(self._ang_lag, aw, hi),
            ),
        }


def stopping_distance(
    model: DimensionlessDrive, speed: float, reaction_time: float = 0.0
) -> float:
    """Forward distance under constant speed for reaction_time then a zero command.

    Assumes straight-line motion with first-order lag and a hard braking limit.
    This is a diagnostic, not a guarantee for unknown queued commands.
    """
    if (
        not np.isfinite([speed, reaction_time]).all()
        or not 0 <= speed <= 1
        or reaction_time < 0
    ):
        raise ValueError(
            "Expected normalized forward speed and nonnegative reaction time"
        )
    transition = model.braking * model.linear_lag
    return speed * (reaction_time + model.linear_lag) + max(
        0.0, speed - transition
    ) ** 2 / (2 * model.braking)


class DelayAwareDriveID:
    """Bank of causal drive estimators, one for each discrete input delay.

    Score the command hypotheses with their one-step predictive likelihoods
    before incorporating each observation. Frequency, length, velocity scales
    and maximum turn are provided. The unknowns are bounded by the prior grids.
    """

    def __init__(self, nominal, max_delay=2, retention=0.96, **kwargs):
        if max_delay < 0 or not 0 < retention <= 1:
            raise ValueError("Invalid maximum delay or score retention")
        self.retention = retention
        self.filters = [
            BayesianDriveID(nominal, **kwargs) for _ in range(max_delay + 1)
        ]
        self.reset()

    def reset(self):
        for f in self.filters:
            f.reset()
        self.scores = np.zeros(len(self.filters))
        self.history = []

    @property
    def delay_steps(self):
        return int(np.argmax(self.scores))

    @property
    def selected(self):
        return self.filters[self.delay_steps]

    @property
    def probabilities(self):
        w = np.exp(self.scores - self.scores.max())
        return w / w.sum()

    def update(self, prev_velocity, command, next_velocity, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Duration must be finite and positive")
        self.history.insert(0, np.asarray(command, dtype=float).copy())
        self.history = self.history[: len(self.filters)]
        if len(self.history) < len(self.filters):
            # Do not invent applied commands before the start of observation.
            return
        for j, (f, u) in enumerate(zip(self.filters, self.history)):
            pv = _actuator_step(
                prev_velocity[0], u[0], f._lin_lag, f._lin_acc, f._lin_brk, dt
            )[0]
            pw = _actuator_step(
                prev_velocity[1], u[1], f._ang_lag, f._ang_acc, f._ang_acc, dt
            )[0]
            score = 0.0
            for y, p, s, w in (
                (next_velocity[0], pv, f.obs_sigma_v, f._lin_weights),
                (next_velocity[1], pw, f.obs_sigma_w, f._ang_weights),
            ):
                score += np.log(
                    max(1e-30, float(w @ np.exp(-0.5 * ((p - y) / s) ** 2)))
                )
            self.scores[j] = self.retention * self.scores[j] + score
            f.update(prev_velocity, u, next_velocity, dt)


class OnlinePlantID:
    """Strictly causal, Buckingham-Pi scale-invariant online plant estimator.

    Jointly tracks from closed-loop odometry transitions ``(v_t, u_sent_t -> v_{t+1})``:
      1. Discrete actuator command delay ``delay_hat in {0, 1, ..., max_delay}``
      2. Effective traction / acceleration-braking scale ``accel_scale in [0.45, 1.0]``
      3. Speed-dependent yaw slip ``yaw_slip`` and dimensionless steering drift
         ``yaw_bias_star = yaw_bias / omega_max`` via forgetting-factor RLS.

    All internal regressions operate purely in dimensionless velocity units
    ``(v* = v / v_max, w* = w / omega_max, dt* = dt * v_max / L)`` so that
    two robots scaled by 800x with identical dimensionless Pi parameters produce
    bit-identical posterior trajectories (< 1e-12).
    """

    def __init__(
        self,
        phys,
        dt: float,
        *,
        v_min: float | None = None,
        max_delay: int = 2,
    ):
        self.phys = phys
        self.d_nom: DimensionlessDrive = phys.dimensionless()
        self.dt = float(dt)
        self.dt_star = float(dt) / float(phys.time_scale)
        self.v_max = float(phys.v_max)
        self.v_min_norm = -1.0 if v_min is None else float(v_min) / max(1e-12, self.v_max)
        self.w_max = float(phys.omega_max)
        self.max_delay = int(max(0, max_delay))
        self.reset()

    def reset(self) -> None:
        self.cmd_hist: list[np.ndarray] = []  # dimensionless [v*, w*] clipped into nominal box
        # Mild prior favoring delay=0 on clean plants until evidence separates hypotheses
        self.delay_ll = np.array(
            [0.0] + [-0.35 * (d ** 1.7) for d in range(1, self.max_delay + 1)],
            dtype=float,
        )
        self.delay_hat: int = 0
        self.yaw_slip: float = 0.0
        self.yaw_bias_star: float = 0.0
        self._P = np.diag([0.25, 0.05])
        self.accel_scale: float = 1.0
        self.n_updates: int = 0

    @property
    def yaw_bias(self) -> float:
        """Estimated physical yaw drift bias [rad/s]."""
        return float(self.yaw_bias_star * self.w_max)

    @property
    def has_mismatch(self) -> bool:
        return bool(
            (self.delay_hat > 0)
            or (self.accel_scale < 0.92)
            or (abs(self.yaw_slip) > 0.05)
            or (abs(self.yaw_bias_star) > 0.012)
        )

    def _clip_nom_star(self, v_prev_star: np.ndarray, cmd_star: np.ndarray) -> np.ndarray:
        dv = self.d_nom.acceleration * self.dt_star
        dw = self.d_nom.angular_acceleration * self.dt_star
        v_c = float(
            np.clip(
                cmd_star[0],
                max(self.v_min_norm, v_prev_star[0] - dv),
                min(1.0, v_prev_star[0] + dv),
            )
        )
        w_c = float(
            np.clip(
                cmd_star[1],
                max(-1.0, v_prev_star[1] - dw),
                min(1.0, v_prev_star[1] + dw),
            )
        )
        return np.array([v_c, w_c], dtype=float)

    def _eff_w_star(self, u_star: np.ndarray) -> float:
        vfrac = abs(float(u_star[0]))
        return float(u_star[1]) * (1.0 - self.yaw_slip * vfrac) + self.yaw_bias_star * vfrac

    def update(self, v_prev_phys, cmd_sent_phys, v_next_phys) -> None:
        """Ingest one physical transition (v_t, u_cmd_t -> v_{t+1}) in [m/s, rad/s]."""
        v0 = np.array([float(v_prev_phys[0]) / self.v_max, float(v_prev_phys[1]) / self.w_max], dtype=float)
        u_raw = np.array([float(cmd_sent_phys[0]) / self.v_max, float(cmd_sent_phys[1]) / self.w_max], dtype=float)
        v1 = np.array([float(v_next_phys[0]) / self.v_max, float(v_next_phys[1]) / self.w_max], dtype=float)
        self.update_dimensionless(v0, u_raw, v1)

    def update_dimensionless(self, v0_star: np.ndarray, cmd_star: np.ndarray, v1_star: np.ndarray) -> None:
        """Ingest one dimensionless transition (v_t*, u_cmd_t* -> v_{t+1}*)."""
        u_nom = self._clip_nom_star(v0_star, cmd_star)
        self.cmd_hist.append(u_nom)
        if len(self.cmd_hist) > max(6, self.max_delay + 4):
            self.cmd_hist.pop(0)
        self.n_updates += 1

        dv_nom = self.d_nom.acceleration * self.dt_star
        dw_nom = self.d_nom.angular_acceleration * self.dt_star
        dv_eff = dv_nom * self.accel_scale
        dw_eff = dw_nom * self.accel_scale

        # 1) Bayesian delay scoring over d in {0, ..., max_delay}
        for d in range(self.max_delay + 1):
            u_d = self.cmd_hist[-1 - d] if len(self.cmd_hist) > d else np.zeros(2, dtype=float)
            vp = float(np.clip(u_d[0], v0_star[0] - dv_eff, v0_star[0] + dv_eff))
            wp = float(np.clip(self._eff_w_star(u_d), v0_star[1] - dw_eff, v0_star[1] + dw_eff))
            err = ((float(v1_star[0]) - vp) / 0.03) ** 2 + ((float(v1_star[1]) - wp) / 0.05) ** 2
            self.delay_ll[d] = 0.85 * self.delay_ll[d] - 0.5 * err
        self.delay_ll -= float(np.max(self.delay_ll))
        self.delay_hat = int(np.argmax(self.delay_ll))

        # 2) Effective command under estimated delay
        u_eff = self.cmd_hist[-1 - self.delay_hat] if len(self.cmd_hist) > self.delay_hat else np.zeros(2, dtype=float)

        # 2a) Online traction / accel-scale adaptation strictly on rate-limited linear steps
        dv_req = abs(float(u_eff[0] - v0_star[0]))
        dv_act = abs(float(v1_star[0] - v0_star[0]))
        v_clipped = (dv_req >= 0.98 * dv_nom) or (dv_req > 0.45 * dv_nom and dv_act < dv_req - 0.02 * dv_nom)
        if v_clipped and dv_act > 0.15 * dv_nom:
            ratio = float(np.clip(dv_act / max(1e-9, dv_nom), 0.45, 1.0))
            self.accel_scale = 0.40 * self.accel_scale + 0.60 * ratio

        # 2b) Dimensionless textbook RLS for yaw_slip and yaw_bias_star on unsaturated steps
        dw_act = abs(float(v1_star[1] - v0_star[1]))
        vfrac = abs(float(u_eff[0]))
        not_w_sat = (dw_act < 0.92 * dw_nom * self.accel_scale) and (abs(float(v1_star[1])) < 0.96)
        if not_w_sat and vfrac > 0.12 and self.n_updates >= self.delay_hat + 1:
            phi = np.array([-float(u_eff[1]) * vfrac, vfrac], dtype=float)
            y = float(v1_star[1]) - float(u_eff[1])
            R = 0.002
            lam = 0.96
            K = (self._P @ phi) / (lam * R + float(phi @ self._P @ phi))
            theta = np.array([self.yaw_slip, self.yaw_bias_star], dtype=float)
            theta = theta + K * (y - float(phi @ theta))
            self._P = (self._P - np.outer(K, phi @ self._P)) / lam
            self.yaw_slip = float(np.clip(theta[0], -0.05, 0.40))
            self.yaw_bias_star = float(np.clip(theta[1], -0.10, 0.10))

    def adapted_drive(self) -> DimensionlessDrive:
        """Return effective dimensionless drive incorporating traction scale and yaw slip."""
        sc = float(np.clip(self.accel_scale, 0.45, 1.0))
        turn_eff = self.d_nom.turn * (1.0 - max(0.0, self.yaw_slip) * 0.5)
        return DimensionlessDrive(
            turn=turn_eff,
            acceleration=self.d_nom.acceleration * sc,
            braking=self.d_nom.braking * sc,
            angular_acceleration=self.d_nom.angular_acceleration * sc,
            linear_lag=self.d_nom.linear_lag,
            angular_lag=self.d_nom.angular_lag,
        )

    def recommended_clearance_m(self, base_clearance_m: float) -> float:
        """Dimensionless safety buffer inflation while plant mismatch is active."""
        if not self.has_mismatch:
            return float(base_clearance_m)
        extra_L = min(0.056, 0.36 * self.dt_star)
        return float(base_clearance_m) + extra_L * float(self.phys.length)

    def compensate_nav(self, nav, d_model: DimensionlessDrive | None = None):
        """Forward-project ego frame across ``delay_hat`` queued commands."""
        if self.delay_hat <= 0 or not self.cmd_hist:
            return nav
        from .study.actuation import project as _project_delay

        d_use = self.adapted_drive() if d_model is None else d_model
        pend = [
            np.array([float(u[0]), float(np.clip(self._eff_w_star(u), -1.0, 1.0))], dtype=float)
            for u in self.cmd_hist[-self.delay_hat:]
        ]
        return _project_delay(nav, d_use, pend, self.dt_star)

    def invert_command(self, v_des_phys: float, w_des_phys: float) -> np.ndarray:
        """Feedforward inverse compensation for estimated yaw slip and steering bias."""
        if not self.has_mismatch:
            return np.array([float(v_des_phys), float(w_des_phys)], dtype=float)
        v_star = float(v_des_phys) / self.v_max
        w_star = float(w_des_phys) / self.w_max
        vfrac = abs(v_star)
        denom = max(0.55, 1.0 - self.yaw_slip * vfrac)
        w_comp_star = float(np.clip((w_star - self.yaw_bias_star * vfrac) / denom, -1.0, 1.0))
        return np.array([float(v_des_phys), w_comp_star * self.w_max], dtype=float)

