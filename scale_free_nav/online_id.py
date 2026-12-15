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
