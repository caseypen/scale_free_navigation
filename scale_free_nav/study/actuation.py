"""Causal compensation for a fixed, unknown integer actuator delay."""

from dataclasses import replace

import numpy as np

from ..online_id import DelayAwareDriveID

EXTRA_METHODS = ("delay_only",)
METHODS = ("stale", "known_delay", "online_delay", "probe_delay", "oracle_delay")


def project(nav, model, pending, dt):
    """Predict the body frame in which a command will first take effect.

    Inputs are the current observed state, a drive estimate, and commands
    previously sent. Moving points are extrapolated at their observed velocity.
    No next sensor frame, future disturbance, or simulator queue is queried.
    """
    if not len(pending):
        return nav
    state = np.r_[0.0, 0.0, 0.0, nav.velocity]
    for cmd in pending:
        state = model.step(state, cmd, dt)
    c, s = np.cos(state[2]), np.sin(state[2])
    R = np.array([[c, -s], [s, c]])
    return replace(
        nav,
        points=(nav.points + len(pending) * dt * nav.obstacle_velocity - state[:2]) @ R,
        obstacle_velocity=nav.obstacle_velocity @ R,
        velocity=state[3:],
        goal=(nav.goal - state[:2]) @ R,
    )


def calibration(bank, plant, delay, dt, noise, seed):
    """Independent 24-hold experiment, starting at rest with a zero queue."""
    rng = np.random.default_rng(seed + 6000000)
    state = np.zeros(5)
    queue = [np.zeros(2) for _ in range(delay)]
    v = state[3:] + rng.normal(0, noise, 2)
    for cmd in (
        (1.0, 0.75),
        (0.2, -0.45),
        (0.8, 0.0),
        (0.0, 0.6),
        (0.65, -0.7),
        (0.42, 0.0),
    ):
        for _ in range(4):
            queue.append(np.array(cmd))
            state = plant.step(state, queue.pop(0), dt)
            new = state[3:] + rng.normal(0, noise, 2)
            bank.update(v, cmd, new, dt)
            v = new
    # The probe was a different trajectory. Retain only posterior beliefs.
    bank.history.clear()


class Compensation:
    def __init__(self, method, nominal):
        if method not in (*METHODS, *EXTRA_METHODS):
            raise ValueError(method)
        self.method = method
        self.nominal = nominal
        self.history = [np.zeros(2), np.zeros(2)]
        self.adaptive = method in ("online_delay", "probe_delay", "delay_only")
        self.bank = DelayAwareDriveID(
            nominal, max_delay=2, obs_sigma_v=0.023, obs_sigma_w=0.026
        )
        self.predictions = []

    def decide(self, nav, dt, *, known_delay=None, known_plant=None):
        if self.adaptive:
            delay = self.bank.delay_steps
            drive = (
                self.nominal
                if self.method == "delay_only"
                else self.bank.selected.estimate_mean()
            )
        elif self.method == "stale":
            delay, drive = 0, self.nominal
        else:
            if known_delay not in (0, 1, 2):
                raise ValueError("Delay reference requires the ground-truth delay")
            delay = known_delay
            drive = known_plant if self.method == "oracle_delay" else self.nominal
            if drive is None:
                raise ValueError("Oracle requires the current plant")
        self.predictions.append(int(delay))
        return drive, project(nav, drive, self.history[2 - delay :], dt)

    def update(self, velocity, command, new_velocity, dt):
        self.history = [self.history[-1], command.copy()]
        if self.adaptive:
            self.bank.update(velocity, command, new_velocity, dt)

    def scores(self, delay):
        d = np.asarray(self.predictions)
        return dict(
            initial_delay=int(d[0]),
            last_delay=int(d[-1]),
            delay_accuracy=float(np.mean(d == delay)),
            correct_at_12=bool(d[11] == delay) if len(d) >= 12 else None,
        )
