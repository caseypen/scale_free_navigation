"""Dimensionless reward and discount for navigation rollouts."""

from dataclasses import dataclass

import numpy as np


def continuous_discount(beta, dt):
    """Return exp(-beta * dt) for dimensionless time increments."""
    dt = np.asarray(dt, dtype=float)
    if not np.isfinite(beta) or beta <= 0 or not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("Discount rate and time increments must be finite and positive")
    return np.exp(-beta * dt)


@dataclass(frozen=True)
class NavigationReward:
    goal: float = 8.0
    collision: float = 8.0
    progress: float = 1.0
    time: float = 0.06
    proximity: float = 0.5
    command_change: float = 0.01
    proximity_band: float = 0.15

    def evaluate(self, *, dt, progress, clearance, reached, collided, command, previous_command):
        """Equation 6.3 with a hinge penalty on low dimensionless clearance."""
        proximity = max(0.0, self.proximity_band - clearance)
        change = command - previous_command
        return float(
            self.goal * reached - self.collision * collided + self.progress * progress
            - dt * (self.time + self.proximity * proximity)
            - self.command_change * (change @ change)
        )
