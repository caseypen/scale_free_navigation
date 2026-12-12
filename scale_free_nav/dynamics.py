"""Normalized differential-drive dynamics with clipped first-order response."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriveParameters:
    """Physical scales and actuator limits, in meters, seconds, and radians."""

    length: float
    v_max: float
    omega_max: float
    acceleration: float
    braking: float
    angular_acceleration: float
    linear_lag: float
    angular_lag: float

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError("Drive parameters must be finite and positive")

    @property
    def time_scale(self):
        return self.length / self.v_max

    def normalize_state(self, state):
        """Scale [x, y, yaw, v, omega], leaving yaw in radians."""
        return np.asarray(state, dtype=float) / [
            self.length, self.length, 1, self.v_max, self.omega_max
        ]

    def dimensionless(self):
        time = self.time_scale
        return DimensionlessDrive(
            turn=self.omega_max * time,
            acceleration=self.acceleration * time / self.v_max,
            braking=self.braking * time / self.v_max,
            angular_acceleration=self.angular_acceleration * time / self.omega_max,
            linear_lag=self.linear_lag / time,
            angular_lag=self.angular_lag / time,
        )


@dataclass(frozen=True)
class DimensionlessDrive:
    """Six dynamic Pi groups. Scale the footprint vertices separately by length."""

    turn: float
    acceleration: float
    braking: float
    angular_acceleration: float
    linear_lag: float
    angular_lag: float

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError("Dimensionless drive groups must be finite and positive")

    def step(self, state, command, dt):
        """Advance [..., 5] states with broadcastable commands and time steps.

        Commands use the normalized box. The caller can mask wheel-coupled
        commands, but the independent actuator model does not enforce a
        wheel-speed bound on the transient state.
        """
        state, command, dt = _step_inputs(state, command, dt)
        velocity = state[..., 3:]
        lag = np.array([self.linear_lag, self.angular_lag])
        upper = np.array([self.acceleration, self.angular_acceleration])
        lower = np.array([self.braking, self.angular_acceleration])
        half_dt = dt[..., None] / 2
        mid_velocity, first_integral = _actuator_step(
            velocity, command, lag, upper, lower, half_dt
        )
        end_velocity, second_integral = _actuator_step(
            mid_velocity, command, lag, upper, lower, half_dt
        )

        mid_yaw = state[..., 2] + self.turn * first_integral[..., 1]
        end_yaw = mid_yaw + self.turn * second_integral[..., 1]
        # Simpson quadrature for translation, with exact actuator states and yaw.
        v0, v1, v2 = velocity[..., 0], 4 * mid_velocity[..., 0], end_velocity[..., 0]
        yaw = state[..., 2]
        dx = (dt / 6) * (v0 * np.cos(yaw) + v1 * np.cos(mid_yaw) + v2 * np.cos(end_yaw))
        dy = (dt / 6) * (v0 * np.sin(yaw) + v1 * np.sin(mid_yaw) + v2 * np.sin(end_yaw))
        return np.stack(
            [state[..., 0] + dx, state[..., 1] + dy, end_yaw,
             end_velocity[..., 0], end_velocity[..., 1]],
            axis=-1,
        )

    def sample_held_command(self, state, command, duration, steps):
        """Sample [steps + 1, ..., 5] states with a constant command per trajectory."""
        state, command, duration = _step_inputs(state, command, duration)
        if steps < 1:
            raise ValueError("Expected at least one integration step")
        batch = np.broadcast_shapes(state.shape[:-1], command.shape[:-1], duration.shape)
        phase_fraction = np.linspace(0, 1, 2 * steps + 1).reshape((-1,) + (1,) * len(batch))
        time = phase_fraction * np.broadcast_to(duration, batch)
        lag = np.array([self.linear_lag, self.angular_lag])
        upper = np.array([self.acceleration, self.angular_acceleration])
        lower = np.array([self.braking, self.angular_acceleration])
        velocity, integral = _actuator_step(state[..., 3:], command, lag, upper, lower, time[..., None])
        yaw = state[..., 2] + self.turn * integral[..., 1]
        direction = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
        motion = velocity[..., :1] * direction
        displacement = (duration[..., None] / (6 * steps)) * (
            motion[:-1:2] + 4 * motion[1::2] + motion[2::2]
        )
        start = np.broadcast_to(state[..., :2], batch + (2,))
        xy = np.concatenate((start[None], start + np.cumsum(displacement, axis=0)))
        return np.concatenate((xy, yaw[::2, ..., None], velocity[::2]), axis=-1)

    def stop_time(self, velocity, tolerance):
        """Time under zero command for both normalized speeds to reach tolerance."""
        if not np.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("Stop tolerance must be between zero and one")
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape[-1:] != (2,) or not np.all(np.isfinite(velocity)):
            raise ValueError("Expected finite [v, omega] velocities")
        linear_rate = np.where(velocity[..., 0] >= 0, self.braking, self.acceleration)
        rate = np.stack([linear_rate, np.full_like(linear_rate, self.angular_acceleration)], axis=-1)
        lag = np.array([self.linear_lag, self.angular_lag])
        transition = rate * lag
        speed = np.abs(velocity)
        ramp = np.maximum(speed - np.maximum(transition, tolerance), 0) / rate
        tail = lag * np.log(np.maximum(np.minimum(speed, transition), tolerance) / tolerance)
        return np.max(ramp + tail, axis=-1)


def _step_inputs(state, command, dt):
    state = np.asarray(state, dtype=float)
    command = np.asarray(command, dtype=float)
    dt = np.asarray(dt, dtype=float)
    if state.shape[-1:] != (5,) or command.shape[-1:] != (2,):
        raise ValueError("Expected five state coordinates and two command coordinates")
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError("The dimensionless time step must be finite and nonnegative")
    if not np.all(np.isfinite(state)) or not np.all(np.abs(command) <= 1):
        raise ValueError("Expected finite states and commands within the unit box")
    return state, command, dt


def _actuator_step(initial, target, lag, upper, lower, duration):
    """Integrate a saturated linear ramp followed by exponential relaxation."""
    error = target - initial
    rate = np.where(error >= 0, upper, -lower)
    ramp_time = np.clip(error / rate - lag, 0, duration)
    after_ramp = initial + rate * ramp_time
    tail_time = duration - ramp_time
    fraction = -np.expm1(-tail_time / lag)
    final = after_ramp + (target - after_ramp) * fraction
    integral = (
        (initial + after_ramp) * ramp_time / 2
        + target * tail_time
        + (after_ramp - target) * lag * fraction
    )
    return final, integral
