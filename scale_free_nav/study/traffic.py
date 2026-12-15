"""Causal cross-traffic interventions for the gate family.

The environment sees complete exogenous schedules. Only a received track packet
and the current drive estimate reach the longitudinal guard. Positions are
normalized by L, and the time unit is L / vmax.
"""

from dataclasses import dataclass
from hashlib import sha256
from math import ceil

import numpy as np

from ..dynamics import _actuator_step
from .risk import guard_action

PROFILES = ("steady", "rush", "pause", "return", "feint")
GUARDS = ("ready", "cv_stop", "tube", "fixed", "tube_x", "tube_const")
HORIZON = 1.25


@dataclass(frozen=True)
class TrackPlan:
    """Signed transverse position and speed at each hold boundary."""

    y: np.ndarray
    v: np.ndarray
    dt: float

    def score(self):
        """Peak normalized CV residual across all origins and offsets up to H."""
        out = 0.0
        for k in range(1, min(len(self.y), ceil(HORIZON / self.dt) + 1)):
            t = k * self.dt
            error = np.abs(self.y[k:] - self.y[:-k] - t * self.v[:-k])
            # Position at k follows k scheduled holds, starting next tick.
            out = max(out, float(np.max(error) / (0.5 * t * (t + self.dt))))
        return out


def trajectory(y, velocity, dt, steps, profile, rng):
    if profile not in PROFILES or y * velocity >= 0.0 or dt <= 0.0:
        raise ValueError("Expected a moving transverse disc approaching the lane")
    sign = np.sign(velocity)
    y0 = -abs(y)
    v0 = abs(velocity)
    t0 = -y0 / v0
    accel = rng.uniform(0.9, 2.1)
    trigger = rng.uniform(0.22, 0.44)
    dwell = rng.uniform(0.95, 1.95)
    ratio = rng.uniform(1.45, 2.05)
    reversal = rng.uniform(0.33, 0.86)
    pos, vel = [y0], [v0]
    for k in range(steps):
        z = pos[-1]
        v = vel[-1]
        t = k * dt
        target = v0
        if profile == "rush" and t >= t0 * trigger:
            target = min(2.15, v0 * ratio)
        elif profile == "pause" and t < t0 + dwell:
            # Stop near the centre line, then continue.
            target = min(v0, np.sqrt(2 * accel * max(0.0, -z - v * dt / 2)))
        elif profile == "return" and t >= t0 + reversal:
            target = -v0
        elif profile == "feint" and t >= t0 * trigger:
            target = -v0
        # Slow down before the far boundary. When retreating, allow the disc
        # to stop at its original location if it began close to a boundary.
        edge = 3.30 if target > 0 else min(-3.30, y0)
        remaining = max(0.0, np.sign(target) * (edge - z) - abs(v) * dt * 0.5)
        goal = np.sign(target) * min(abs(target), np.sqrt(2 * accel * remaining))
        new_v = v + np.clip(goal - v, -accel * dt, accel * dt)
        if (target > 0 and z >= edge) or (target < 0 and z <= edge):
            new_v = 0.0
        vel.append(float(new_v))
        pos.append(z + dt * new_v)
    return TrackPlan(sign * np.array(pos), sign * np.array(vel), dt)


class Traffic:
    """Prepare a reproducible schedule independent of all ego decisions."""

    def __init__(self, inner, profile, seed):
        phys = inner.drive.parameters
        self.plans = []
        self.commands = []
        rng = np.random.default_rng(seed + 29_000_000)
        center = 2.5 / 0.60
        digest = sha256()
        self.initial = []
        for obstacle in inner.simulator.obstacle_list:
            if obstacle.static:
                self.commands.append(None)
                continue
            if (
                obstacle.kinematics != "omni"
                or abs(obstacle.velocity_xy[0, 0]) > 1.0e-8
            ):
                raise ValueError("Traffic requires vertical omni motions")
            y = obstacle.state[1, 0] / phys.length - center
            v = obstacle.velocity_xy[1, 0] / phys.v_max
            plan = trajectory(y, v, inner.dt, inner.max_steps, profile, rng)
            self.plans.append(plan)
            self.initial.append((float(y), float(v)))
            digest.update(np.asarray(plan.v, dtype="<f8").tobytes())
            obstacle.vel_max[1, 0] = 2.2 * phys.v_max
            obstacle.vel_min[1, 0] = -2.2 * phys.v_max
            self.commands.append(phys.v_max * plan.v[1:])
        self.digest = digest.hexdigest()
        self.score = max((plan.score() for plan in self.plans), default=0.0)

    def __call__(self, k):
        return [None if v is None else np.array([[0.0], [v[k]]]) for v in self.commands]

    def verify(self, inner):
        """Check that IR-SIM actually applied the prescribed motion, post-step only."""
        movers = (b for b in inner.simulator.obstacle_list if not b.static)
        for plan, b in zip(self.plans, movers, strict=True):
            y = b.state[1, 0] / inner.drive.parameters.length - 2.5 / 0.60
            if abs(plan.y[inner._steps] - y) > 1.0e-6:
                raise RuntimeError("Simulator did not follow the exogenous trajectory")


def split_quantile(scores, level=0.9):
    """Upper order statistic of calibration scores, without interpolation."""
    values = np.sort(np.asarray(scores, float))
    k = ceil((len(values) + 1) * level)
    if not 0 < level < 1 or k > len(values) or not np.isfinite(values).all():
        raise ValueError("Insufficient valid calibration scores")
    return float(values[k - 1])


def brake_displacements(v, commands, times, dt, model):
    """Straight-line travel if one hold of u is followed by a zero command."""
    args = (model.linear_lag, model.acceleration, model.braking)
    after, first = _actuator_step(v, commands[:, None], *args, np.minimum(dt, times))
    _, second = _actuator_step(after, 0.0, *args, np.maximum(0.0, times - dt))
    return first + second


def stop_cap(
    nav, tracks, model, aspect, dt, age, q, *, fixed=False, longitudinal="none"
):
    """Check first-hold speed choices against possible lateral occupation times.

    Lateral prediction errors expand with horizon and packet age. Longitudinal
    motion of the crossing agent is projected at constant speed. This local,
    straight-corridor test does not protect a turning robot in arbitrary scenes.
    """
    if not len(tracks):
        return 1.0
    x, y, vx, vy, r = tracks.T
    ahead = (x > 0.45) & (x < 4.5)
    if not ahead.any():
        return 1.0
    t = np.arange(1, 17) * HORIZON / 16
    horizon = t + age
    radius = 0.5 * q * horizon * (horizon + dt)
    lateral = np.abs(y[:, None] + vy[:, None] * t)
    # Clip extrapolations beyond the calibrated horizon. Prolonged loss is
    # handled by the startup/packet-availability rule, not this cap.
    spread = np.minimum(radius, 1.95)
    if fixed:
        # Same mean added width over the 16 look-ahead times, same packet.
        # This tests *when* extra clearance is needed, holding its mean fixed.
        spread = np.full_like(spread, spread.mean())
    occupied = (lateral <= aspect * 0.5 + 0.08 + r[:, None] + spread) & ahead[:, None]
    if not np.any(occupied):
        return 1.0
    available = x[:, None] + vx[:, None] * t - r[:, None] - 0.5 - 0.085
    # A track extrapolated first to now, then to time t inherits uncertainty
    # over *both* intervals. Isotropic independent packet errors are assumed.
    # Two standard deviations are a design margin, not a joint risk bound.
    if longitudinal == "tube_x":
        available -= 2.0 * np.hypot(0.02, 0.05 * horizon)
    elif longitudinal == "tube_const":
        available -= 0.16
    elif longitudinal != "none":
        raise ValueError(longitudinal)
    bound = np.min(np.where(occupied, available, np.inf), axis=0)
    options = np.linspace(0.0, 1.0, 21)
    travel = brake_displacements(max(0.0, nav.velocity[0]), options, t, dt, model)
    feasible = np.all(travel <= bound, axis=1)
    return float(np.max(options[feasible], initial=0.0))


def traffic_guard(kind, action, nav, model, aspect, dt, min_v, sensor, q):
    """The guard has no access to the profile, script, actor IDs or future."""
    if sensor.received is None:
        # No valid packet yet is different from a valid, empty track list.
        if action[0] <= 0.0:
            return action, False
        return np.array([0.0, action[1]]), True
    base, intervened = guard_action("yield", action, nav, model, aspect, dt, min_v)
    if kind == "ready" or nav.goal[0] <= 0.0 or abs(nav.goal[1]) > 0.65 * nav.goal[0]:
        return base, intervened
    cap = stop_cap(
        nav,
        sensor.received,
        model,
        aspect,
        dt,
        dt * sensor.packet_ticks,
        q if kind != "cv_stop" else 0.0,
        fixed=kind == "fixed",
        longitudinal=kind if kind in ("tube_x", "tube_const") else "none",
    )
    if base[0] <= cap:
        return base, intervened
    return np.array([cap, base[1]]), True
