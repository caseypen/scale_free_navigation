"""Audit continuous interpolations *after* a discrete IR-SIM episode.

Within one hold we use the exact same step(initial, applied, elapsed)
interpolant that generated the endpoint. Moving polygon vertices translate at
constant velocity within that hold. This is a retrospective geometric audit,
not a sensor input, and the bounds apply only to that specified interpolant.
"""

import numpy as np
import shapely


def speed_bound(model, dt, radius, obstacle_speed):
    """Lipschitz bound for distance along the Simpson interpolation.

    Let f(s)=v(s)(cos(theta(s)),sin(theta(s))). Then ||f||<=1,
    ||f'||<=max(acceleration,braking)+turn. Differentiating
    t*(f(0)+4f(t/2)+f(t))/6 bounds centre speed by 1+t*||f'||/2.
    Rotating a point on the body adds at most radius*turn. Distance between
    compact sets is Lipschitz in their Hausdorff displacements.
    """
    a = max(model.acceleration, model.braking)
    return 1 + 0.5 * dt * (a + model.turn) + radius * model.turn + obstacle_speed


def minimum_distance(endpoint, variation, evaluate, subdivisions, tolerance=1e-4):
    """Bracket the smallest nonnegative distance using adaptive bisection.

    'variation' is a bound per entire hold. 'evaluate(i,f)' takes vectors of
    hold indices and fractional times. Evaluate no points for already-resolved
    intervals. An inconclusive interval is never counted as a safe pass.
    """
    endpoint = np.asarray(endpoint, float)
    n = len(endpoint) - 1
    v = np.broadcast_to(np.asarray(variation, float), (n,))
    if (
        n < 1
        or not np.isfinite(endpoint).all()
        or np.any(endpoint < 0)
        or not np.all(np.isfinite(v) & (v >= 0))
    ):
        raise ValueError("Expected finite nonnegative distances and variation")
    if subdivisions < 1 or subdivisions & (subdivisions - 1):
        raise ValueError("Expected a positive power of two")
    i = np.arange(n)
    left, right = endpoint[:-1], endpoint[1:]
    t = np.zeros(n)
    levels = 1
    hi = float(endpoint.min())
    lo = hi
    evaluations = 0
    while i.size:
        # Nearest endpoint lies at most half an interval away.
        change = v[i] / levels
        if np.any(np.abs(right - left) > change + 1e-7):
            raise ValueError("Inconsistent endpoints or violated speed bound")
        lower = np.maximum(0, np.minimum(left, right) - 0.5 * change - 1e-8)
        if levels == subdivisions or hi == 0.0:
            lo = min(lo, float(lower.min()))
            break
        need = (
            (lower < hi - tolerance)
            | ((lower < 0.025) & (hi >= 0.025))
            | ((lower == 0) & (hi > 0))
        )
        if not np.all(need):
            lo = min(lo, float(lower[~need].min()))
        if not np.any(need):
            break
        i, left, right, t = (x[need] for x in (i, left, right, t))
        mid_time = t + 0.5 / levels
        mid = np.asarray(evaluate(i, mid_time))
        if mid.shape != i.shape or not np.all(np.isfinite(mid) & (mid >= 0)):
            raise ValueError("Invalid interpolated distances")
        evaluations += len(mid)
        hi = min(hi, float(mid.min()))
        left, right = np.r_[left, mid], np.r_[mid, right]
        t = np.r_[t, mid_time]
        i = np.r_[i, i]
        levels *= 2
    return min(lo, hi), hi, evaluations


def _state(inner):
    return np.r_[
        inner.robot.state.ravel()[:3] / inner.drive.pose_units, inner.drive.velocity
    ]


def _transform(vertices, poses):
    a = poses[:, 2:3]
    c, s = np.cos(a), np.sin(a)
    x, y = vertices.T
    return np.stack((c * x - s * y, s * x + c * y), axis=-1) + poses[:, None, :2]


class SweepLog:
    """A recorder for fixed drives and translating moving obstacles only."""

    def __init__(self, inner, subdivisions):
        if inner.command_delay_steps:
            raise ValueError("Supply applied commands explicitly for delayed actuation")
        self.subdivisions = subdivisions
        self.dt = inner.dt
        self.model = inner.drive.model
        self.length = inner.drive.parameters.length
        self.vertices = inner.footprint._start.copy()
        if inner.footprint.axis_aligned_box is None or self.vertices.shape != (4, 2):
            raise ValueError("Sweep audit requires rectangular robot")
        self.radius = inner.footprint.circumradius
        self.states = [_state(inner)]
        self.commands = []
        self.static = shapely.union_all(
            [b.geometry for b in inner.simulator.obstacle_list if b.static]
        )
        self.movers = [b for b in inner.simulator.obstacle_list if not b.static]
        self.moving = [b.geometry for b in self.movers]
        self.coords = [shapely.get_coordinates(g) / self.length for g in self.moving]
        self.shifts = [np.zeros((len(self.movers), 2))]
        self.geom_error = 0.0

    def record(self, inner):
        if inner.drive.model != self.model:
            raise ValueError("Variable actuators require a per-hold model")
        self.states.append(_state(inner))
        self.commands.append(inner.previous.copy())
        translations = []
        for b, orig in zip(self.movers, self.coords, strict=True):
            offsets = shapely.get_coordinates(b.geometry) / self.length - orig
            self.geom_error = max(
                self.geom_error, float(np.abs(offsets - offsets[:1]).max())
            )
            translations.append(offsets[0])
        self.shifts.append(np.asarray(translations).reshape(-1, 2))

    def finish(self, step_min):
        if self.geom_error > 1e-8:
            raise ValueError("A moving obstacle changed orientation/shape")
        states, commands, shifts = map(
            np.asarray, (self.states, self.commands, self.shifts)
        )
        if not np.all(np.abs(states[:, 3:]) <= 1 + 1e-8):
            raise ValueError("Velocity outside normalized bounds")
        final = self.model.step(states[:-1], commands, self.dt)
        error = final - states[1:]
        error[:, 2] = (error[:, 2] + np.pi) % (2 * np.pi) - np.pi
        replay = float(np.max(np.abs(error)))
        if replay > 1e-8:
            raise ValueError(f"Step reconstruction error: {replay}")

        def distances(poses, offsets):
            corners = _transform(self.vertices, poses)
            result = np.full(len(corners), np.inf)
            if not self.static.is_empty:
                result = shapely.distance(
                    shapely.polygons(corners * self.length), self.static
                )
            for j, geometry in enumerate(self.moving):
                # Translate the query, leaving the obstacle at its initial pose.
                queries = shapely.polygons(
                    (corners - offsets[:, j, None, :]) * self.length
                )
                result = np.minimum(result, shapely.distance(queries, geometry))
            return result / self.length

        endpoint = distances(states, shifts)
        if abs(float(endpoint[1:].min()) - step_min) > 1e-7:
            raise ValueError("Geometry differs from simulator endpoint scoring")
        delta = np.diff(shifts, axis=0)
        obs_speed = (
            np.max(np.linalg.norm(delta, axis=-1), axis=1, initial=0.0) / self.dt
        )
        bound = speed_bound(self.model, self.dt, self.radius, obs_speed)

        def evaluate(i, f):
            poses = self.model.step(states[i], commands[i], f * self.dt)
            return distances(poses, shifts[i] + f[:, None, None] * delta[i])

        lo, hi, count = minimum_distance(
            endpoint, bound * self.dt, evaluate, self.subdivisions
        )
        return dict(
            swept_lo_L=lo,
            swept_hi_L=hi,
            sweep_samples=count,
            gap_initial_L=float(endpoint[0]),
            sweep_pose_error=replay,
            sweep_shape_error=self.geom_error,
        )
