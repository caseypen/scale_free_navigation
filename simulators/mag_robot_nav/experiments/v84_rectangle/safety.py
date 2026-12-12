"""V8.4 finite-direction filter for the deterministic rectangle experiment.

All lengths are metres. This is a new port of V8_4.md, not the unavailable
NavRL shield. Each obstacle is a covering disk; static segment cells use a
midpoint with radius half their length. The implementation keeps OR within a
pair and AND across pairs, including the nearest-projection direction.

The existing simulator has a deterministic one-step actuator map. Its resulting
velocities are constant in a virtual unicycle interval. Rows are transformed
back to target-command coordinates. Euler translation differs from that arc by
at most V*Omega*dt**2/2; adding this to required clearance covers the simulator's
linear-position / linear-yaw interpolation as well. These assumptions are
checked by the experimental environment; this is not a hardware certificate.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Certificate:
    rows: np.ndarray          # (points, directions, 2), target command axes
    bounds: np.ndarray        # (points, directions), metres / second
    valid: np.ndarray         # initially separated directions
    beta: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scales: np.ndarray
    numerical_margin: float
    integration_padding: float

    def margins(self, command):
        return self.bounds - np.einsum("nji,i->nj", self.rows, command)

    def best_margins(self, command):
        return np.max(np.where(self.valid, self.margins(command), -np.inf), axis=1)

    def accepts(self, command):
        command = np.asarray(command, dtype=float)
        return bool(np.isfinite(command).all()
                    and np.all(command >= self.lower)
                    and np.all(command <= self.upper)
                    and np.all(self.best_margins(command) >= self.numerical_margin))


@dataclass
class FilterResult:
    command: np.ndarray
    certified: bool
    status: str
    correction: float
    minimum_margin: float


def build_certificate(points, radii, half_extents, current_velocity, dt,
                      lower, upper, *, clearance=0.0002, direction_count=16,
                      numerical_margin=1e-10):
    """Build Eqs. (31), (33), (48) for static covering disks.

    The target-to-held-velocity map is q=(1-dt)*q_current+dt*u. The caller
    verifies that the original acceleration/speed clamps do not alter it.
    Nearest direction is column zero. Bounds are fixed over the complete box.
    """
    points = np.asarray(points, dtype=float)
    radii = np.asarray(radii, dtype=float)
    half = np.asarray(half_extents, dtype=float)
    current = np.asarray(current_velocity, dtype=float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (points.ndim != 2 or points.shape[1:] != (2,)
            or radii.shape != (len(points),) or half.shape != (2,)
            or current.shape != (2,) or lower.shape != (2,) or upper.shape != (2,)):
        raise ValueError("Invalid rectangle certificate shapes")
    if (not all(np.isfinite(x).all() for x in (points, radii, half, current, lower, upper))
            or np.any(radii < 0) or np.any(half <= 0) or np.any(lower >= upper)
            or not 0 < dt <= 1 or not np.isfinite(clearance) or clearance <= 0
            or not np.isfinite(numerical_margin) or numerical_margin <= 0
            or isinstance(direction_count, bool) or not isinstance(direction_count, int)
            or direction_count < 4):
        raise ValueError("Invalid certificate geometry, bounds or parameters")
    offset = (1.0 - dt) * current
    qlo, qhi = offset + dt * lower, offset + dt * upper
    speed = max(abs(qlo[0]), abs(qhi[0]))
    yaw_rate = max(abs(qlo[1]), abs(qhi[1]))
    padding = 0.5 * speed * yaw_rate * dt ** 2
    required = radii + clearance + padding

    projection = np.clip(points, -half, half)
    error = points - projection
    distance = np.linalg.norm(error, axis=1)
    nearest = np.divide(error, distance[:, None], out=np.zeros_like(error),
                        where=distance[:, None] > 0)
    angles = np.arange(direction_count) * (2 * np.pi / direction_count)
    fixed = np.column_stack((np.cos(angles), np.sin(angles)))
    normals = np.concatenate((nearest[:, None, :],
                              np.broadcast_to(fixed, (len(points), direction_count, 2))), axis=1)
    support = np.sum(np.abs(normals) * half, axis=-1)
    beta = np.einsum("nji,ni->nj", normals, points) - support - required[:, None]
    valid = (beta >= 0) & (np.linalg.norm(normals, axis=-1) > 0.5)
    jz = np.column_stack((-points[:, 1], points[:, 0]))
    effective_rows = np.stack((normals[..., 0],
                               np.einsum("nji,ni->nj", normals, jz)), axis=-1)
    radius_bound = np.linalg.norm(points, axis=1) + speed * dt
    remainder = yaw_rate * speed + yaw_rate ** 2 * radius_bound
    bounds = (beta / dt - 0.5 * remainder[:, None] * dt
              - np.einsum("nji,i->nj", effective_rows, offset))
    rows = dt * effective_rows
    scales = np.maximum(np.abs(lower), np.abs(upper))
    return Certificate(rows, bounds, valid, beta, lower, upper, scales,
                       numerical_margin, padding)


def project_polytope(nominal, rows, bounds, lower, upper):
    """Exact convex-branch projection in scaled 2D coordinates (up to roundoff).

    Clip a box by all mandatory rows, then project onto its edges. Independent
    one-row corrections would not solve this common-command problem.
    """
    polygon = np.array([[lower[0], lower[1]], [upper[0], lower[1]],
                        [upper[0], upper[1]], [lower[0], upper[1]]], dtype=float)
    # Remove rows that are already satisfied throughout the command box.
    extreme = np.sum(np.where(rows >= 0, rows * upper, rows * lower), axis=1)
    for row, bound in zip(rows[extreme > bounds], bounds[extreme > bounds]):
        residual = polygon @ row - bound
        if np.all(residual <= 0):
            continue
        if np.all(residual > 0):
            return None
        clipped = []
        for index in range(len(polygon)):
            a, b = polygon[index - 1], polygon[index]
            ra, rb = residual[index - 1], residual[index]
            if (ra <= 0) != (rb <= 0):
                clipped.append(a + (ra / (ra - rb)) * (b - a))
            if rb <= 0:
                clipped.append(b)
        polygon = np.asarray(clipped)
        if len(polygon) == 0:
            return None
    if (np.all(nominal >= lower) and np.all(nominal <= upper)
            and np.all(rows @ nominal <= bounds)):
        return nominal.copy()
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edges = ends - starts
    lengths = np.sum(edges ** 2, axis=1)
    t = np.divide(np.sum((nominal - starts) * edges, axis=1), lengths,
                  out=np.zeros_like(lengths), where=lengths > 0)
    candidates = starts + np.clip(t, 0, 1)[:, None] * edges
    return candidates[np.argmin(np.sum((candidates - nominal) ** 2, axis=1))]


def filter_command(certificate, nominal):
    """Nominal test + nearest / nominal-aware / brake-aware branch search.

    This bounded search is sound after verification, not complete. Failure
    returns an explicitly UNCERTIFIED braking command, never a safety claim.
    """
    c = certificate
    nominal = np.asarray(nominal, dtype=float)
    if nominal.shape != (2,) or not np.isfinite(nominal).all():
        raise ValueError("Nominal command must be a finite (2,) vector")
    def result(command, certified, status):
        best = c.best_margins(command)
        return FilterResult(command, certified, status,
                            float(np.linalg.norm((command - nominal) / c.scales)),
                            float(np.min(best)) if len(best) else float("inf"))
    if c.accepts(nominal):
        return result(nominal.copy(), True, "nominal")
    brake = np.clip(np.zeros(2), c.lower, c.upper)
    if np.any(~c.valid.any(axis=1)):
        return result(brake, False, "no_initial_direction")
    if len(c.rows) == 0:
        return result(np.clip(nominal, c.lower, c.upper), True, "projected")
    assignments = [np.zeros(len(c.rows), dtype=int)]
    for reference in (nominal, brake):
        assignments.append(np.argmax(np.where(c.valid, c.margins(reference), -np.inf), axis=1))
    solutions = []
    if c.accepts(brake):
        solutions.append(brake)
    indices = np.arange(len(c.rows))
    for assignment in assignments:
        if not c.valid[indices, assignment].all():
            continue
        rows = c.rows[indices, assignment] * c.scales
        # Extra numerical reserve makes subsequent full-set verification strict.
        bounds = c.bounds[indices, assignment] - 2 * c.numerical_margin
        scaled = project_polytope(nominal / c.scales, rows, bounds,
                                  c.lower / c.scales, c.upper / c.scales)
        if scaled is not None:
            command = np.clip(scaled * c.scales, c.lower, c.upper)
            if c.accepts(command):
                solutions.append(command)
    if not solutions:
        return result(brake, False, "search_failed")
    command = min(solutions, key=lambda u: np.sum(((u - nominal) / c.scales) ** 2))
    return result(command, True, "projected")
