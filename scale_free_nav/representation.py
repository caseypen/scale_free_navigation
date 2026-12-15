"""V1 point features and V2 control-space viability diagnostics."""

from dataclasses import dataclass, replace

import numpy as np

BACKUP_MODELS = ("full", "static", "kinematic_circle", "kinematic_polygon")

from . import native
from .dynamics import DimensionlessDrive, DriveParameters
from .geometry import PolygonFootprint


FIELD_CHANNELS = ("reachability", "instantaneous CBF", "backup clearance", "goal progress")
FAR_POLAR_CHANNELS = ("far_proximity", "near_proximity", "closing_speed", "tangential_speed")
POINT_FEATURES = (
    "clearance", "braking_margin", "clearance_rate", "control_authority",
    "linear_sensitivity", "angular_sensitivity", "normal_x", "normal_y", "has_authority",
)


@dataclass(frozen=True)
class Observation:
    """Dimensionless inputs in the robot frame fixed at the observation time.

    Obstacle velocities are world velocities expressed along the initial body
    axes. Safety clearance can be a scalar or one value per point.
    """

    points: np.ndarray
    velocity: np.ndarray
    goal: np.ndarray
    obstacle_velocity: np.ndarray | None = None
    safety_clearance: float | np.ndarray = 0.0
    obstacle_accel: np.ndarray | None = None
    obstacle_tube: np.ndarray | None = None

    @classmethod
    def from_physical(
        cls, drive: DriveParameters, points, velocity, goal, *,
        obstacle_velocity=None, safety_clearance=0.0,
        obstacle_accel=None, obstacle_tube=None,
    ):
        """Normalize physical observations already expressed in initial body axes."""
        accel_scale = drive.v_max / drive.time_scale  # v_max^2 / L
        return cls(
            points=np.asarray(points, dtype=float) / drive.length,
            velocity=np.asarray(velocity, dtype=float) / [drive.v_max, drive.omega_max],
            goal=np.asarray(goal, dtype=float) / drive.length,
            obstacle_velocity=(
                None if obstacle_velocity is None
                else np.asarray(obstacle_velocity, dtype=float) / drive.v_max
            ),
            safety_clearance=np.asarray(safety_clearance, dtype=float) / drive.length,
            obstacle_accel=(
                None if obstacle_accel is None
                else np.asarray(obstacle_accel, dtype=float) / accel_scale
            ),
            obstacle_tube=(
                None if obstacle_tube is None
                else np.asarray(obstacle_tube, dtype=float) / drive.length
            ),
        )

    def __post_init__(self):
        points = np.asarray(self.points, dtype=float)
        velocity = np.asarray(self.velocity, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        obstacle_velocity = (
            np.zeros_like(points) if self.obstacle_velocity is None
            else np.asarray(self.obstacle_velocity, dtype=float)
        )
        if (
            points.ndim != 2 or points.shape[1] != 2 or obstacle_velocity.shape != points.shape
            or velocity.shape != (2,) or goal.shape != (2,)
        ):
            raise ValueError("Expected obstacle arrays [N, 2] and velocity and goal vectors [2]")
        clearance = np.asarray(self.safety_clearance, dtype=float)
        if (
            clearance.shape not in ((), (len(points),))
            or not np.all(np.isfinite(clearance) & (clearance >= 0))
        ):
            raise ValueError("Expected finite nonnegative clearance, scalar or shape [N]")
        for name, value in (
            ("points", points), ("velocity", velocity), ("goal", goal),
            ("obstacle_velocity", obstacle_velocity), ("safety_clearance", clearance),
        ):
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        for opt_name in ("obstacle_accel", "obstacle_tube"):
            raw_opt = getattr(self, opt_name)
            if raw_opt is not None:
                arr_opt = np.asarray(raw_opt, dtype=float)
                if arr_opt.shape != (len(points),) or not np.all(np.isfinite(arr_opt) & (arr_opt >= 0)):
                    raise ValueError(f"{opt_name} must be finite nonnegative shape [N]")
                object.__setattr__(self, opt_name, arr_opt)
        if np.any(np.abs(velocity) > 1):
            raise ValueError("Current normalized velocity must be within the unit box")


@dataclass(frozen=True)
class FieldResult:
    channels: np.ndarray
    commands: np.ndarray
    feasible: np.ndarray
    cbf_margin: np.ndarray
    backup_clearance: np.ndarray


def _point_terms(drive, footprint, observation):
    geometry = footprint.query(observation.points)
    nx, ny = np.moveaxis(geometry.normals, -1, 0)
    rx, ry = np.moveaxis(geometry.closest_points, -1, 0)
    sensitivity = np.stack((-nx, drive.turn * (nx * ry - ny * rx)), axis=-1)
    obstacle_rate = np.einsum("nej,nj->ne", geometry.normals, observation.obstacle_velocity)
    clearance = geometry.signed_distance - observation.safety_clearance
    return geometry, clearance, sensitivity, obstacle_rate


def point_features(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    *,
    wheel_coupled: bool = False,
) -> np.ndarray:
    """Return the nine V1-Fixed features per point in POINT_FEATURES order.

    The braking margin is the local surrogate in Eq. 4.4. At an exact tie,
    V1 uses the first nearest edge to keep one feature row per point.
    """
    geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
    point = np.arange(len(clearance))
    edge = np.argmax(geometry.active, axis=1)
    normal = geometry.normals[point, edge]
    sensitivity = sensitivity[point, edge]
    rate = sensitivity @ observation.velocity + obstacle_rate[point, edge]

    magnitude = np.abs(sensitivity)
    total = np.sum(magnitude, axis=-1)
    authority = np.max(magnitude, axis=-1) if wheel_coupled else total
    eps = 1e-8
    approach = np.maximum(-rate, 0)
    deceleration = magnitude @ [drive.braking, drive.angular_acceleration]
    lag = (magnitude @ [drive.linear_lag, drive.angular_lag]) / (total + eps)
    braking_margin = clearance - approach * lag - approach**2 / (2 * deceleration + eps)
    direction = sensitivity / (authority[:, None] + eps)
    return np.column_stack(
        (clearance, braking_margin, rate, authority, direction, normal, authority > eps)
    )


def point_features_orig(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    dt: float,
    *,
    wheel_coupled: bool = False,
) -> np.ndarray:
    """Original unfixed V1 point features: unsigned sensitivity and dt-scaled margin."""
    geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
    point = np.arange(len(clearance))
    edge = np.argmax(geometry.active, axis=1)
    normal = geometry.normals[point, edge]
    sensitivity = sensitivity[point, edge]
    rate = sensitivity @ observation.velocity + obstacle_rate[point, edge]

    magnitude = np.abs(sensitivity)
    total = np.sum(magnitude, axis=-1)
    authority = np.max(magnitude, axis=-1) if wheel_coupled else total
    eps = 1e-8
    approach = np.maximum(-rate, 0)
    # Original unfixed formulation: dt-normalized step margin and unsigned direction.
    dt_margin = clearance - approach * dt
    unsigned_direction = magnitude / (authority[:, None] + eps)
    return np.column_stack(
        (clearance, dt_margin, rate * dt, authority * dt, unsigned_direction, normal, authority > eps)
    )


def viability_field(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    *,
    grid_size: int = 11,
    wheel_coupled: bool = False,
    horizon: float = 0.8,
    steps_per_phase: int = 4,
    stop_tolerance: float = 0.01,
    cbf_rate: float = 1.0,
    reachability_decay: float = 1.0,
    clearance_scale: float = 0.15,
    backup_observation: Observation | None = None,
    backup_model: str = "full",
    terminal_hold: float = 0.0,
    min_linear_command: float = -1.0,
) -> FieldResult:
    """Evaluate four channels on an [v, omega] grid.

    The CBF channel evaluates hypothetical velocities. The backup channel
    evaluates sampled actuator motion with a zero command after the intent
    horizon. It is a finite-horizon diagnostic under constant obstacle velocity.
    Separate obstacle samples for the backup channel can preserve the original
    instantaneous CBF when densing the lidar surface samples.
    """
    if grid_size < 2 or steps_per_phase < 1:
        raise ValueError("Require at least two grid points and one step per phase")
    if backup_model not in BACKUP_MODELS:
        raise ValueError(f"Unknown backup model {backup_model!r}")
    limits = np.array([horizon, cbf_rate, reachability_decay, clearance_scale])
    if not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Horizon, rates, and clearance scale must be finite and positive")
    if not np.isfinite(terminal_hold) or terminal_hold < 0:
        raise ValueError("Terminal hold must be finite and nonnegative")

    axis = np.linspace(-1.0, 1.0, grid_size)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    commands = grid.reshape(-1, 2)
    feasible = (
        np.abs(commands).sum(axis=-1) <= 1 + 1e-12
        if wheel_coupled else np.ones(len(commands), dtype=bool)
    )
    if min_linear_command > -1.0:
        feasible = feasible & (commands[:, 0] >= min_linear_command - 1e-12)
    # Equation 5.2 is a graded switching-time proxy. An unchanged axis has zero cost.
    change = commands - observation.velocity
    acceleration = np.where(change[:, 0] >= 0, drive.acceleration, drive.braking)
    rate = np.column_stack((acceleration, np.full(len(commands), drive.angular_acceleration)))
    lag = np.array([drive.linear_lag, drive.angular_lag])
    switching_time = np.max(np.abs(change) / rate + lag * (np.abs(change) > 1e-12), axis=-1)
    reachability = feasible * np.exp(-reachability_decay * switching_time)

    if len(observation.points):
        geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
        active = geometry.active
        offsets = obstacle_rate + cbf_rate * clearance[:, None]
        cbf_margin = np.min(commands @ sensitivity[active].T + offsets[active], axis=-1)
    else:
        cbf_margin = np.full(len(commands), np.inf)

    poses, times, intent = _backup_trajectory(
        drive, observation.velocity, commands, horizon, steps_per_phase, stop_tolerance,
        terminal_hold=terminal_hold,
    )
    if backup_model.startswith("kinematic"):
        # Instant acquisition of the command, then instant stop at the horizon.
        sample_time = np.linspace(0, horizon, steps_per_phase + 1)[:, None]
        yaw = sample_time * (drive.turn * commands[:, 1])
        travel = sample_time * commands[:, 0] * np.sinc(yaw / (2 * np.pi))
        poses = np.stack((travel * np.cos(yaw / 2), travel * np.sin(yaw / 2), yaw), axis=-1)
        times = np.broadcast_to(sample_time, yaw.shape)
    backup_obstacles = observation if backup_observation is None else backup_observation
    if (native.active() and footprint.axis_aligned_box is not None and
            backup_model in ("full","static") and len(backup_obstacles.points)):
        backup_clearance = native.field(poses, times, footprint, backup_obstacles, backup_model == "static")
    elif len(backup_obstacles.points):
        velocities = 0.0 if backup_model == "static" else backup_obstacles.obstacle_velocity
        offset = (
            backup_obstacles.points + times[..., None, None] * velocities
            - poses[..., None, :2]
        )
        if backup_model == "kinematic_circle":
            distance = np.linalg.norm(offset, axis=-1) - footprint.circumradius
        else:
            yaw = poses[..., 2, None]
            x, y = np.moveaxis(offset, -1, 0)
            c, s = np.cos(yaw), np.sin(yaw)
            local = np.stack((c * x + s * y, -s * x + c * y), axis=-1)
            distance = footprint.signed_distance(local)
        margins = distance - backup_obstacles.safety_clearance
        backup_clearance = np.min(margins, axis=(0, 2))
    else:
        backup_clearance = np.full(len(commands), np.inf)

    goal_dist = np.linalg.norm(observation.goal)
    intent_dist = np.linalg.norm(observation.goal - intent, axis=-1)
    progress = np.clip((goal_dist - intent_dist) / horizon, -1, 1)
    shape = (grid_size, grid_size)
    channels = np.stack(
        [reachability, np.tanh(cbf_margin / clearance_scale),
         np.tanh(backup_clearance / clearance_scale), progress]
    ).reshape(-1, *shape)
    return FieldResult(
        channels, grid, feasible.reshape(shape),
        cbf_margin.reshape(shape), backup_clearance.reshape(shape),
    )


def lidar_chord_samples(
    observation: Observation,
    hit_mask,
    *,
    subdivisions: int = 4,
    max_gap: float = 0.65,
    cover_chord: bool = False,
    max_depth_jump: float | None = None,
    max_speed_change: float = 0.15,
    cover_scale: float = 1.0,
) -> Observation:
    """Subdivide short chords between consecutive lidar hits.

    A chord assumes locally continuous visible surface. Discontinuities in
    beam index, gap length, radial depth jump or measured obstacle velocity
    prevent linking. Optional radius inflation covers each inferred chord.
    """
    beam = np.flatnonzero(hit_mask)
    if len(beam) != len(observation.points):
        raise ValueError("Expected one obstacle sample per true lidar beam")
    if subdivisions < 1 or not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Expected at least one segment and a finite positive gap limit")
    gap = np.linalg.norm(np.diff(observation.points, axis=0), axis=1)
    speed_change = np.linalg.norm(np.diff(observation.obstacle_velocity, axis=0), axis=1)
    link = (np.diff(beam) == 1) & (gap <= max_gap) & (speed_change <= max_speed_change)
    if max_depth_jump is not None:
        radii = np.linalg.norm(observation.points, axis=1)
        link &= np.abs(np.diff(radii)) <= max_depth_jump
    if not np.any(link):
        return observation

    fraction = np.linspace(0, 1, subdivisions + 1)[1:-1][None, :, None]

    def interpolate(values):
        return (values[:-1][link, None] + fraction * np.diff(values, axis=0)[link, None]).reshape(
            -1, values.shape[-1]
        )

    clearance = np.broadcast_to(observation.safety_clearance, (len(beam),))
    endpoint_padding = np.zeros(len(beam))
    interior_clearance = interpolate(clearance[:, None]).ravel()
    if cover_chord:
        radius = np.where(link, cover_scale * gap / (2 * subdivisions), 0)
        endpoint_padding[:-1] = radius
        endpoint_padding[1:] = np.maximum(endpoint_padding[1:], radius)
        interior_clearance += np.repeat(radius[link], subdivisions - 1)
    return replace(
        observation,
        points=np.concatenate((observation.points, interpolate(observation.points))),
        obstacle_velocity=np.concatenate((
            observation.obstacle_velocity, interpolate(observation.obstacle_velocity),
        )),
        safety_clearance=np.concatenate((clearance + endpoint_padding, interior_clearance)),
    )


def _backup_trajectory(drive, velocity, commands, horizon, steps, tolerance, terminal_hold=0):
    initial = np.concatenate((np.zeros(3), velocity))
    intent = drive.sample_held_command(initial, commands, horizon, steps)
    stop_time = drive.stop_time(intent[-1, :, 3:], tolerance)
    backup = drive.sample_held_command(intent[-1], [0, 0], stop_time, steps)
    poses = np.concatenate((intent[..., :3], backup[1:, ..., :3]))
    times = np.concatenate(
        [np.broadcast_to(np.linspace(0, horizon, steps + 1)[:, None], (steps + 1, len(commands))),
         horizon + np.linspace(0, 1, steps + 1)[1:, None] * stop_time],
        axis=0,
    )
    if terminal_hold:
        dwell = drive.sample_held_command(backup[-1], [0, 0], terminal_hold, steps)
        dwell_times = times[-1] + np.linspace(0, terminal_hold, steps + 1)[1:, None]
        poses = np.concatenate((poses, dwell[1:, ..., :3]))
        times = np.concatenate((times, dwell_times))
    return poses, times, intent[-1, :, :2]


def far_polar_map(
    observation: Observation,
    *,
    n_bins: int = 64,
    max_range: float = 12.0,
    near_range: float = 3.0,
) -> np.ndarray:
    """Strictly dimensionless 360-deg dual-scale polar obstacle & velocity map of shape (4, n_bins).

    Channels in robot body frame across angular sectors [-pi, pi):
      0: far_proximity  = clip(1 - r_eff* / max_range, 0, 1)  [long-horizon 0..12 L layout]
      1: near_proximity = clip(1 - r_eff* / near_range, 0, 1) [high-res 0..3 L wall/gap zoom]
      2: closing_speed  = clip(-(e_r . v_obs*) / 2, -1, 1)    [dimensionless radial approach]
      3: tangential_spd = clip((e_t . v_obs*) / 2, -1, 1)     [dimensionless lateral crossing]

    Because every input is already normalized by (L, v_max), the output is bit-invariant
    under arbitrary Buckingham-Pi physical rescaling (e.g. 3 mm microrobot <-> 2.4 m rover).
    """
    out = np.zeros((4, int(n_bins)), dtype=np.float32)
    pts = observation.points
    if len(pts) == 0:
        return out
    r_raw = np.hypot(pts[:, 0], pts[:, 1])
    clr = np.broadcast_to(observation.safety_clearance, (len(pts),))
    r_eff = np.maximum(0.0, r_raw - clr)
    valid = (r_raw > 1e-9) & (r_eff < max_range)
    if not np.any(valid):
        return out

    p = pts[valid]
    v = observation.obstacle_velocity[valid]
    r = r_raw[valid]
    re = r_eff[valid]

    angles = np.arctan2(p[:, 1], p[:, 0])
    bins = (np.floor((angles + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int64)) % n_bins

    inv_r = 1.0 / r
    ex = p[:, 0] * inv_r
    ey = p[:, 1] * inv_r
    v_rad = ex * v[:, 0] + ey * v[:, 1]
    v_tan = -ey * v[:, 0] + ex * v[:, 1]

    feats = np.empty((4, len(p)), dtype=np.float32)
    feats[0] = np.clip(1.0 - re / max_range, 0.0, 1.0)
    feats[1] = np.clip(1.0 - re / near_range, 0.0, 1.0)
    feats[2] = np.clip(-0.5 * v_rad, -1.0, 1.0)
    feats[3] = np.clip(0.5 * v_tan, -1.0, 1.0)

    # Assign farthest-first so nearest hit in each angular sector wins deterministically
    order = np.argsort(-re, kind="stable")
    out[:, bins[order]] = feats[:, order]
    return out

