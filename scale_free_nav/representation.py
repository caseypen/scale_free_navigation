"""V1 point features and V2 control-space viability diagnostics."""

from dataclasses import dataclass, replace

import numpy as np

BACKUP_MODELS = ("full", "static", "kinematic_circle", "kinematic_polygon", "projected_cbf")

from . import native
from .dynamics import DimensionlessDrive, DriveParameters, _actuator_step
from .geometry import PolygonFootprint


FIELD_CHANNELS = ("reachability", "instantaneous CBF", "backup clearance", "goal progress")
FIELD_CHANNELS_SPLIT = (*FIELD_CHANNELS, "dynamic backup clearance")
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
    backup_dyn_clearance: np.ndarray | None = None
    backup_zero_clearance: np.ndarray | None = None


def _dynamic_point_mask(obs: Observation, speed_thresh: float) -> np.ndarray:
    """Boolean mask identifying moving or accelerating obstacle points."""
    if len(obs.points) == 0:
        return np.zeros(0, dtype=bool)
    obs_spd = np.linalg.norm(obs.obstacle_velocity, axis=-1)
    is_dyn = obs_spd >= float(speed_thresh)
    if obs.obstacle_accel is not None:
        is_dyn = is_dyn | (obs.obstacle_accel > 0.0)
    return is_dyn


def _conformal_radius(
    times: np.ndarray,
    *,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
) -> np.ndarray:
    """Dimensionless 2D split-conformal expansion radius r_conf(t*; a*) from Eq. (4.3)."""
    if dyn_conformal_q <= 0.0:
        return np.zeros_like(times, dtype=float)
    t_eff = np.asarray(times, dtype=float) + float(obs_packet_age)
    if dyn_conformal_t_cap is not None:
        t_eff = np.minimum(t_eff, float(dyn_conformal_t_cap))
    r_conf = 0.5 * float(dyn_conformal_q) * t_eff * (t_eff + float(dt_ref_star))
    if dyn_conformal_cap is not None:
        r_conf = np.minimum(r_conf, float(dyn_conformal_cap))
    return r_conf


def _evaluate_backup_clearances(
    poses: np.ndarray,
    times: np.ndarray,
    footprint: PolygonFootprint,
    backup_obstacles: Observation,
    backup_model: str,
    *,
    max_drift: float = 0.0,
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    split_static_dynamic: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute combined and (optional) dynamic-only backup clearances along trajectories."""
    n_cmd = times.shape[1]
    if len(backup_obstacles.points) == 0:
        full_inf = np.full(n_cmd, np.inf, dtype=float)
        return full_inf, (full_inf.copy() if split_static_dynamic else None)

    static_mode = backup_model == "static"
    is_dyn = (
        np.zeros(len(backup_obstacles.points), dtype=bool)
        if static_mode
        else _dynamic_point_mask(backup_obstacles, dyn_speed_thresh)
    )
    drift = max(0.0, float(max_drift))
    has_tube = backup_obstacles.obstacle_tube is not None
    if (
        native.active()
        and footprint.axis_aligned_box is not None
        and backup_model in ("full", "static")
        and drift == 0.0
        and not has_tube
    ):
        res = native.field(
            poses,
            times,
            footprint,
            backup_obstacles,
            static_mode,
            is_dyn=is_dyn,
            dyn_const_buffer=dyn_const_buffer,
            dyn_conformal_q=dyn_conformal_q,
            obs_packet_age=obs_packet_age,
            dt_ref_star=dt_ref_star,
            dyn_conformal_t_cap=dyn_conformal_t_cap,
            dyn_conformal_cap=dyn_conformal_cap,
            split_static_dynamic=split_static_dynamic,
        )
        if split_static_dynamic:
            return res[0], res[1]
        return res, None

    velocities = 0.0 if static_mode else backup_obstacles.obstacle_velocity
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
    if has_tube:
        margins = margins - backup_obstacles.obstacle_tube[None, None, :]
    if drift > 0.0:
        margins = margins - drift * times[..., None]
    if np.any(is_dyn) and (dyn_const_buffer > 0.0 or dyn_conformal_q > 0.0):
        r_conf = _conformal_radius(
            times,
            dyn_conformal_q=dyn_conformal_q,
            obs_packet_age=obs_packet_age,
            dt_ref_star=dt_ref_star,
            dyn_conformal_t_cap=dyn_conformal_t_cap,
            dyn_conformal_cap=dyn_conformal_cap,
        )
        dyn_extra = float(dyn_const_buffer) + r_conf[..., None]
        margins = np.where(is_dyn[None, None, :], margins - dyn_extra, margins)
    backup_clearance = np.min(margins, axis=(0, 2))
    if not split_static_dynamic:
        return backup_clearance, None
    if np.any(is_dyn):
        backup_dyn = np.min(margins[:, :, is_dyn], axis=(0, 2))
    else:
        backup_dyn = np.full(n_cmd, np.inf, dtype=float)
    return backup_clearance, backup_dyn


def _point_terms(drive, footprint, observation):
    geometry = footprint.query(observation.points)
    nx, ny = np.moveaxis(geometry.normals, -1, 0)
    rx, ry = np.moveaxis(geometry.closest_points, -1, 0)
    sensitivity = np.stack((-nx, drive.turn * (nx * ry - ny * rx)), axis=-1)
    obstacle_rate = np.einsum("nej,nj->ne", geometry.normals, observation.obstacle_velocity)
    clearance = geometry.signed_distance - observation.safety_clearance
    return geometry, clearance, sensitivity, obstacle_rate


def _project_kinematic(
    u: np.ndarray,
    *,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
) -> np.ndarray:
    """Exact closed-form projection of [..., 2] normalized command onto U_kin."""
    out = np.array(u, dtype=float, copy=True)
    out[..., 0] = np.clip(out[..., 0], float(min_linear_command), 1.0)
    out[..., 1] = np.clip(out[..., 1], -1.0, 1.0)
    if wheel_coupled:
        s = np.abs(out[..., 0]) + np.abs(out[..., 1])
        over = s > 1.0
        if np.any(over):
            av = np.abs(out[over, 0])
            aw = np.abs(out[over, 1])
            tau = 0.5 * (av + aw - 1.0)
            nv = np.maximum(av - tau, 0.0)
            nw = np.maximum(aw - tau, 0.0)
            out[over, 0] = np.clip(np.sign(out[over, 0]) * nv, float(min_linear_command), 1.0)
            out[over, 1] = np.sign(out[over, 1]) * nw
    if ackermann_kappa is not None:
        kappa = float(ackermann_kappa)
        # Exact Euclidean projection onto cone |w| <= kappa * |v| (handles sign cleanly)
        lim = kappa * np.abs(out[..., 0])
        outside = np.abs(out[..., 1]) > lim
        if np.any(outside):
            v_o = out[outside, 0]
            w_o = out[outside, 1]
            # Project onto nearest ray w = sgn(w) * kappa * sgn(v) * v
            sv = np.where(v_o >= 0.0, 1.0, -1.0)
            sw = np.where(w_o >= 0.0, 1.0, -1.0)
            t_proj = np.maximum(0.0, (sv * v_o + kappa * sw * w_o) / (1.0 + kappa * kappa))
            v_new = np.clip(sv * t_proj, float(min_linear_command), 1.0)
            w_new = np.clip(sw * kappa * np.abs(v_new), -1.0, 1.0)
            out[outside, 0] = v_new
            out[outside, 1] = w_new
    return out


def hocbf_safe_closing_speed(
    drive: DimensionlessDrive,
    sensitivity: np.ndarray,
    clearance: np.ndarray,
    *,
    dt_hold: float = 0.15,
    safety_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Online 2nd-order HOCBF / braking-consistent max safe closing speed and equivalent gamma.

    Derived directly from the saturated first-order actuator ODE Eq. (1.2) & Eq. (2.5):
      v_close * dt_hold + d_stop*(v_close; D_m, tau_m) <= h_m*
    where D_m = |a_v| * Pi_brk + |a_w| * Pi_alpha is the max clearance-rate deceleration
    along active constraint m and tau_m is the authority-weighted actuator lag.

    Returns (v_safe, gamma_eff) matching the shape of `clearance`, strictly scale-invariant
    under Buckingham-Pi rescaling and C^1-continuous across the lag/braking transition.
    """
    mag = np.abs(sensitivity)
    d_m = np.maximum(
        (mag[..., 0] * float(drive.braking) + mag[..., 1] * float(drive.angular_acceleration))
        * float(safety_scale),
        1e-6,
    )
    total_mag = mag[..., 0] + mag[..., 1]
    tau_m = (
        mag[..., 0] * float(drive.linear_lag) + mag[..., 1] * float(drive.angular_lag)
    ) / (total_mag + 1e-8)
    dt_h = max(0.0, float(dt_hold))
    tau_tot = np.maximum(tau_m + dt_h, 1e-6)

    h = np.asarray(clearance, dtype=float)
    h_tr = d_m * tau_m * tau_tot
    # Exact quadratic root for h > h_tr: v^2/(2D) + v*dt_h + D*tau^2/2 = h
    disc = np.maximum(0.0, (d_m * dt_h) ** 2 + d_m * (2.0 * h - d_m * (tau_m ** 2)))
    v_quad = -d_m * dt_h + np.sqrt(disc)
    v_lin = h / tau_tot
    v_safe = np.where(h > h_tr, v_quad, v_lin)
    gamma_eff = np.where(np.abs(h) > 1e-6, v_safe / np.where(np.abs(h) > 1e-6, h, 1.0), 1.0 / tau_tot)
    return v_safe, gamma_eff


def project_command_cbf(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    u_nom: np.ndarray,
    *,
    cbf_rate: float | str = "hocbf",
    dt_hold: float = 0.15,
    hocbf_scale: float = 0.85,
    cbf_margin: float = 0.025,
    weights: tuple[float, float] = (1.0, 0.35),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    max_iters: int = 5,
    top_k: int = 8,
    max_shift: float = 0.85,
) -> tuple[np.ndarray, bool, float]:
    """Closed-form weighted Dykstra projection onto dimensionless CBF half-spaces.

    Supports both fixed scalar `cbf_rate` and online 2nd-order HOCBF (`cbf_rate="hocbf"`),
    which estimates the exact braking-consistent decay rate gamma_eff(h*, Pi, dt_hold) online.
    100% scale-invariant under Buckingham-Pi rescaling (<1e-12 across 800x).
    Returns (u_proj, modified, min_cbf_margin_after).
    """
    u = _project_kinematic(
        np.asarray(u_nom, dtype=float),
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
    )
    if len(observation.points) == 0:
        return u, False, float("inf")

    gain = np.asarray(vel_gain, dtype=float)
    geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
    if not np.allclose(gain, 1.0):
        sensitivity = sensitivity * gain

    # Optional dynamic-only conformal inflation at lookahead dt_hold (static rays = 0 pad)
    eff_clr = clearance
    if dyn_const_buffer > 0.0 or dyn_conformal_q > 0.0:
        is_dyn = _dynamic_point_mask(observation, dyn_speed_thresh)
        if np.any(is_dyn):
            r_c = float(
                _conformal_radius(
                    np.asarray(dt_hold, dtype=float),
                    dyn_conformal_q=dyn_conformal_q,
                    obs_packet_age=obs_packet_age,
                    dt_ref_star=dt_ref_star,
                    dyn_conformal_t_cap=dyn_conformal_t_cap,
                    dyn_conformal_cap=dyn_conformal_cap,
                )
            )
            eff_clr = np.where(is_dyn, clearance - (float(dyn_const_buffer) + r_c), clearance)

    active = geometry.active
    A = sensitivity[active]  # (M, 2)
    h_act = np.broadcast_to(eff_clr[:, None], active.shape)[active]
    v_obs_act = obstacle_rate[active]
    if cbf_rate == "hocbf":
        v_safe, _ = hocbf_safe_closing_speed(
            drive, A, h_act, dt_hold=dt_hold, safety_scale=hocbf_scale
        )
        b_full = v_obs_act + v_safe - float(cbf_margin)
    else:
        b_full = v_obs_act + float(cbf_rate) * h_act - float(cbf_margin)

    margins0 = A @ u + b_full
    min0 = float(np.min(margins0))
    if min0 >= 0.0:
        return u, False, min0

    A_sub, b_sub = A, b_full
    if len(margins0) > top_k:
        idx = np.argpartition(margins0, top_k)[:top_k]
        A_sub, b_sub = A[idx], b_full[idx]

    inv_w = np.array([1.0 / float(weights[0]), 1.0 / float(weights[1])], dtype=float)
    denom = np.sum((A_sub * A_sub) * inv_w[None, :], axis=-1) + 1e-9
    u_orig = u.copy()

    inc_h = np.zeros((len(A_sub), 2), dtype=float)
    inc_u = np.zeros(2, dtype=float)
    for _ in range(int(max_iters)):
        for m in range(len(A_sub)):
            y = u + inc_h[m]
            val = float(A_sub[m] @ y + b_sub[m])
            if val < 0.0:
                u_new = y - (val / denom[m]) * (inv_w * A_sub[m])
            else:
                u_new = y
            inc_h[m] = y - u_new
            u = u_new
        y_box = u + inc_u
        u_new = _project_kinematic(
            y_box,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
        )
        inc_u = y_box - u_new
        u = u_new

    shift = float(np.linalg.norm(u - u_orig))
    if shift > float(max_shift):
        u = u_orig + (float(max_shift) / shift) * (u - u_orig)
        u = _project_kinematic(
            u,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
        )

    min_after = float(np.min(A @ u + b_full))
    return u, True, min_after


def _batch_box_or_poly_terms(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    local_pts: np.ndarray,
    local_vel: np.ndarray,
    safety_clr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized clearance, unit-velocity sensitivity A_raw, and obstacle rate for (R, M, 2) points."""
    rect = footprint.axis_aligned_box
    if rect is not None:
        center, half = rect
        p_rel = local_pts - center
        clamped = np.clip(p_rel, -half, half)
        diff = p_rel - clamped
        ext_dist = np.hypot(diff[..., 0], diff[..., 1])
        outside = ext_dist > 1e-12
        inv_d = np.where(outside, 1.0 / np.where(outside, ext_dist, 1.0), 0.0)

        dx = half[0] - np.abs(p_rel[..., 0])
        dy = half[1] - np.abs(p_rel[..., 1])
        x_near = dx <= dy
        int_dist = -np.minimum(dx, dy)
        sx = np.where(p_rel[..., 0] >= 0.0, 1.0, -1.0)
        sy = np.where(p_rel[..., 1] >= 0.0, 1.0, -1.0)
        int_nx = np.where(x_near, sx, 0.0)
        int_ny = np.where(x_near, 0.0, sy)
        int_cx = np.where(x_near, center[0] + sx * half[0], local_pts[..., 0])
        int_cy = np.where(x_near, local_pts[..., 1], center[1] + sy * half[1])

        signed_dist = np.where(outside, ext_dist, int_dist)
        nx = np.where(outside, diff[..., 0] * inv_d, int_nx)
        ny = np.where(outside, diff[..., 1] * inv_d, int_ny)
        rx = np.where(outside, center[0] + clamped[..., 0], int_cx)
        ry = np.where(outside, center[1] + clamped[..., 1], int_cy)
    else:
        r_n, m_n = local_pts.shape[:2]
        signed_dist = np.empty((r_n, m_n), dtype=float)
        nx = np.empty((r_n, m_n), dtype=float)
        ny = np.empty((r_n, m_n), dtype=float)
        rx = np.empty((r_n, m_n), dtype=float)
        ry = np.empty((r_n, m_n), dtype=float)
        pt_idx = np.arange(m_n)
        for r_i in range(r_n):
            geom = footprint.query(local_pts[r_i])
            edge = np.argmax(geom.active, axis=1)
            signed_dist[r_i] = geom.signed_distance
            nx[r_i] = geom.normals[pt_idx, edge, 0]
            ny[r_i] = geom.normals[pt_idx, edge, 1]
            rx[r_i] = geom.closest_points[pt_idx, edge, 0]
            ry[r_i] = geom.closest_points[pt_idx, edge, 1]

    a_raw = np.stack((-nx, float(drive.turn) * (nx * ry - ny * rx)), axis=-1)
    v_obs_rate = nx * local_vel[..., 0] + ny * local_vel[..., 1]
    clr = signed_dist - safety_clr[None, :]
    return clr, a_raw, v_obs_rate


def _project_kinematic_scalar(
    v: float,
    w: float,
    min_linear_command: float,
    wheel_coupled: bool,
    ackermann_kappa: float | None,
) -> tuple[float, float]:
    """Zero-allocation scalar equivalent of _project_kinematic for inner Dykstra loops."""
    if v < min_linear_command:
        v = min_linear_command
    elif v > 1.0:
        v = 1.0
    if w < -1.0:
        w = -1.0
    elif w > 1.0:
        w = 1.0
    if wheel_coupled:
        av = -v if v < 0.0 else v
        aw = -w if w < 0.0 else w
        if av + aw > 1.0:
            tau = 0.5 * (av + aw - 1.0)
            nv = av - tau if av > tau else 0.0
            nw = aw - tau if aw > tau else 0.0
            v = (-nv if v < 0.0 else (nv if v > 0.0 else 0.0))
            if v < min_linear_command:
                v = min_linear_command
            elif v > 1.0:
                v = 1.0
            w = (-nw if w < 0.0 else (nw if w > 0.0 else 0.0))
    if ackermann_kappa is not None:
        av = -v if v < 0.0 else v
        aw = -w if w < 0.0 else w
        if aw > ackermann_kappa * av:
            sv = 1.0 if v >= 0.0 else -1.0
            sw = 1.0 if w >= 0.0 else -1.0
            t_proj = (sv * v + ackermann_kappa * sw * w) / (1.0 + ackermann_kappa * ackermann_kappa)
            if t_proj < 0.0:
                t_proj = 0.0
            v_new = sv * t_proj
            if v_new < min_linear_command:
                v_new = min_linear_command
            elif v_new > 1.0:
                v_new = 1.0
            av_new = -v_new if v_new < 0.0 else v_new
            w_new = sw * ackermann_kappa * av_new
            if w_new < -1.0:
                w_new = -1.0
            elif w_new > 1.0:
                w_new = 1.0
            v, w = v_new, w_new
    return v, w


def _batch_projected_backup_cmd(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    state: np.ndarray,
    t_k: float,
    obs_pts: np.ndarray,
    obs_vel: np.ndarray,
    obs_clr: np.ndarray,
    is_dyn: np.ndarray,
    *,
    dt_bak: float = 0.125,
    terminal_hold: float = 0.5,
    proj_cbf_rate: float | str = "hocbf",
    hocbf_scale: float = 0.80,
    cbf_margin: float = 0.05,
    weights: tuple[float, float] = (1.0, 0.25),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    gain: np.ndarray | None = None,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    top_k: int = 6,
    max_iters: int = 4,
) -> np.ndarray:
    """Momentum- and curvature-aware 2nd-order HOCBF collaborative backup around u_nom=(0,0).

    Uses exact saturated coasting velocity v_1(0) + directional command authority over dt_bak,
    dwell-aware moving-obstacle anticipation, and unicycle offset-point steering sensitivity
    for front flat-bumper obstacles and rear chasers. Strictly scale-invariant (<1e-12).
    """
    r_n = len(state)
    u_out = np.zeros((r_n, 2), dtype=float)
    if min_linear_command > 0.0:
        u_out[:, 0] = float(min_linear_command)
    if r_n == 0 or len(obs_pts) == 0:
        return u_out

    if gain is None:
        gain = np.ones(2, dtype=float)
    dt_b = float(dt_bak)

    # Transform obstacle points (extrapolated to t_k) into each pixel's instantaneous body frame
    pts_t = obs_pts + float(t_k) * obs_vel
    dx = pts_t[None, :, 0] - state[:, None, 0]
    dy = pts_t[None, :, 1] - state[:, None, 1]
    c = np.cos(state[:, 2])[:, None]
    s = np.sin(state[:, 2])[:, None]
    local_pts = np.stack((c * dx + s * dy, -s * dx + c * dy), axis=-1)
    vx = obs_vel[None, :, 0]
    vy = obs_vel[None, :, 1]
    local_vel = np.stack((c * vx + s * vy, -s * vx + c * vy), axis=-1)

    clr, a_raw, v_obs_rate = _batch_box_or_poly_terms(drive, footprint, local_pts, local_vel, obs_clr)
    eff_clr = clr
    if np.any(is_dyn) and (dyn_const_buffer > 0.0 or dyn_conformal_q > 0.0):
        r_c = float(
            _conformal_radius(
                np.asarray(float(t_k) + dt_b, dtype=float),
                dyn_conformal_q=dyn_conformal_q,
                obs_packet_age=obs_packet_age,
                dt_ref_star=dt_ref_star,
                dyn_conformal_t_cap=dyn_conformal_t_cap,
                dyn_conformal_cap=dyn_conformal_cap,
            )
        )
        eff_clr = np.where(is_dyn[None, :], clr - (float(dyn_const_buffer) + r_c), clr)

    # Unicycle offset-point steering sensitivity: resolves flat-front-face rotational sign
    # inversion when moving forward toward an obstacle, and adds lane-exit dodge for rear chasers.
    vel_cur = state[:, 3:]
    ell_body = 0.5 * float(footprint.circumradius)
    v_fwd = np.maximum(vel_cur[:, 0:1], 0.0)
    l_look = ell_body + v_fwd * (0.5 * float(drive.linear_lag) + v_fwd / (2.5 * float(drive.braking)))
    r_norm = np.hypot(local_pts[..., 0], local_pts[..., 1]) + 1e-6
    ey = local_pts[..., 1] / r_norm
    front_flat = (a_raw[..., 0] < -0.5) & (local_pts[..., 0] > 0.0) & (v_fwd > 0.05)
    a_steer = a_raw.copy()
    a_steer[..., 1] = np.where(front_flat, -float(drive.turn) * l_look * ey, a_raw[..., 1])
    rear_chase = (a_raw[..., 0] > 0.4) & (v_obs_rate < -0.1)
    if np.any(rear_chase):
        ey_sign = np.where(local_pts[..., 1] >= 0.0, 1.0, -1.0)
        a_w_dodge = -float(drive.turn) * max(ell_body, 0.35) * np.maximum(np.abs(ey), 0.40) * ey_sign
        a_steer[..., 1] = np.where(rear_chase, a_w_dodge, a_steer[..., 1])

    # Exact saturated actuator response over dt_bak for u=0, +1, -1
    lag = np.array([drive.linear_lag, drive.angular_lag], dtype=float)
    upper = np.array([drive.acceleration, drive.angular_acceleration], dtype=float)
    lower = np.array([drive.braking, drive.angular_acceleration], dtype=float)
    zero_cmd = np.zeros_like(vel_cur)
    pos_cmd = np.broadcast_to(gain, vel_cur.shape)
    neg_cmd = -pos_cmd
    v1_0, int_0 = _actuator_step(vel_cur, zero_cmd, lag, upper, lower, dt_b)
    v1_p, int_p = _actuator_step(vel_cur, pos_cmd, lag, upper, lower, dt_b)
    v1_n, int_n = _actuator_step(vel_cur, neg_cmd, lag, upper, lower, dt_b)
    vavg_0 = int_0 / dt_b
    g1_p = np.maximum(v1_p - v1_0, 0.0)
    g1_n = np.maximum(v1_0 - v1_n, 0.0)
    gavg_p = np.maximum((int_p - int_0) / dt_b, 0.0)
    gavg_n = np.maximum((int_0 - int_n) / dt_b, 0.0)

    # Predicted clearance after dt_bak under zero command (including moving-obstacle dwell sweep)
    dwell_look = min(max(0.0, float(terminal_hold)), 0.40)
    h_after_0 = (
        eff_clr
        + dt_b * (np.einsum("rmi,ri->rm", a_raw, vavg_0) + v_obs_rate)
        + np.minimum(v_obs_rate, 0.0) * dwell_look
    )
    if proj_cbf_rate == "hocbf":
        v_safe, gamma_eff = hocbf_safe_closing_speed(
            drive, a_raw, h_after_0, dt_hold=0.5 * dt_b, safety_scale=hocbf_scale
        )
        gamma_eff = np.clip(gamma_eff, 0.25, 8.0)
    else:
        g_val = float(proj_cbf_rate)
        v_safe = g_val * h_after_0
        gamma_eff = np.full_like(h_after_0, g_val)

    b0 = np.einsum("rmi,ri->rm", a_raw, v1_0) + v_obs_rate + v_safe - float(cbf_margin)
    min_b0 = np.min(b0, axis=-1)
    violated = np.flatnonzero(min_b0 < 0.0)
    if len(violated) == 0:
        return u_out

    inv_w0 = 1.0 / float(weights[0])
    inv_w1 = 1.0 / float(weights[1])
    k_lim = int(top_k)
    n_it = int(max_iters)
    min_v = float(min_linear_command)
    wc = bool(wheel_coupled)
    ack = None if ackermann_kappa is None else float(ackermann_kappa)
    n_alloc = min(k_lim, obs_pts.shape[0])
    inc_h0 = [0.0] * n_alloc
    inc_h1 = [0.0] * n_alloc

    for r_i in violated:
        b_row = b0[r_i]
        if len(b_row) > k_lim:
            idx = np.argsort(b_row, kind="stable")[:k_lim]
        else:
            idx = np.arange(len(b_row))
        a_sub = a_steer[r_i, idx]
        b_sub = b_row[idx]
        g_sub = gamma_eff[r_i, idx] * dt_b
        g1p0, g1p1 = float(g1_p[r_i, 0]), float(g1_p[r_i, 1])
        g1n0, g1n1 = float(g1_n[r_i, 0]), float(g1_n[r_i, 1])
        gap0, gap1 = float(gavg_p[r_i, 0]), float(gavg_p[r_i, 1])
        gan0, gan1 = float(gavg_n[r_i, 0]), float(gavg_n[r_i, 1])

        u0 = float(u_out[r_i, 0])
        u1 = float(u_out[r_i, 1])
        n_c = len(idx)
        for m_i in range(n_c):
            inc_h0[m_i] = 0.0
            inc_h1[m_i] = 0.0
        inc_u0, inc_u1 = 0.0, 0.0
        for _ in range(n_it):
            for m_i in range(n_c):
                y0 = u0 + inc_h0[m_i]
                y1 = u1 + inc_h1[m_i]
                a0 = float(a_sub[m_i, 0])
                a1 = float(a_sub[m_i, 1])
                gm = float(g_sub[m_i])
                s0 = (g1p0 + gm * gap0) if y0 >= 0.0 else (g1n0 + gm * gan0)
                s1 = (g1p1 + gm * gap1) if y1 >= 0.0 else (g1n1 + gm * gan1)
                val = float(b_sub[m_i]) + a0 * s0 * y0 + a1 * s1 * y1
                if val < 0.0:
                    up0 = (y0 > 1e-12) or (abs(y0) <= 1e-12 and a0 > 0.0)
                    up1 = (y1 > 1e-12) or (abs(y1) <= 1e-12 and a1 > 0.0)
                    ae0 = a0 * ((g1p0 + gm * gap0) if up0 else (g1n0 + gm * gan0))
                    ae1 = a1 * ((g1p1 + gm * gap1) if up1 else (g1n1 + gm * gan1))
                    den = ae0 * ae0 * inv_w0 + ae1 * ae1 * inv_w1 + 1e-9
                    step = val / den
                    un0 = y0 - step * (inv_w0 * ae0)
                    un1 = y1 - step * (inv_w1 * ae1)
                else:
                    un0, un1 = y0, y1
                inc_h0[m_i] = y0 - un0
                inc_h1[m_i] = y1 - un1
                u0, u1 = un0, un1
            yb0 = u0 + inc_u0
            yb1 = u1 + inc_u1
            un0, un1 = _project_kinematic_scalar(yb0, yb1, min_v, wc, ack)
            inc_u0 = yb0 - un0
            inc_u1 = yb1 - un1
            u0, u1 = un0, un1
        u_out[r_i, 0] = u0
        u_out[r_i, 1] = u1

    return u_out


def _projected_cbf_backup_rollout(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    intent_poses: np.ndarray,
    intent_times: np.ndarray,
    intent_end_state: np.ndarray,
    backup_obstacles: Observation,
    *,
    horizon: float,
    steps_per_phase: int,
    stop_tolerance: float,
    terminal_hold: float,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    split_static_dynamic: bool = False,
    proj_cbf_rate: float | str = "hocbf",
    proj_dt_bak: float = 0.125,
    proj_steps: int = 6,
    proj_hocbf_scale: float = 0.80,
    proj_cbf_margin: float = 0.05,
    proj_weights: tuple[float, float] = (1.0, 0.25),
    max_drift: float = 0.0,
    intent_clr: np.ndarray | None = None,
    intent_dyn_clr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float, float]:
    """Execute collaborative HOCBF-projected backup after unmodified intent [0, T_H].

    Every trajectory terminates with a real zero-command stopping phase plus terminal dwell,
    evaluated by the exact 2nd-order ODE and C++17 clearance kernel (when active).
    Returns (backup_clr, backup_dyn_clr, max_dt_sub_0, t_total_0).
    """
    r_n = len(intent_end_state)
    is_dyn = _dynamic_point_mask(backup_obstacles, dyn_speed_thresh)
    drift = max(0.0, float(max_drift))
    if (
        native.active()
        and footprint.axis_aligned_box is not None
        and drift == 0.0
        and backup_obstacles.obstacle_tube is None
    ):
        if intent_clr is None or (split_static_dynamic and intent_dyn_clr is None):
            ic, idc = _evaluate_backup_clearances(
                intent_poses,
                intent_times,
                footprint,
                backup_obstacles,
                "full",
                dyn_speed_thresh=dyn_speed_thresh,
                dyn_const_buffer=dyn_const_buffer,
                dyn_conformal_q=dyn_conformal_q,
                obs_packet_age=obs_packet_age,
                dt_ref_star=dt_ref_star,
                dyn_conformal_t_cap=dyn_conformal_t_cap,
                dyn_conformal_cap=dyn_conformal_cap,
                split_static_dynamic=split_static_dynamic,
            )
            intent_clr = ic if intent_clr is None else intent_clr
            intent_dyn_clr = idc if intent_dyn_clr is None else intent_dyn_clr
        col_clr, col_dyn, meta = native.proj_backup(
            drive,
            footprint,
            intent_end_state,
            intent_clr,
            backup_obstacles,
            intent_dyn_clr=intent_dyn_clr,
            is_dyn=is_dyn,
            horizon=horizon,
            steps_per_phase=steps_per_phase,
            stop_tolerance=stop_tolerance,
            terminal_hold=terminal_hold,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
            vel_gain=vel_gain,
            dyn_const_buffer=dyn_const_buffer,
            dyn_conformal_q=dyn_conformal_q,
            obs_packet_age=obs_packet_age,
            dt_ref_star=dt_ref_star,
            dyn_conformal_t_cap=dyn_conformal_t_cap,
            dyn_conformal_cap=dyn_conformal_cap,
            split_static_dynamic=split_static_dynamic,
            proj_cbf_rate=proj_cbf_rate,
            proj_dt_bak=proj_dt_bak,
            proj_steps=proj_steps,
            proj_hocbf_scale=proj_hocbf_scale,
            proj_cbf_margin=proj_cbf_margin,
            proj_weights=proj_weights,
        )
        return col_clr, col_dyn, float(meta[0, 0]), float(meta[0, 1])

    gain = np.asarray(vel_gain, dtype=float)
    use_gain = not np.allclose(gain, 1.0)
    obs_pts = backup_obstacles.points
    obs_vel = backup_obstacles.obstacle_velocity
    obs_clr = np.broadcast_to(backup_obstacles.safety_clearance, (len(obs_pts),)).astype(float)

    state = intent_end_state.copy()
    t_cur = float(horizon)
    dt_b = float(proj_dt_bak)
    sub_k = 2
    pose_chunks = [intent_poses]
    time_chunks = [intent_times]

    for _ in range(int(proj_steps)):
        u_col = _batch_projected_backup_cmd(
            drive,
            footprint,
            state,
            t_cur,
            obs_pts,
            obs_vel,
            obs_clr,
            is_dyn,
            dt_bak=dt_b,
            terminal_hold=terminal_hold,
            proj_cbf_rate=proj_cbf_rate,
            hocbf_scale=proj_hocbf_scale,
            cbf_margin=proj_cbf_margin,
            weights=proj_weights,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
            gain=gain,
            dyn_const_buffer=dyn_const_buffer,
            dyn_conformal_q=dyn_conformal_q,
            obs_packet_age=obs_packet_age,
            dt_ref_star=dt_ref_star,
            dyn_conformal_t_cap=dyn_conformal_t_cap,
            dyn_conformal_cap=dyn_conformal_cap,
        )
        eff_u = u_col * gain if use_gain else u_col
        seg = drive.sample_held_command(state, eff_u, dt_b, sub_k)
        pose_chunks.append(seg[1:, :, :3])
        seg_t = t_cur + np.linspace(0.0, dt_b, sub_k + 1)[1:, None]
        time_chunks.append(np.broadcast_to(seg_t, (sub_k, r_n)))
        state = seg[-1]
        t_cur += dt_b

    # Finish with an exact zero-command complete stop + optional terminal_hold dwell
    rem_stop = drive.stop_time(state[:, 3:], stop_tolerance)
    rem_traj = drive.sample_held_command(state, [0.0, 0.0], rem_stop, steps_per_phase)
    pose_chunks.append(rem_traj[1:, :, :3])
    rem_t = t_cur + np.linspace(0.0, 1.0, steps_per_phase + 1)[1:, None] * rem_stop[None, :]
    time_chunks.append(rem_t)

    if terminal_hold:
        dwell_traj = drive.sample_held_command(rem_traj[-1], [0.0, 0.0], terminal_hold, steps_per_phase)
        pose_chunks.append(dwell_traj[1:, :, :3])
        dwell_t = rem_t[-1] + np.linspace(0.0, terminal_hold, steps_per_phase + 1)[1:, None]
        time_chunks.append(dwell_t)

    poses_col = np.concatenate(pose_chunks, axis=0)
    times_col = np.concatenate(time_chunks, axis=0)
    col_clr, col_dyn = _evaluate_backup_clearances(
        poses_col,
        times_col,
        footprint,
        backup_obstacles,
        "full",
        max_drift=drift,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
        split_static_dynamic=split_static_dynamic,
    )
    dt_diffs = np.diff(times_col[:, 0])
    max_dt_0 = float(np.max(dt_diffs)) if len(dt_diffs) else 0.0
    t_tot_0 = float(times_col[-1, 0])
    return col_clr, col_dyn, max_dt_0, t_tot_0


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
    ackermann_kappa: float | None = None,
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
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    split_static_dynamic: bool = False,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    proj_rescue_thresh: float = 0.08,
    proj_cbf_rate: float | str = "hocbf",
    proj_dt_bak: float = 0.125,
    proj_steps: int = 6,
    proj_hocbf_scale: float = 0.80,
    proj_cbf_margin: float = 0.05,
    proj_weights: tuple[float, float] = (1.0, 0.25),
    ideal_motion_on_backup_clock: bool = False,
) -> FieldResult:
    """Evaluate 4 (or 5 static/dynamic decoupled) channels on a [v, omega] grid.

    The CBF channel evaluates hypothetical velocities. The backup channel
    evaluates sampled actuator motion with a zero command after the intent
    horizon, applying optional dynamic-only constant and 2D conformal expansion
    tubes (static obstacles receive zero extra inflation). The P0-3 ablation
    ideal_motion_on_backup_clock replaces only the clearance trajectory,
    retaining every timestamp. Its output is not a physical safety check.
    """
    if grid_size < 2 or steps_per_phase < 1:
        raise ValueError("Require at least two grid points and one step per phase")
    if backup_model not in BACKUP_MODELS:
        raise ValueError(f"Unknown backup model {backup_model!r}")
    limits = np.array([horizon, cbf_rate, reachability_decay, clearance_scale, dt_ref_star])
    if not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Horizon, rates, dt_ref_star, and clearance scale must be finite and positive")
    nonneg = np.array([terminal_hold, dyn_speed_thresh, dyn_const_buffer, dyn_conformal_q, obs_packet_age])
    if not np.all(np.isfinite(nonneg) & (nonneg >= 0)):
        raise ValueError("Terminal hold and dynamic buffer parameters must be finite and nonnegative")
    if ackermann_kappa is not None and (not np.isfinite(ackermann_kappa) or ackermann_kappa <= 0):
        raise ValueError("ackermann_kappa must be finite and positive")
    gain = np.asarray(vel_gain, dtype=float)
    if gain.shape != (2,) or not np.all(np.isfinite(gain) & (gain > 0) & (gain <= 1.0)):
        raise ValueError("vel_gain must be a 2-tuple in (0, 1]")

    axis = np.linspace(-1.0, 1.0, grid_size)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    commands = grid.reshape(-1, 2)
    feasible = (
        np.abs(commands).sum(axis=-1) <= 1 + 1e-12
        if wheel_coupled else np.ones(len(commands), dtype=bool)
    )
    if min_linear_command > -1.0:
        feasible = feasible & (commands[:, 0] >= min_linear_command - 1e-12)
    if ackermann_kappa is not None:
        feasible = feasible & (np.abs(commands[:, 1]) <= float(ackermann_kappa) * np.abs(commands[:, 0]) + 1e-12)
    eff_commands = commands * gain if not np.allclose(gain, 1.0) else commands
    # Equation (3.1): slip-aligned switching-time proxy. An unchanged axis has zero cost.
    change = eff_commands - observation.velocity
    acceleration = np.where(change[:, 0] >= 0, drive.acceleration, drive.braking)
    rate = np.column_stack((acceleration, np.full(len(commands), drive.angular_acceleration)))
    lag = np.array([drive.linear_lag, drive.angular_lag])
    switching_time = np.max(np.abs(change) / rate + lag * (np.abs(change) > 1e-12), axis=-1)
    reachability = feasible * np.exp(-reachability_decay * switching_time)

    if len(observation.points):
        geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
        active = geometry.active
        offsets = obstacle_rate + cbf_rate * clearance[:, None]
        cbf_margin = np.min(eff_commands @ sensitivity[active].T + offsets[active], axis=-1)
    else:
        cbf_margin = np.full(len(commands), np.inf)

    poses, times, intent, intent_end_state = _backup_trajectory(
        drive, observation.velocity, eff_commands, horizon, steps_per_phase, stop_tolerance,
        terminal_hold=terminal_hold, return_intent_state=True,
    )
    if ideal_motion_on_backup_clock:
        if backup_model != "full":
            raise ValueError("The matched-clock ablation requires the full model")
        motion_time = np.minimum(times, horizon)
        yaw = motion_time * (drive.turn * eff_commands[:, 1])
        travel = motion_time * eff_commands[:, 0] * np.sinc(yaw / (2 * np.pi))
        poses = np.stack((travel * np.cos(yaw / 2), travel * np.sin(yaw / 2), yaw), axis=-1)
    elif backup_model.startswith("kinematic"):
        # Instant acquisition of the command, then instant stop at the horizon.
        sample_time = np.linspace(0, horizon, steps_per_phase + 1)[:, None]
        yaw = sample_time * (drive.turn * eff_commands[:, 1])
        travel = sample_time * eff_commands[:, 0] * np.sinc(yaw / (2 * np.pi))
        poses = np.stack((travel * np.cos(yaw / 2), travel * np.sin(yaw / 2), yaw), axis=-1)
        times = np.broadcast_to(sample_time, yaw.shape)
    backup_obstacles = observation if backup_observation is None else backup_observation
    eval_model = "full" if backup_model == "projected_cbf" else backup_model
    backup_clearance, backup_dyn = _evaluate_backup_clearances(
        poses,
        times,
        footprint,
        backup_obstacles,
        eval_model,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
        split_static_dynamic=split_static_dynamic,
    )
    backup_zero_clearance = None
    if backup_model == "projected_cbf":
        backup_zero_clearance = backup_clearance.copy()
        if len(backup_obstacles.points) > 0:
            cand_mask = feasible & (backup_zero_clearance < float(proj_rescue_thresh))
            if np.any(cand_mask):
                cand_idx = np.flatnonzero(cand_mask)
                # Iron Rule #1: strictly check unmodified intent [0, T_H] clearance first.
                intent_clr, intent_dyn_clr = _evaluate_backup_clearances(
                    poses[: steps_per_phase + 1, cand_idx, :],
                    times[: steps_per_phase + 1, cand_idx],
                    footprint,
                    backup_obstacles,
                    "full",
                    dyn_speed_thresh=dyn_speed_thresh,
                    dyn_const_buffer=dyn_const_buffer,
                    dyn_conformal_q=dyn_conformal_q,
                    obs_packet_age=obs_packet_age,
                    dt_ref_star=dt_ref_star,
                    dyn_conformal_t_cap=dyn_conformal_t_cap,
                    dyn_conformal_cap=dyn_conformal_cap,
                    split_static_dynamic=split_static_dynamic,
                )
                rescue_local = (intent_clr > 0.0) & (backup_zero_clearance[cand_idx] < intent_clr - 1e-6)
                rescue_idx = cand_idx[rescue_local]
                if len(rescue_idx) > 0:
                    col_clr, col_dyn, _, _ = _projected_cbf_backup_rollout(
                        drive,
                        footprint,
                        poses[: steps_per_phase + 1, rescue_idx, :],
                        times[: steps_per_phase + 1, rescue_idx],
                        intent_end_state[rescue_idx],
                        backup_obstacles,
                        horizon=horizon,
                        steps_per_phase=steps_per_phase,
                        stop_tolerance=stop_tolerance,
                        terminal_hold=terminal_hold,
                        min_linear_command=min_linear_command,
                        wheel_coupled=wheel_coupled,
                        ackermann_kappa=ackermann_kappa,
                        vel_gain=vel_gain,
                        dyn_speed_thresh=dyn_speed_thresh,
                        dyn_const_buffer=dyn_const_buffer,
                        dyn_conformal_q=dyn_conformal_q,
                        obs_packet_age=obs_packet_age,
                        dt_ref_star=dt_ref_star,
                        dyn_conformal_t_cap=dyn_conformal_t_cap,
                        dyn_conformal_cap=dyn_conformal_cap,
                        split_static_dynamic=split_static_dynamic,
                        proj_cbf_rate=proj_cbf_rate,
                        proj_dt_bak=proj_dt_bak,
                        proj_steps=proj_steps,
                        proj_hocbf_scale=proj_hocbf_scale,
                        proj_cbf_margin=proj_cbf_margin,
                        proj_weights=proj_weights,
                        intent_clr=intent_clr[rescue_local],
                        intent_dyn_clr=(
                            None if intent_dyn_clr is None else intent_dyn_clr[rescue_local]
                        ),
                    )
                    improved = col_clr > backup_clearance[rescue_idx]
                    backup_clearance = backup_clearance.copy()
                    backup_clearance[rescue_idx] = np.where(improved, col_clr, backup_clearance[rescue_idx])
                    if split_static_dynamic and backup_dyn is not None and col_dyn is not None:
                        backup_dyn = backup_dyn.copy()
                        backup_dyn[rescue_idx] = np.where(improved, col_dyn, backup_dyn[rescue_idx])

    goal_dist = np.linalg.norm(observation.goal)
    intent_dist = np.linalg.norm(observation.goal - intent, axis=-1)
    progress = np.clip((goal_dist - intent_dist) / horizon, -1, 1)
    shape = (grid_size, grid_size)
    ch_list = [
        reachability,
        np.tanh(cbf_margin / clearance_scale),
        np.tanh(backup_clearance / clearance_scale),
        progress,
    ]
    if split_static_dynamic:
        ch_list.append(np.tanh(backup_dyn / clearance_scale))
    channels = np.stack(ch_list).reshape(-1, *shape)
    return FieldResult(
        channels,
        grid,
        feasible.reshape(shape),
        cbf_margin.reshape(shape),
        backup_clearance.reshape(shape),
        None if backup_dyn is None else backup_dyn.reshape(shape),
        None if backup_zero_clearance is None else backup_zero_clearance.reshape(shape),
    )


def static_residual_stop_margin(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    stop_tolerance: float = 0.01,
) -> float:
    """Upper bound on residual robot motion after speed reaches `stop_tolerance` under u=0."""
    tol = max(0.0, float(stop_tolerance))
    kappa_v = max(float(drive.linear_lag), 1.0 / min(float(drive.braking), float(drive.acceleration)))
    kappa_w = max(float(drive.angular_lag), 1.0 / float(drive.angular_acceleration))
    return float(tol * (kappa_v + float(footprint.circumradius) * float(drive.turn) * kappa_w))


def conformal_rate_upper_bound(
    t_max: float,
    *,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
) -> float:
    """Exact upper bound on d/dt* r_conf(t*; a*) over t* in [0, t_max]."""
    q = float(dyn_conformal_q)
    if q <= 0.0:
        return 0.0
    a = float(obs_packet_age)
    dt_ref = float(dt_ref_star)
    t_eff_max = max(0.0, float(t_max)) + a
    if dyn_conformal_t_cap is not None:
        t_cap = float(dyn_conformal_t_cap)
        if a >= t_cap:
            return 0.0
        t_eff_max = min(t_eff_max, t_cap)
    if dyn_conformal_cap is not None:
        r_cap = float(dyn_conformal_cap)
        if r_cap <= 0.0:
            return 0.0
        t_sat = 0.5 * (-dt_ref + float(np.sqrt(dt_ref * dt_ref + 8.0 * r_cap / q)))
        if a >= t_sat:
            return 0.0
        t_eff_max = min(t_eff_max, t_sat)
    return float(q * (t_eff_max + 0.5 * dt_ref))


def lipschitz_constants(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    *,
    horizon: float = 0.8,
    stop_time_est: float | None = None,
    terminal_hold: float = 0.0,
    stop_tolerance: float = 0.01,
    max_obs_speed: float = 0.0,
    max_drift: float = 0.0,
    vel_gain: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float, float]:
    """Closed-form Lipschitz constants (L_v, L_omega, L_t) from Theorem 1 & Theorem 3.4."""
    eta_v, eta_w = float(vel_gain[0]), float(vel_gain[1])
    t_h = float(horizon)
    t_stop = (
        max(
            float(drive.stop_time(np.array([1.0, 1.0]), stop_tolerance)),
            float(drive.stop_time(np.array([-1.0, 1.0]), stop_tolerance)),
        )
        if stop_time_est is None
        else float(stop_time_est)
    )
    t_end = t_h + t_stop + float(terminal_hold)
    r_star = float(footprint.circumradius)

    tau_v = float(drive.linear_lag)
    tau_w = float(drive.angular_lag)
    fv = -float(np.expm1(-t_h / tau_v))
    fw = -float(np.expm1(-t_h / tau_w))
    kappa_v = max(tau_v, 1.0 / min(float(drive.braking), float(drive.acceleration)))
    kappa_w = max(tau_w, 1.0 / float(drive.angular_acceleration))

    l_v = eta_v * (t_h - tau_v * fv + kappa_v * fv)
    m_theta = float(drive.turn) * eta_w * (t_h - tau_w * fw + kappa_w * fw)
    l_w = (t_end + r_star) * m_theta
    l_t = 1.0 + float(max_drift) + r_star * float(drive.turn) + float(max_obs_speed)
    return float(l_v), float(l_w), float(l_t)


def lipschitz_cert_margin(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    *,
    grid_size: int = 11,
    horizon: float = 0.8,
    stop_time_est: float | None = None,
    terminal_hold: float = 0.0,
    stop_tolerance: float = 0.01,
    dt_sub: float = 0.05,
    max_obs_speed: float = 0.0,
    max_drift: float = 0.0,
    vel_gain: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float]:
    """Return (tier1_grid_eps, tier2_single_rollout_eps) from Theorem 3.4 Eqs. (3.9)-(3.10)."""
    if grid_size < 2 or dt_sub < 0:
        raise ValueError("Require grid_size >= 2 and nonnegative dt_sub")
    l_v, l_w, l_t = lipschitz_constants(
        drive,
        footprint,
        horizon=horizon,
        stop_time_est=stop_time_est,
        terminal_hold=terminal_hold,
        stop_tolerance=stop_tolerance,
        max_obs_speed=max_obs_speed,
        max_drift=max_drift,
        vel_gain=vel_gain,
    )
    h_g = 2.0 / (int(grid_size) - 1)
    tier2_eps = 0.5 * l_t * float(dt_sub)
    tier1_eps = 0.5 * h_g * (l_v + l_w) + tier2_eps
    return float(tier1_eps), float(tier2_eps)


def static_delayed_stop_distance(
    drive: DimensionlessDrive,
    v0: float,
    delay_star: float,
    *,
    queue_cmd: float = 1.0,
    max_drift: float = 0.0,
    footprint: PolygonFootprint | None = None,
    dt_sub: float = 0.0,
) -> tuple[float, float, float]:
    """Exact straight-line delayed braking distance (corrected Eq. 5.2a).

    Propagates the saturated first-order linear actuator ODE under `queue_cmd`
    (default +1.0 for worst-case unknown queue) across `delay_star`, yielding the
    exact activation displacement `x_queue` and activation speed `v_act`, then adds
    the exact analytical zero-command stopping distance `d_stop(v_act)`.
    Optional cumulative drift and inter-sample margin are added conservatively.
    Returns (total_stop_distance, x_queue, v_act).
    """
    v_init = float(v0)
    if v_init < 0.0 or v_init > 1.0 + 1e-12:
        raise ValueError(f"Expected initial forward normalized speed v0 in [0, 1], got {v0}")
    tau_d = max(0.0, float(delay_star))
    cmd = float(np.clip(queue_cmd, -1.0, 1.0))
    if tau_d > 0.0:
        v_end, x_q = _actuator_step(
            np.array([v_init], dtype=float),
            np.array([cmd], dtype=float),
            np.array([float(drive.linear_lag)], dtype=float),
            np.array([float(drive.acceleration)], dtype=float),
            np.array([float(drive.braking)], dtype=float),
            np.array([tau_d], dtype=float),
        )
        v_act = float(v_end[0])
        x_queue = float(x_q[0])
    else:
        v_act = v_init
        x_queue = 0.0
    v_pos = max(0.0, v_act)
    brk = float(drive.braking)
    tau_v = float(drive.linear_lag)
    v_tr = brk * tau_v
    if v_pos <= v_tr:
        d_stop = tau_v * v_pos
    else:
        d_stop = (v_pos * v_pos + v_tr * v_tr) / (2.0 * brk)
    total = max(0.0, x_queue) + d_stop
    drift = max(0.0, float(max_drift))
    if drift > 0.0:
        t_brk_eff = float(drive.stop_time(np.array([v_pos, 0.0]), 1e-4)) if v_pos > 1e-4 else 0.0
        total += drift * (tau_d + t_brk_eff)
    if float(dt_sub) > 0.0:
        r_star = float(footprint.circumradius) if footprint is not None else 0.0
        l_t = 1.0 + drift + r_star * float(drive.turn)
        total += 0.5 * l_t * float(dt_sub)
    return float(total), float(x_queue), float(v_act)


def backup_clearance_single(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    action: np.ndarray,
    *,
    horizon: float = 0.8,
    steps_per_phase: int = 12,
    stop_tolerance: float = 0.01,
    terminal_hold: float = 0.5,
    backup_model: str = "full",
    max_drift: float = 0.0,
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    vel_gain: tuple[float, float] = (1.0, 1.0),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    proj_cbf_rate: float | str = "hocbf",
    proj_dt_bak: float = 0.125,
    proj_steps: int = 6,
    proj_hocbf_scale: float = 0.80,
    proj_cbf_margin: float = 0.05,
    proj_weights: tuple[float, float] = (1.0, 0.25),
) -> tuple[float, float, float]:
    """Evaluate exact 1-command backup clearance for Tier-2 certification Eq. (3.10).

    Supports both zero-command braking ("full") and collaborative HOCBF-projected backup
    ("projected_cbf"), returning (backup_clearance, max_dt_sub, stop_time).
    """
    gain = np.asarray(vel_gain, dtype=float)
    cmd = np.clip(np.asarray(action, dtype=float).reshape(1, 2), -1.0, 1.0)
    eff_cmd = cmd * gain if not np.allclose(gain, 1.0) else cmd
    poses, times, _, intent_end_state = _backup_trajectory(
        drive,
        observation.velocity,
        eff_cmd,
        horizon,
        steps_per_phase,
        stop_tolerance,
        terminal_hold=terminal_hold,
        return_intent_state=True,
    )
    eval_model = "full" if backup_model == "projected_cbf" else backup_model
    clr_arr, _ = _evaluate_backup_clearances(
        poses,
        times,
        footprint,
        observation,
        eval_model,
        max_drift=max_drift,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
        split_static_dynamic=False,
    )
    best_clr = float(clr_arr[0])
    dt_diffs = np.diff(times[:, 0])
    max_dt_sub = float(np.max(dt_diffs)) if len(dt_diffs) else 0.0
    t_total = float(times[-1, 0])
    if backup_model == "projected_cbf" and len(observation.points) > 0:
        intent_clr, _ = _evaluate_backup_clearances(
            poses[: steps_per_phase + 1],
            times[: steps_per_phase + 1],
            footprint,
            observation,
            "full",
            max_drift=max_drift,
            dyn_speed_thresh=dyn_speed_thresh,
            dyn_const_buffer=dyn_const_buffer,
            dyn_conformal_q=dyn_conformal_q,
            obs_packet_age=obs_packet_age,
            dt_ref_star=dt_ref_star,
            dyn_conformal_t_cap=dyn_conformal_t_cap,
            dyn_conformal_cap=dyn_conformal_cap,
            split_static_dynamic=False,
        )
        if float(intent_clr[0]) > 0.0 and best_clr < float(intent_clr[0]) - 1e-6:
            col_clr, _, max_dt_col, t_tot_col = _projected_cbf_backup_rollout(
                drive,
                footprint,
                poses[: steps_per_phase + 1],
                times[: steps_per_phase + 1],
                intent_end_state,
                observation,
                horizon=horizon,
                steps_per_phase=steps_per_phase,
                stop_tolerance=stop_tolerance,
                terminal_hold=terminal_hold,
                min_linear_command=min_linear_command,
                wheel_coupled=wheel_coupled,
                ackermann_kappa=ackermann_kappa,
                vel_gain=vel_gain,
                dyn_speed_thresh=dyn_speed_thresh,
                dyn_const_buffer=dyn_const_buffer,
                dyn_conformal_q=dyn_conformal_q,
                obs_packet_age=obs_packet_age,
                dt_ref_star=dt_ref_star,
                dyn_conformal_t_cap=dyn_conformal_t_cap,
                dyn_conformal_cap=dyn_conformal_cap,
                split_static_dynamic=False,
                proj_cbf_rate=proj_cbf_rate,
                proj_dt_bak=proj_dt_bak,
                proj_steps=proj_steps,
                proj_hocbf_scale=proj_hocbf_scale,
                proj_cbf_margin=proj_cbf_margin,
                proj_weights=proj_weights,
                max_drift=max_drift,
                intent_clr=intent_clr,
            )
            if float(col_clr[0]) > best_clr:
                best_clr = float(col_clr[0])
                max_dt_sub = max_dt_col
                t_total = t_tot_col

    stop_t = max(0.0, t_total - float(horizon) - float(terminal_hold))
    return best_clr, max_dt_sub, stop_t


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


def _backup_trajectory(
    drive, velocity, commands, horizon, steps, tolerance, terminal_hold=0, return_intent_state=False
):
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
    if return_intent_state:
        return poses, times, intent[-1, :, :2], intent[-1]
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

