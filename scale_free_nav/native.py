"""Optional one-thread CPU acceleration for rectangles on Linux.

An explicit enable() builds the bundled C++17 kernels with the local compiler.
The normal API does not compile, download or load binaries on import.
"""

import ctypes
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_SOURCE = Path(__file__).with_name("rect_kernels.cpp")
_FLAGS = (
    "-std=c++17",
    "-fPIC",
    "-shared",
    "-O3",
    "-fno-math-errno",
    "-ffp-contract=off",
)
_library = None
_backend = "reference"
BACKENDS = ("reference", "rectangle", "compiled")


@lru_cache(maxsize=1)
def _build():
    """Compile in a private temporary directory and load in the current process."""
    with TemporaryDirectory(prefix="sfn_build_") as temp:
        path = Path(temp) / "rect.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), *_FLAGS, str(_SOURCE), "-o", str(path)],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    size = ctypes.c_size_t
    lib.sfn_field.restype = None
    lib.sfn_field.argtypes = [array] * 5 + [size] * 3 + [array, ctypes.c_void_p]
    lib.sfn_rollout.restype = None
    lib.sfn_rollout.argtypes = [array] * 9 + [size] * 6 + [ctypes.c_int, ctypes.c_void_p, array]
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.sfn_astar.restype = ctypes.c_int
    lib.sfn_astar.argtypes = [
        u8,
        array,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32,
        ctypes.c_int,
        array,
    ]
    lib.sfn_proj_backup.restype = None
    lib.sfn_proj_backup.argtypes = [
        array,            # rect (2, 2)
        array,            # drive (6,)
        array,            # intent_end (R, 5)
        array,            # intent_clr (R,)
        ctypes.c_void_p,  # intent_dyn_clr (R,) or NULL
        array,            # rays (M, 6)
        array,            # conf_params (6,)
        array,            # proj_params (15,)
        size,             # R
        size,             # M
        size,             # proj_steps
        size,             # steps_per_phase
        array,            # out_clr (R,)
        ctypes.c_void_p,  # out_dyn (R,) or NULL
        array,            # out_meta (R, 2)
    ]
    return lib


def configure(backend):
    """Choose the process-wide backend before starting the controller."""
    global _library, _backend
    if backend not in BACKENDS:
        raise ValueError(backend)
    _library = _build() if backend == "compiled" else None
    _backend = backend


def rectified():
    return _backend != "reference"


def enable():
    configure("compiled")


def disable():
    configure("reference")


def active():
    return _library is not None


def _checked(x, shape):
    arr = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if arr.shape != shape:
        raise ValueError(f"Expected {shape}, got {arr.shape}")
    return arr


def field(
    poses,
    times,
    fp,
    obs,
    static,
    *,
    is_dyn=None,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
    split_static_dynamic: bool = False,
):
    steps, n = times.shape
    m = len(obs.points)
    rays = np.empty((m, 6), dtype=np.float64)
    rays[:, :2] = obs.points
    rays[:, 2:4] = 0.0 if static else obs.obstacle_velocity
    rays[:, 4] = obs.safety_clearance
    if static or is_dyn is None:
        rays[:, 5] = 0.0
    else:
        rays[:, 5] = np.asarray(is_dyn, dtype=np.float64)
    conf_params = np.array(
        [
            float(dyn_const_buffer),
            float(dyn_conformal_q),
            float(obs_packet_age),
            float(dt_ref_star),
            0.0 if dyn_conformal_t_cap is None else float(dyn_conformal_t_cap),
            0.0 if dyn_conformal_cap is None else float(dyn_conformal_cap),
        ],
        dtype=np.float64,
    )
    out = np.empty(n, dtype=np.float64)
    out_dyn = np.empty(n, dtype=np.float64) if split_static_dynamic else None
    _library.sfn_field(
        _checked(poses, (steps, n, 3)),
        _checked(times, (steps, n)),
        _checked(fp.axis_aligned_box, (2, 2)),
        rays,
        conf_params,
        steps,
        n,
        m,
        out,
        None if out_dyn is None else out_dyn.ctypes.data,
    )
    if split_static_dynamic:
        return out, out_dyn
    return out


def rollout(
    controller,
    drive,
    fp,
    obs,
    controls,
    pts,
    vels,
    speeds,
    is_dyn,
    schedule,
    obs_accel,
    obs_tube,
    min_v,
    *,
    proj_cfg=None,
):
    """Evaluate the reference timing, backup branches and uncertainty on a rectangle."""
    n, h, _ = controls.shape
    m = len(pts)
    cfg = controller.cfg
    ctrl_buf = np.require(controls, dtype=np.float64, requirements=["C", "A", "W"]).copy()
    if not np.all(np.abs(ctrl_buf) <= 1) or not np.all(
        np.isfinite(schedule) & (schedule >= 0)
    ):
        raise ValueError("Invalid command or time grid")
    if schedule.shape != (h,):
        raise ValueError("Expected one duration per horizon step")
    dyn = bool(np.any(is_dyn))
    seg_steps = np.maximum(cfg.substeps, np.ceil(schedule / 0.14).astype(int))
    t_brk, n_brk = controller._brake_horizon(drive)
    horizon_steps = int(seg_steps.sum())
    steps = horizon_steps + n_brk
    timing = np.zeros((steps, 4))
    timing[:horizon_steps, 0] = np.repeat(schedule / seg_steps, seg_steps)
    timing[:horizon_steps, 2] = np.repeat(np.arange(h), seg_steps)
    timing[np.cumsum(seg_steps) - 1, 3] = 1.0
    timing[horizon_steps:, 2] = -1
    timing[horizon_steps:, 0] = t_brk / n_brk
    times = np.cumsum(timing[:, 0])
    timing[:, 1] = times
    rays = np.empty((steps, m, 3))
    rays[:, :, :2] = pts + times[:, None, None] * vels
    rays[:, :, 2] = controller._dynamic_ray_inflation(
        speeds, is_dyn, times[:, None], obs_accel=obs_accel, obs_tube=obs_tube
    )
    velocity = np.column_stack((vels, is_dyn))
    backups = [[0.0, 0.0]]
    if dyn:
        backups.extend([[0.85, 1.0], [0.85, -1.0]])
        if min_v < -0.05:
            backups.append([min_v, 0.0])
    params = [
        float(obs.safety_clearance) + cfg.ray_margin + cfg.static_extra_buffer,
        cfg.clr_band,
        0.5 / max(drive.braking, 0.35),
        cfg.dyn_soft_band,
        cfg.dyn_br3_band,
    ]
    pi = (
        drive.turn,
        drive.acceleration,
        drive.braking,
        drive.angular_acceleration,
        drive.linear_lag,
        drive.angular_lag,
    )
    proj_arr = None if proj_cfg is None else _checked(proj_cfg, (8,))
    out = np.empty((n, 11))
    _library.sfn_rollout(
        _checked(fp.axis_aligned_box, (2, 2)),
        _checked(pi, (6,)),
        _checked(obs.velocity, (2,)),
        _checked(params, (5,)),
        ctrl_buf,
        timing,
        rays,
        _checked(velocity, (m, 3)),
        _checked(backups, (len(backups), 2)),
        n,
        h,
        steps,
        horizon_steps,
        m,
        len(backups),
        int(dyn),
        None if proj_arr is None else proj_arr.ctypes.data,
        out,
    )
    return out[:, :5], out[:, 5:7], out[:, 7], out[:, 8], out[:, 9], out[:, 10], ctrl_buf


def astar(blocked, cell_cost, start, goal):
    """Compiled 8-connected A* on a (G, G) grid."""
    G = int(blocked.shape[0])
    blk = np.require(blocked, dtype=np.uint8, requirements=["C", "A"])
    cost = np.require(cell_cost, dtype=np.float64, requirements=["C", "A"])
    out_path = np.empty((G * G, 2), dtype=np.int32)
    out_cost = np.empty((1,), dtype=np.float64)
    n = int(
        _library.sfn_astar(
            blk,
            cost,
            G,
            int(start[0]),
            int(start[1]),
            int(goal[0]),
            int(goal[1]),
            out_path,
            G * G,
            out_cost,
        )
    )
    if n <= 0:
        return None, float("inf")
    return [(int(out_path[i, 0]), int(out_path[i, 1])) for i in range(n)], float(out_cost[0])


def proj_backup(
    drive,
    fp,
    intent_end,
    intent_clr,
    obs,
    *,
    intent_dyn_clr=None,
    is_dyn=None,
    horizon: float = 0.8,
    steps_per_phase: int = 12,
    stop_tolerance: float = 0.01,
    terminal_hold: float = 0.5,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    vel_gain: tuple[float, float] = (1.0, 1.0),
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
):
    """Compiled C++17 collaborative HOCBF-projected backup rollout for rectangular footprints."""
    r_n = int(len(intent_end))
    m_n = int(len(obs.points))
    rays = np.empty((m_n, 6), dtype=np.float64)
    if m_n > 0:
        rays[:, :2] = obs.points
        rays[:, 2:4] = obs.obstacle_velocity
        rays[:, 4] = obs.safety_clearance
        rays[:, 5] = 0.0 if is_dyn is None else np.asarray(is_dyn, dtype=np.float64)
    pi = np.array(
        [
            drive.turn,
            drive.acceleration,
            drive.braking,
            drive.angular_acceleration,
            drive.linear_lag,
            drive.angular_lag,
        ],
        dtype=np.float64,
    )
    conf_params = np.array(
        [
            float(dyn_const_buffer),
            float(dyn_conformal_q),
            float(obs_packet_age),
            float(dt_ref_star),
            0.0 if dyn_conformal_t_cap is None else float(dyn_conformal_t_cap),
            0.0 if dyn_conformal_cap is None else float(dyn_conformal_cap),
        ],
        dtype=np.float64,
    )
    proj_params = np.array(
        [
            float(horizon),
            float(proj_dt_bak),
            float(stop_tolerance),
            float(terminal_hold),
            float(min_linear_command),
            1.0 if wheel_coupled else 0.0,
            -1.0 if ackermann_kappa is None else float(ackermann_kappa),
            float(vel_gain[0]),
            float(vel_gain[1]),
            -1.0 if proj_cbf_rate == "hocbf" else float(proj_cbf_rate),
            float(proj_hocbf_scale),
            float(proj_cbf_margin),
            float(proj_weights[0]),
            float(proj_weights[1]),
            float(fp.circumradius),
        ],
        dtype=np.float64,
    )
    i_end = _checked(intent_end, (r_n, 5))
    i_clr = _checked(intent_clr, (r_n,))
    i_dyn = None if (not split_static_dynamic or intent_dyn_clr is None) else _checked(intent_dyn_clr, (r_n,))
    out_clr = np.empty(r_n, dtype=np.float64)
    out_dyn = np.empty(r_n, dtype=np.float64) if split_static_dynamic else None
    out_meta = np.empty((r_n, 2), dtype=np.float64)
    _library.sfn_proj_backup(
        _checked(fp.axis_aligned_box, (2, 2)),
        pi,
        i_end,
        i_clr,
        None if i_dyn is None else i_dyn.ctypes.data,
        rays,
        conf_params,
        proj_params,
        r_n,
        m_n,
        int(proj_steps),
        int(steps_per_phase),
        out_clr,
        None if out_dyn is None else out_dyn.ctypes.data,
        out_meta,
    )
    return out_clr, out_dyn, out_meta
