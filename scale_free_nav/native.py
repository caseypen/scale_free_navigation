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
    lib.sfn_field.argtypes = [array] * 4 + [size] * 3 + [array]
    lib.sfn_rollout.restype = None
    lib.sfn_rollout.argtypes = [array] * 9 + [size] * 6 + [ctypes.c_int, array]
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


def field(poses, times, fp, obs, static):
    steps, n = times.shape
    m = len(obs.points)
    rays = np.empty((m, 5))
    rays[:, :2] = obs.points
    rays[:, 2:4] = 0.0 if static else obs.obstacle_velocity
    rays[:, 4] = obs.safety_clearance
    out = np.empty(n)
    _library.sfn_field(
        _checked(poses, (steps, n, 3)),
        _checked(times, (steps, n)),
        _checked(fp.axis_aligned_box, (2, 2)),
        rays,
        steps,
        n,
        m,
        out,
    )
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
):
    """Evaluate the reference timing, backup branches and uncertainty on a rectangle."""
    n, h, _ = controls.shape
    m = len(pts)
    cfg = controller.cfg
    if not np.all(np.abs(controls) <= 1) or not np.all(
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
        float(obs.safety_clearance) + cfg.ray_margin,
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
    out = np.empty((n, 10))
    _library.sfn_rollout(
        _checked(fp.axis_aligned_box, (2, 2)),
        _checked(pi, (6,)),
        _checked(obs.velocity, (2,)),
        _checked(params, (5,)),
        _checked(controls, (n, h, 2)),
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
        out,
    )
    return out[:, :5], out[:, 5:7], out[:, 7], out[:, 8], out[:, 9]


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
