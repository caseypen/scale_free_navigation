"""Numerical equivalence checks for optional streaming rectangle operations."""

import os
import shutil

import numpy as np
import pytest
from shapely.geometry import box

from scale_free_nav import (
    DimensionlessDrive,
    Observation,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    native,
    viability_field,
)


@pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="optional C++17 compiler"
)
def test_native_sweep_and_dynamics_match_reference():
    rng = np.random.default_rng(987)
    cases = []
    for i in range(24):
        drive = DimensionlessDrive(
            rng.uniform(0.3, 3.6),
            *rng.uniform(0.65, 4.2, 2),
            rng.uniform(1.5, 7.5),
            *rng.uniform(0.035, 0.45, 2),
        )
        fp = PolygonFootprint(box(-0.56, -0.31, 0.44, 0.22))
        vmin = (0.0, -1.0, -0.25)[i % 3]
        n = 1 + i * 2
        vel = rng.uniform(-1.0, 1.0, size=(n, 2))
        vel[::2] = 0.0
        if i % 4 == 1:
            vel[:] = 0.0
        acc = None if i % 4 < 2 else rng.uniform(0.0, 0.1, n)
        tube = None if i % 4 < 2 else rng.uniform(0.0, 0.01, n)
        obs = Observation(
            rng.uniform(-3.0, 3.0, size=(n, 2)),
            rng.uniform(-0.9, 0.9, 2),
            [3.0, 0.7],
            vel,
            0.03,
            acc,
            tube,
        )
        h = (3, 8, 12, 9)[i % 4]
        cfg = ScaleFreeMPPIConfig(
            horizon=h, n_samples=24, n_iters=1, adaptive_brake=i % 2 == 0
        )
        u = rng.uniform([vmin, -1.0], 1.0, size=(24, h, 2))
        dt = rng.uniform(0.05, 0.44, h)
        cases.append((drive, fp, obs, vmin, cfg, u, dt))

    def run(i, case):
        drive, fp, obs, vmin, cfg, u, dt = case
        ctrl = ScaleFreeModalMPPI(cfg, seed=19)
        field = viability_field(
            drive,
            fp,
            obs,
            steps_per_phase=12,
            terminal_hold=0.5,
            backup_model="static" if i % 3 == 1 else "full",
            min_linear_command=vmin,
        )
        scores = ctrl._evaluate_batch(
            drive,
            fp,
            obs,
            obs.points,
            obs.obstacle_velocity,
            u,
            np.zeros(2),
            vmin,
            seg_dt=dt,
            obs_accel=obs.obstacle_accel,
            obs_tube=obs.obstacle_tube,
        )
        solved = ctrl.solve(
            drive,
            fp,
            obs,
            prev_u=np.zeros(2),
            min_linear_command=vmin,
            dt_sim_star=float(dt[0]),
        )
        return [
            field.channels,
            field.backup_clearance,
            scores["clear"],
            scores["end_state"],
            scores["min_clr"],
            scores["cost"],
            solved["action"],
        ]

    native.disable()
    baseline = [run(i, c) for i, c in enumerate(cases)]
    try:
        native.enable()
        for i, case in enumerate(cases):
            for old, new in zip(baseline[i], run(i, case)):
                np.testing.assert_allclose(
                    new, old, rtol=1e-10, atol=1e-10, err_msg=f"mismatch at case {i}"
                )
    finally:
        native.disable()


def test_only_float_roundoff_is_treated_as_rectangular():
    eps = np.finfo(float).eps

    def fp(delta):
        return PolygonFootprint(
            [[-0.5, -0.3], [0.5, -0.3 - delta], [0.5, 0.3], [-0.5, 0.3]]
        )

    assert fp(eps).axis_aligned_box is not None
    assert fp(1.0e-9).axis_aligned_box is None
    assert (
        PolygonFootprint([[-0.5, 0], [0, -0.5], [0.5, 0], [0, 0.5]]).axis_aligned_box
        is None
    )
    pts = np.random.default_rng(98).normal(size=(1000, 2))
    reference = fp(eps).signed_distance(pts)
    try:
        native.configure("rectangle")
        np.testing.assert_allclose(
            fp(eps).signed_distance(pts), reference, atol=1e-14, rtol=1e-14
        )
    finally:
        native.disable()
