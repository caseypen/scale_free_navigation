"""Core tests for Buckingham-Pi dynamics, exact SDF, DCSVF, far_polar_map, and 100x invariance."""

import numpy as np
from shapely.geometry import Point, box

from scale_free_nav import (
    DriveParameters,
    Observation,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    far_polar_map,
    viability_field,
)


def _scaled_pair():
    macro = DriveParameters(0.60, 0.90, 1.80, 1.50, 1.50, 3.00, 0.20, 0.15)
    # 100x smaller length, 450x slower speed, identical dimensionless Pi groups!
    t0_micro = 0.006 / 0.002  # 3.0 s
    pi = macro.dimensionless()
    omega_micro = pi.turn / t0_micro
    micro = DriveParameters(
        0.006,
        0.002,
        omega_micro,
        pi.acceleration * 0.002 / t0_micro,
        pi.braking * 0.002 / t0_micro,
        pi.angular_acceleration * omega_micro / t0_micro,
        pi.linear_lag * t0_micro,
        pi.angular_lag * t0_micro,
    )
    return macro, micro


def test_exact_rect_cover_sdf_matches_shapely():
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1.5, 1.5, size=(64, 2))
    fast_d = fp.signed_distance(pts)
    shapely_d = np.array(
        [
            -fp._region.exterior.distance(Point(p)) if fp._region.contains(Point(p)) else fp._region.distance(Point(p))
            for p in pts
        ]
    )
    assert np.allclose(fast_d, shapely_d, atol=1e-12)


def test_exact_100x_buckingham_pi_invariance_dcsvf_polar_and_mppi():
    macro, micro = _scaled_pair()
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))

    pts_norm = np.array([[1.8, 0.25], [2.4, -0.6], [4.5, 1.2], [-1.5, 0.8]])
    vel_norm = np.array([[-0.3, 0.1], [0.0, 0.4], [-0.2, -0.2], [0.1, 0.0]])
    goal_norm = np.array([5.0, 0.3])

    obs_M = Observation.from_physical(
        macro,
        pts_norm * macro.length,
        [0.4 * macro.v_max, -0.2 * macro.omega_max],
        goal_norm * macro.length,
        obstacle_velocity=vel_norm * macro.v_max,
        safety_clearance=0.05 * macro.length,
    )
    obs_m = Observation.from_physical(
        micro,
        pts_norm * micro.length,
        [0.4 * micro.v_max, -0.2 * micro.omega_max],
        goal_norm * micro.length,
        obstacle_velocity=vel_norm * micro.v_max,
        safety_clearance=0.05 * micro.length,
    )

    f_M = viability_field(macro.dimensionless(), fp, obs_M, steps_per_phase=12, terminal_hold=0.5)
    f_m = viability_field(micro.dimensionless(), fp, obs_m, steps_per_phase=12, terminal_hold=0.5)
    assert np.max(np.abs(f_M.channels - f_m.channels)) < 1e-12

    p_M = far_polar_map(obs_M, n_bins=64, max_range=12.0)
    p_m = far_polar_map(obs_m, n_bins=64, max_range=12.0)
    assert p_M.shape == (4, 64)
    assert np.max(np.abs(p_M - p_m)) < 1e-6

    cfg = ScaleFreeMPPIConfig(horizon=8, n_samples=32, n_iters=1)
    u_M = ScaleFreeModalMPPI(cfg, seed=11).solve(macro.dimensionless(), fp, obs_M)["action"]
    u_m = ScaleFreeModalMPPI(cfg, seed=11).solve(micro.dimensionless(), fp, obs_m)["action"]
    assert np.max(np.abs(u_M - u_m)) < 1e-12
