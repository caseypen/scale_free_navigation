"""Tests for DCSVFFlowPolicy v4, FlowMPPIController (H=8->12), DWA baselines, and synthetic Hard-DR."""

from pathlib import Path

import numpy as np
from shapely.geometry import box

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    DCSVFFlowPolicy,
    DriveParameters,
    FixedScalePhysicalMPPI,
    FlowMPPIController,
    Observation,
    PhysicalDWA,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    far_polar_map,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv


def test_pretrained_v4_checkpoint_loads_and_matches_architecture():
    assert DEFAULT_CHECKPOINT.is_file()
    pol = DCSVFFlowPolicy.load(DEFAULT_CHECKPOINT, device="cpu")
    assert pol.use_far_polar is True
    assert pol.use_film is True
    assert pol.polar_bins == 64
    assert sum(p.numel() for p in pol.parameters()) == 1_482_056


def test_v4_dual_horizon_controller_h8_to_h12_warmstart():
    pol = DCSVFFlowPolicy.load(DEFAULT_CHECKPOINT, device="cpu")
    ctrl = FlowMPPIController(
        pol,
        mppi_config=ScaleFreeMPPIConfig(horizon=12, n_samples=32, n_iters=1),
        use_system2=True,
        k_proposals=8,
        n_ode_steps=4,
        seed=5,
    )
    phys = DriveParameters(0.42, 2.0, 1.57, 10.0, 10.0, 20.0, 0.015, 0.015)
    d_model = phys.dimensionless()
    fp = PolygonFootprint(box(-0.5, -0.39, 0.5, 0.39))
    nav = Observation(
        points=np.array([[1.6, 0.15], [2.2, -0.4], [3.5, 0.0]]),
        velocity=np.array([0.4, 0.0]),
        goal=np.array([5.0, 0.0]),
        obstacle_velocity=np.array([[-0.5, 0.2], [0.0, 0.3], [0.0, 0.0]]),
        safety_clearance=0.05,
    )
    field = viability_field(d_model, fp, nav, steps_per_phase=12, terminal_hold=0.5, min_linear_command=-0.25)
    obs = {
        "field": field.channels.astype(np.float32),
        "polar": far_polar_map(nav, n_bins=64, max_range=12.0),
        "aux": np.zeros(15, dtype=np.float32),
    }
    u, used_s2 = ctrl.act(obs, d_model, fp, nav, min_linear_command=-0.25, force_s2=True)
    assert u.shape == (2,)
    assert -0.25 - 1e-6 <= u[0] <= 1.0 + 1e-6
    assert -1.0 - 1e-6 <= u[1] <= 1.0 + 1e-6
    assert used_s2 is True


def test_dwa_and_fixed_mppi_baselines():
    phys = DriveParameters(0.60, 0.90, 1.80, 1.50, 1.50, 3.00, 0.20, 0.15)
    nav = Observation(
        points=np.array([[2.0, 0.4], [3.0, -0.5]]),
        velocity=np.array([0.2, 0.0]),
        goal=np.array([4.0, 0.0]),
        obstacle_velocity=np.zeros((2, 2)),
        safety_clearance=0.05,
    )
    u_dwa = PhysicalDWA(fixed_reference=False).act(phys, 0.5, nav)
    u_fixed = FixedScalePhysicalMPPI(n_samples=16, n_iters=1, seed=3).act(phys, nav)
    assert np.all(np.isfinite(u_dwa)) and u_dwa.shape == (2,)
    assert np.all(np.isfinite(u_fixed)) and u_fixed.shape == (2,)


def test_synthetic_hard_dr_env_runs_without_barn_download():
    env = OfficialBarnDynaEnv(
        barn_root=None,
        encoding="v2",
        split="val",
        barn_prob=0.0,
        crossing_prob=1.0,
        shape_dr=False,
        hard_dr=True,
        include_polar=True,
        seed=7,
    )
    obs, _ = env.reset(seed=11)
    assert obs["field"].shape == (4, 11, 11)
    assert obs["polar"].shape == (4, 64)
    assert obs["aux"].shape == (15,)
    for _ in range(5):
        obs, reward, term, trunc, info = env.step(np.array([0.3, 0.0], dtype=np.float32))
        assert np.isfinite(reward)
        if term or trunc:
            break
