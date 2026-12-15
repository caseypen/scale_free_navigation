"""Unit tests for C++ A*, LocalGeodesicGuidance, UnifiedDCSVFPolicy, and hard safety gating."""

from pathlib import Path
import numpy as np
import torch
from shapely.geometry import box

from scale_free_nav import (
    DCSVFFlowPolicy,
    DimensionlessDrive,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    native,
)
from scale_free_nav.representation import viability_field
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.vor_network import (
    TemporalVoRHead,
    UnifiedDCSVFPolicy,
    UnifiedScaleFreeController,
)


def test_cpp_astar_exact_match():
    native.configure("compiled")
    try:
        rng = np.random.default_rng(123)
        for G in (25, 39):
            blocked = rng.random((G, G)) < 0.25
            blocked[4, 4] = False
            blocked[G - 5, G - 4] = False
            cost = np.where(rng.random((G, G)) < 0.5, 1.0, 1.9)
            _, c_py = LocalGeodesicGuidance._astar(blocked, cost, (4, 4), (G - 5, G - 4))
            _, c_c = native.astar(blocked, cost, (4, 4), (G - 5, G - 4))
            assert abs(c_py - c_c) < 1e-11
    finally:
        native.configure("reference")


def test_guidance_avoids_occluded_wall_and_fast_path_when_clear():
    g = LocalGeodesicGuidance()
    # Open space: line of sight clear -> occluded=False
    nav_open = Observation(
        points=np.array([[5.0, 2.0], [5.0, -2.0]]),
        velocity=np.array([0.5, 0.0]),
        goal=np.array([3.5, 0.0]),
        obstacle_velocity=np.zeros((2, 2)),
        safety_clearance=0.075,
    )
    res_open = g.update(nav_open, turn_rate=1.2, aspect=0.4, dt_star=0.15)
    assert not res_open.occluded
    np.testing.assert_allclose(res_open.guide_goal, nav_open.goal)

    # Inner corner wall blocking diagonal straight line to goal (3.0, 2.5)
    g.reset()
    wall_y = np.linspace(0.7, 3.2, 16)
    wall_pts = np.column_stack((np.full_like(wall_y, 1.2), wall_y))
    nav_occ = Observation(
        points=wall_pts,
        velocity=np.array([0.5, 0.0]),
        goal=np.array([3.0, 2.5]),
        obstacle_velocity=np.zeros_like(wall_pts),
        safety_clearance=0.075,
    )
    res_occ = g.update(nav_occ, turn_rate=1.2, aspect=0.4, dt_star=0.15)
    assert res_occ.occluded
    assert res_occ.valid_mask[0]
    # Subgoal should route around the wall rather than straight through x=1.2, y=1.5
    assert res_occ.guide_goal[1] < 1.2


def test_unified_policy_cache_and_roundtrip(tmp_path: Path):
    bb = DCSVFFlowPolicy(
        encoding="v2",
        horizon=8,
        cond_dim=192,
        hidden_dim=256,
        n_blocks=4,
        policy_type="unimodal_bc",
        use_far_polar=True,
        use_film=True,
        context_route="field",
    ).eval()
    head = TemporalVoRHead(cond_dim=192, proj_dim=32, hidden_dim=64, memory_mode="gru").eval()
    uni = UnifiedDCSVFPolicy(bb, head).eval()

    sp = torch.randn(1, 4, 11, 11)
    aux = torch.randn(1, 15)
    with torch.no_grad():
        e_ref = bb.encode(sp, aux, None)
        e_fast = uni.fast_encode(sp, aux, torch.randn(1, 4, 64))
    assert float((e_ref - e_fast).abs().max().item()) < 1e-6

    save_p = tmp_path / "uni.pt"
    uni.save(save_p)
    loaded = UnifiedDCSVFPolicy.load(save_p)
    with torch.no_grad():
        e_load = loaded.fast_encode(sp, aux, None)
    assert float((e_ref - e_load).abs().max().item()) < 1e-6


def test_hard_physics_safety_veto_cannot_be_overridden():
    bb = DCSVFFlowPolicy(
        encoding="v2",
        horizon=8,
        cond_dim=192,
        hidden_dim=256,
        n_blocks=4,
        policy_type="unimodal_bc",
        use_far_polar=True,
        use_film=True,
        context_route="field",
    ).eval()
    head = TemporalVoRHead(cond_dim=192, proj_dim=32, hidden_dim=64, memory_mode="gru").eval()
    # Set huge threshold so VoR head NEVER triggers on its own
    uni = UnifiedDCSVFPolicy(bb, head, vor_threshold=1e9).eval()
    ctrl = UnifiedScaleFreeController(
        uni, mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=24, n_iters=1), seed=3
    )
    drive = DimensionlessDrive(1.2, 1.5, 1.2, 3.0, 0.2, 0.15)
    fp = PolygonFootprint(box(-0.5, -0.2, 0.5, 0.2))
    # Wall directly 0.58L in front while moving forward at 0.9V -> physics screen MUST trigger S2!
    pts = np.array([[0.58, y] for y in np.linspace(-0.5, 0.5, 11)])
    nav = Observation(
        points=pts,
        velocity=np.array([0.9, 0.0]),
        goal=np.array([3.0, 0.0]),
        obstacle_velocity=np.zeros_like(pts),
        safety_clearance=0.075,
    )
    fld = viability_field(drive, fp, nav, steps_per_phase=12, terminal_hold=0.5, min_linear_command=0.0)
    obs = {"field": fld.channels.astype(np.float32), "aux": np.zeros(15, dtype=np.float32)}
    _, used_s2 = ctrl.act(
        obs, drive, fp, nav, aspect=0.4, min_linear_command=0.0, prev_u=np.array([0.9, 0.0]), dt_star=0.14
    )
    assert used_s2 is True
    assert ctrl.physics_triggers == 1
