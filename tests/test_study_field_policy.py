"""Unit checks for data-free viability-field scalarization and backup gating."""

import numpy as np

from scale_free_nav import Observation
from scale_free_nav.study.field_policy import accepts, field_action


def test_field_action_respects_min_linear_command_and_backup_margin():
    # 11x11 grid: v varies along axis 0 from -1 to 1, w varies along axis 1.
    channels = np.zeros((4, 11, 11), dtype=float)
    # Mark only forward high-speed straight action (i=9 -> v=0.8, j=5 -> w=0.0) as safe.
    channels[2, :, :] = -0.5
    channels[2, 9, 5] = 0.8
    channels[3, 9, 5] = 1.0
    # Put a tempting higher-progress reverse action that violates min_v=0.0.
    channels[2, 1, 5] = 0.9
    channels[3, 1, 5] = 2.0

    nav = Observation([[4.0, 0.0]], [0.5, 0.0], [4.0, 0.0], [[0.0, 0.0]])
    u_fwd = field_action(channels, 1.0, nav, np.array([0.5, 0.0]), min_v=0.0)
    np.testing.assert_allclose(u_fwd, [0.8, 0.0], atol=1e-9)

    # When reverse is allowed, the higher-merit safe reverse cell is selectable.
    u_rev = field_action(channels, 1.0, nav, np.array([0.0, 0.0]), min_v=-1.0)
    np.testing.assert_allclose(u_rev, [-0.8, 0.0], atol=1e-9)


def test_field_action_falls_back_to_least_unsafe_when_no_cell_clears_margin():
    channels = np.full((4, 11, 11), -0.8, dtype=float)
    channels[2, 5, 5] = 0.0  # Best backup value, still below tanh(0.035/0.15) ~= 0.229
    nav = Observation([[0.5, 0.0]], [0.5, 0.0], [3.0, 0.0], [[0.0, 0.0]])
    u = field_action(channels, 1.0, nav, np.array([0.5, 0.0]), min_v=0.0)
    np.testing.assert_allclose(u, [0.0, 0.0], atol=1e-9)


def test_accepts_checks_enclosing_cell_and_stall_condition():
    channels = np.zeros((4, 11, 11), dtype=float)
    channels[2, :, :] = 0.9  # Above tanh(0.055/0.15) ~= 0.351
    nav_far = Observation([[4.0, 0.0]], [0.5, 0.0], [3.0, 0.0], [[0.0, 0.0]])
    assert accepts(channels, np.array([0.6, 0.0]), nav_far)

    # Reject a stalled command far from the goal even if backup clearance is high.
    nav_stall = Observation([[4.0, 0.0]], [0.05, 0.0], [3.0, 0.0], [[0.0, 0.0]])
    assert not accepts(channels, np.array([0.05, 0.0]), nav_stall)

    # Reject if any corner of the enclosing 2x2 cell falls below the margin.
    channels[2, 8, 5] = 0.1
    assert not accepts(channels, np.array([0.5, 0.0]), nav_far)
    # Boundary clamping at action=[1.0, 1.0] must not raise IndexError.
    assert accepts(channels, np.array([1.0, 1.0]), nav_far)


def test_magrobot_field_controller_produces_bounded_action():
    import random

    from scale_free_nav.envs.magrobot_env import (
        FlowMicroController,
        make_magrobot_stress_env,
    )

    np.random.seed(840000)
    random.seed(840000)
    env = make_magrobot_stress_env(is_static=True)
    ctrl = FlowMicroController(None, kind="field", vel_mode="known", seed=840000)
    try:
        obs, _ = env.reset(seed=840000, obstacle_num=10, dynamic_goal=False)
        act = ctrl.predict(obs, env)
        assert act.shape == (2,)
        assert np.all(np.isfinite(act))
        assert np.all((act >= -1.0) & (act <= 1.0))
    finally:
        env.close()


def test_relative_progress_uses_feasible_grid_and_bilinear_estimate():
    from scale_free_nav.study.field_policy import makes_progress

    grid = np.zeros((4, 11, 11))
    grid[2] = 1.0
    grid[3] = np.linspace(-1.0, 1.0, 11)[:, None]
    assert not makes_progress(grid, [0.49, 0.0])
    assert makes_progress(grid, [0.51, 0.0])
    assert makes_progress(grid, [1.0, 1.0])
    grid[2, 8:] = 0.0
    assert makes_progress(grid, [0.21, 0.0])
    grid[2] = 0.0
    assert makes_progress(grid, [0.0, 0.0])
    grid[2, :5] = 1.0
    grid[3, :5] = 1.0
    assert makes_progress(grid, [0.0, 0.0], min_v=0.0)
    assert not makes_progress(grid, [0.0, 0.0], min_v=-1.0)
