"""Integration tests for vendored Zhou 6.0 mm MagRobotNavGym zero-shot navigation."""

import numpy as np

from scale_free_nav import DEFAULT_CHECKPOINT
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    make_magrobot_schema_env,
    make_magrobot_stress_env,
)


def test_magrobot_schema_zero_shot_rollout():
    env, base = make_magrobot_schema_env()
    ctrl = FlowMicroController(DEFAULT_CHECKPOINT, kind="flow", use_system2=True, mppi_samples=16)
    try:
        obs, _ = env.reset(seed=1000)
        ctrl.reset()
        for _ in range(10):
            act = ctrl.predict(obs, base)
            assert act.shape == (2,) and np.all(np.isfinite(act))
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
    finally:
        env.close()


def test_magrobot_dynamic_scandiff_zero_gods_view():
    env = make_magrobot_stress_env(is_static=False, obstacle_num=10, robot_scale=1.0)
    ctrl = FlowMicroController(
        DEFAULT_CHECKPOINT, kind="flow", vel_mode="scan_diff", use_system2=True, mppi_samples=16
    )
    try:
        obs, _ = env.reset(seed=100, obstacle_num=10, dynamic_goal=False)
        ctrl.reset()
        for _ in range(8):
            act = ctrl.predict(obs, env)
            assert act.shape == (2,) and np.all(np.isfinite(act))
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
    finally:
        env.close()
