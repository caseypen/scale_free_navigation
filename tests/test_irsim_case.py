"""Integration tests for vendored IR-SIM multi-scale navigation."""

import numpy as np

from scale_free_nav import DEFAULT_CHECKPOINT, Capability
from scale_free_nav.envs.irsim_env import CapabilityEnv, act_irsim, make_irsim_controller


def test_irsim_v4_runs_across_9_6x_length_span():
    ctrl = make_irsim_controller("flow", DEFAULT_CHECKPOINT, mppi_samples=16, use_system2=True)
    env = CapabilityEnv("v2", seed=4, course="open", backup_model="full", terminal_hold=0.5)
    try:
        for length_m, aspect in [(0.25, 0.30), (2.40, 1.00)]:
            cap = Capability(
                length=length_m,
                speed=0.8 * float(np.sqrt(length_m / 0.60)),
                turn=1.4,
                acceleration=1.4,
                braking=1.3,
                angular_acceleration=2.5,
                linear_lag=0.20,
                angular_lag=0.15,
                aspect=aspect,
            )
            obs, _ = env.reset(seed=101, options={"course": "right_angle", "capability": cap})
            ctrl.reset()
            prev_seq = [None]
            for _ in range(5):
                u = act_irsim("flow", ctrl, obs, env._episode, aspect, prev_seq)
                assert np.all(np.isfinite(u)) and u.shape == (2,)
                obs, _, term, trunc, _ = env.step(u)
                if term or trunc:
                    break
    finally:
        env.close()
