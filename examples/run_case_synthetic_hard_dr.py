"""Case 4: Standalone Pure-NumPy Synthetic 5-Submode Hard-DR Demo (ZERO BARN download!).

Runs our dimensionless 5-submode stress environment (fast perpendicular cut-ins up to
|v*| <= 1.40, curved sinusoidal accelerating crowds, diagonal wall-pinch streams,
high-speed 90-deg braking corners, and narrow clutter passes) across randomized
dimensionless Pi groups, rectangular aspect ratios W/L in [0.25, 1.00], and both
bidirectional & forward-only actuation.

Usage:
  python examples/run_case_synthetic_hard_dr.py --episodes 20
  python examples/run_case_synthetic_hard_dr.py --episodes 20 --pure-s1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    DCSVFFlowPolicy,
    FlowMPPIController,
    ScaleFreeMPPIConfig,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv


def main():
    parser = argparse.ArgumentParser(description="Standalone Synthetic 5-Submode Hard-DR Case")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--pure-s1", action="store_true", help="Pure neural System 1 (0% MPPI)")
    parser.add_argument("--mppi-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(1)
    policy = DCSVFFlowPolicy.load(args.ckpt, device="cpu")
    ctrl = FlowMPPIController(
        policy,
        mppi_config=ScaleFreeMPPIConfig(horizon=policy.horizon, n_samples=args.mppi_samples, n_iters=2),
        use_system2=not args.pure_s1,
        k_proposals=16,
        n_ode_steps=4,
        seed=args.seed,
    )
    # barn_prob=0.0, crossing_prob=1.0 -> 100% synthetic dimensionless Hard-DR (zero BARN files!)
    env = OfficialBarnDynaEnv(
        barn_root=None,
        encoding="v2",
        split="val",
        barn_prob=0.0,
        crossing_prob=1.0,
        shape_dr=False,
        hard_dr=True,
        include_polar=policy.use_far_polar,
        forward_only_prob=0.4,
        delay_prob=0.0,
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
        terminal_hold=0.5,
        seed=args.seed,
    )

    succ = coll = to = 0
    step_ms = []
    t_wall = perf_counter()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ctrl.reset()
        while True:
            nav = env._last_nav_dense
            t0 = perf_counter()
            u, _ = ctrl.act(
                obs,
                env._drive,
                env._fp,
                nav,
                min_linear_command=env._min_v,
                prev_u=env._previous,
                dt_star=env._dt_star,
            )
            step_ms.append((perf_counter() - t0) * 1e3)
            obs, _, term, trunc, info = env.step(u)
            if term or trunc:
                if info["is_success"]:
                    succ += 1
                elif info["collision"]:
                    coll += 1
                else:
                    to += 1
                break

    s2_rate = ctrl.s2_triggers / max(1, ctrl.total_steps)
    print(
        f"[Synthetic 5-Submode Hard-DR | S2={'ON' if not args.pure_s1 else 'OFF'}] "
        f"SR={succ}/{args.episodes} ({100*succ/args.episodes:.1f}%) | "
        f"CR={coll}/{args.episodes} ({100*coll/args.episodes:.1f}%) | TO={to} | "
        f"p50={np.median(step_ms):.2f}ms | S2={100*s2_rate:.1f}% | wall={perf_counter()-t_wall:.1f}s"
    )


if __name__ == "__main__":
    main()
