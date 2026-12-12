"""Case 2: Zhou's 6.0 mm Magnetic Microrobot Benchmark (100x smaller, 450x slower).

Evaluates the exact same frozen Meta-Foundation v4 weights (`checkpoints/flow_meta_v4_s4.pt`)
strictly ZERO-SHOT in the vendored `MagRobotNavGym` simulator — zero god's view,
forward-only magnetic actuation, and 0% collision across 3.0 -> 9.75 mm scale sweeps.

Usage:
  python examples/run_case_magrobot.py --mode quick
  python examples/run_case_magrobot.py --mode orig100
  python examples/run_case_magrobot.py --mode sweep
  python examples/run_case_magrobot.py --mode stress --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import DEFAULT_CHECKPOINT
from scale_free_nav.envs.magrobot_env import (
    STRESS_SCENARIOS,
    eval_magrobot_orig,
    eval_magrobot_stress,
)


def _run_stress_job(args):
    name, sc, ckpt_str, kind, episodes, use_s2, mppi_samples = args
    torch.set_num_threads(1)
    res = eval_magrobot_stress(
        ckpt_str,
        sc,
        kind=kind,
        episodes=episodes,
        use_system2=use_s2,
        mppi_samples=mppi_samples,
    )
    print(
        f"[MagRobot {name:22s}] SR={100*res['sr']:5.1f}% ({res['success']:2d}/{res['episodes']:2d}) "
        f"CR={100*res['cr']:4.1f}% p50={res['median_ms']:.2f}ms",
        flush=True,
    )
    return name, res


def main():
    parser = argparse.ArgumentParser(description="Zhou 6.0 mm Magnetic Microrobot Zero-Shot Case")
    parser.add_argument("--mode", choices=("quick", "orig100", "sweep", "stress"), default="quick")
    parser.add_argument(
        "--controller",
        choices=("flow", "cold_mppi", "dwa_known", "dwa_fixed"),
        default="flow",
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pure-s1", action="store_true", help="Run pure neural System 1 (0% MPPI)")
    parser.add_argument("--mppi-samples", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    use_s2 = not args.pure_s1
    ckpt_str = str(args.ckpt) if args.controller == "flow" else None
    t0 = perf_counter()
    results = {"mode": args.mode, "controller": args.controller, "use_system2": use_s2}

    if args.mode == "quick":
        n_ep = args.episodes or 10
        print(f"=== MagRobot Quick Zero-Shot Demo ({n_ep} eps/task, 6.0 mm forward-only) ===", flush=True)
        torch.set_num_threads(1)
        orig = eval_magrobot_orig(
            ckpt_str, kind=args.controller, episodes=n_ep, use_system2=use_s2, mppi_samples=args.mppi_samples
        )
        print(
            f"[MagRobot {'orig100 (Schema-3)':22s}] SR={100*orig['sr']:5.1f}% "
            f"({orig['success']:2d}/{orig['episodes']:2d}) CR={100*orig['cr']:4.1f}% p50={orig['median_ms']:.2f}ms",
            flush=True,
        )
        results["orig100"] = orig
        quick_tasks = ("delay02", "scale_1.5x", "dynamic_1x_scandiff")
        jobs = [
            (k, STRESS_SCENARIOS[k], ckpt_str, args.controller, n_ep, use_s2, args.mppi_samples)
            for k in quick_tasks
        ]
        results["stress"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for k, v in pool.map(_run_stress_job, jobs):
                results["stress"][k] = v

    elif args.mode == "orig100":
        n_ep = args.episodes or 100
        print(f"=== MagRobot Official Schema-3 orig100 ({n_ep} eps) ===", flush=True)
        torch.set_num_threads(1)
        res = eval_magrobot_orig(
            ckpt_str, kind=args.controller, episodes=n_ep, use_system2=use_s2, mppi_samples=args.mppi_samples
        )
        results["orig100"] = res
        print(
            f"\nSUMMARY orig100: SR={100*res['sr']:.1f}% ({res['success']}/{res['episodes']}) "
            f"CR={100*res['cr']:.1f}% p50={res['median_ms']:.2f}ms (wall={perf_counter()-t0:.1f}s)",
            flush=True,
        )

    elif args.mode == "sweep":
        n_ep = args.episodes or 50
        scales = (0.5, 0.75, 1.0, 1.25, 1.5, 1.625)
        print(f"=== MagRobot Continuous Micro Scale Sweep 3.0 -> 9.75 mm ({n_ep} eps/scale) ===", flush=True)
        jobs = [
            (
                f"scale_{sc:.3f}x_{6.0*sc:.2f}mm",
                {"is_static": True, "obstacle_num": 10, "robot_scale": sc, "delay": 0.0, "env_type": "circle"},
                ckpt_str,
                args.controller,
                n_ep,
                use_s2,
                args.mppi_samples,
            )
            for sc in scales
        ]
        results["sweep"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for k, v in pool.map(_run_stress_job, jobs):
                results["sweep"][k] = v

    elif args.mode == "stress":
        n_ep = args.episodes or 50
        print(f"=== MagRobot 9-Task Multi-Stress Suite ({n_ep} eps/task) ===", flush=True)
        jobs = [
            (k, sc, ckpt_str, args.controller, n_ep, use_s2, args.mppi_samples)
            for k, sc in STRESS_SCENARIOS.items()
        ]
        results["stress"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for k, v in pool.map(_run_stress_job, jobs):
                results["stress"][k] = v

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved results -> {args.output}")


if __name__ == "__main__":
    main()
