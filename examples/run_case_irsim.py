"""Case 1: IR-SIM Macro Agile Rover Benchmark (0.25 m -> 2.40 m, W/L 0.30 -> 1.00).

Runs immediately out-of-the-box using the vendored IR-SIM engine and pretrained
Meta-Foundation v4 checkpoint (`checkpoints/flow_meta_v4_s4.pt`), with ZERO BARN download.

Usage:
  python examples/run_case_irsim.py --mode quick
  python examples/run_case_irsim.py --mode courses --episodes-per-split 16 --workers 8
  python examples/run_case_irsim.py --mode matrix --episodes-per-course 8 --workers 8
  python examples/run_case_irsim.py --mode courses --controller dwa_known
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS
from scale_free_nav.envs.irsim_env import (
    ALL_8_COURSES,
    CLASSIC_5,
    RANDOM_3,
    CapabilityEnv,
    act_irsim,
    eval_irsim_scale_aspect_cell,
    evaluate_irsim_course,
    make_irsim_controller,
)


def _run_course_job(args):
    course, kind, ckpt_path, use_s2, mppi_samples, episodes_per_split = args
    torch.set_num_threads(1)
    ctrl = make_irsim_controller(kind, ckpt_path, mppi_samples=mppi_samples, use_system2=use_s2)
    env = CapabilityEnv("v2", seed=4, course="open", backup_model="full", terminal_hold=0.5)
    step_ms = []
    prev_seq = [None]
    try:
        def fn(obs):
            inner = env._episode
            if inner._steps == 0:
                prev_seq[0] = None
                if hasattr(ctrl, "reset"):
                    ctrl.reset()
            t0 = perf_counter()
            u = act_irsim(kind, ctrl, obs, inner, env.capability.aspect, prev_seq)
            step_ms.append((perf_counter() - t0) * 1e3)
            return u

        res = evaluate_irsim_course(fn, env, episodes_per_split, 20000, course, splits=HOLDOUTS)
    finally:
        env.close()
    succ = sum(res[sp]["successes"] for sp in HOLDOUTS)
    coll = sum(res[sp]["collisions"] for sp in HOLDOUTS)
    tot = sum(res[sp]["episodes"] for sp in HOLDOUTS)
    out = {
        "course": course,
        "holdout_sr": succ / max(1, tot),
        "holdout_cr": coll / max(1, tot),
        "success": succ,
        "collision": coll,
        "episodes": tot,
        "median_ms": float(np.median(step_ms)) if step_ms else 0.0,
    }
    if kind == "flow" and ctrl.total_steps > 0:
        out["s2_trigger_rate"] = ctrl.s2_triggers / ctrl.total_steps
    print(
        f"[IR-SIM {course:16s}] SR={100*out['holdout_sr']:5.1f}% ({succ:2d}/{tot:2d}) "
        f"CR={100*out['holdout_cr']:4.1f}% p50={out['median_ms']:.2f}ms",
        flush=True,
    )
    return course, out


def _run_matrix_job(args):
    length_m, aspect, kind, ckpt_path, use_s2, mppi_samples, episodes_per_course = args
    torch.set_num_threads(1)
    out = eval_irsim_scale_aspect_cell(
        kind,
        ckpt_path,
        length_m=length_m,
        aspect=aspect,
        use_system2=use_s2,
        mppi_samples=mppi_samples,
        episodes_per_course=episodes_per_course,
    )
    key = f"L{int(round(length_m*100)):03d}_a{int(round(aspect*100)):03d}"
    print(
        f"[IR-SIM Matrix L={length_m:4.2f}m W/L={aspect:4.2f}] "
        f"SR={100*out['sr']:5.1f}% ({out['success']:2d}/{out['episodes']:2d}) "
        f"CR={100*out['cr']:4.1f}% p50={out['median_ms']:.2f}ms",
        flush=True,
    )
    return key, out


def main():
    parser = argparse.ArgumentParser(description="IR-SIM Scale-Free Navigation Benchmark Case")
    parser.add_argument("--mode", choices=("quick", "courses", "matrix"), default="quick")
    parser.add_argument(
        "--controller",
        choices=("flow", "cold_mppi", "dwa_known", "dwa_fixed", "mppi_fixed"),
        default="flow",
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pure-s1", action="store_true", help="Run pure neural System 1 (0% MPPI)")
    parser.add_argument("--mppi-samples", type=int, default=64)
    parser.add_argument("--episodes-per-split", type=int, default=16)
    parser.add_argument("--episodes-per-course", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    use_s2 = not args.pure_s1
    ckpt_str = str(args.ckpt) if args.controller == "flow" else None
    t0 = perf_counter()
    results = {"mode": args.mode, "controller": args.controller, "use_system2": use_s2}

    if args.mode == "quick":
        print("=== IR-SIM Quick Demo: 3 Courses + 9.6x Scale Extremes (0.25m & 2.40m) ===", flush=True)
        quick_courses = ("right_angle", "crossing", "dyna_barn_mixed")
        c_jobs = [(c, args.controller, ckpt_str, use_s2, args.mppi_samples, 2) for c in quick_courses]
        m_jobs = [
            (0.25, 0.30, args.controller, ckpt_str, use_s2, args.mppi_samples, 2),
            (2.40, 1.00, args.controller, ckpt_str, use_s2, args.mppi_samples, 2),
        ]
        results["courses"] = {}
        results["scale_extremes"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(c_jobs) + len(m_jobs))) as pool:
            for k, v in pool.map(_run_course_job, c_jobs):
                results["courses"][k] = v
            for k, v in pool.map(_run_matrix_job, m_jobs):
                results["scale_extremes"][k] = v

    elif args.mode == "courses":
        print(f"=== IR-SIM 8-Course Extreme-Pi Holdout ({args.episodes_per_split} eps/split x 3 splits) ===", flush=True)
        jobs = [
            (c, args.controller, ckpt_str, use_s2, args.mppi_samples, args.episodes_per_split)
            for c in ALL_8_COURSES
        ]
        results["courses"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for k, v in pool.map(_run_course_job, jobs):
                results["courses"][k] = v
        all8 = float(np.mean([results["courses"][c]["holdout_sr"] for c in ALL_8_COURSES]))
        c5 = float(np.mean([results["courses"][c]["holdout_sr"] for c in CLASSIC_5]))
        r3 = float(np.mean([results["courses"][c]["holdout_sr"] for c in RANDOM_3]))
        results["summary"] = {"all8_sr": all8, "classic5_sr": c5, "random3_sr": r3}
        print(
            f"\nSUMMARY: All-8={100*all8:.1f}% | Classic-5={100*c5:.1f}% | Random-3={100*r3:.1f}% "
            f"(wall={perf_counter()-t0:.1f}s)",
            flush=True,
        )

    elif args.mode == "matrix":
        lengths = (0.25, 0.60, 1.20, 2.40)
        aspects = (0.30, 0.50, 0.75, 1.00)
        print(f"=== IR-SIM 16-Cell Scale x Aspect Matrix ({args.episodes_per_course} eps x 4 courses/cell) ===", flush=True)
        jobs = [
            (L, a, args.controller, ckpt_str, use_s2, args.mppi_samples, args.episodes_per_course)
            for L in lengths
            for a in aspects
        ]
        results["cells"] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for k, v in pool.map(_run_matrix_job, jobs):
                results["cells"][k] = v
        mean_sr = float(np.mean([v["sr"] for v in results["cells"].values()]))
        mean_cr = float(np.mean([v["cr"] for v in results["cells"].values()]))
        results["summary"] = {"matrix_sr": mean_sr, "matrix_cr": mean_cr}
        print(
            f"\nSUMMARY 16-Cell Matrix: SR={100*mean_sr:.2f}% | CR={100*mean_cr:.2f}% "
            f"(wall={perf_counter()-t0:.1f}s)",
            flush=True,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved results -> {args.output}")


if __name__ == "__main__":
    main()
