"""Isolated single-core (taskset -c 4, 1-thread) closed-loop latency benchmark for SR paper.

Compares on identical paired scenes (6 courses x 2 seeds x 3 splits = 36 episodes, shuffled order):
  - vfg_gru      : Unified DCSVF Student + 64-unit GRU Frontier & VoR + C++ A* + Warm-Start 64x2 MPPI
  - vfg_mlp      : Same with memoryless MLP ablation
  - vfg_analytic : Unified DCSVF Student + Analytic Geodesic Guidance + 64x2 MPPI
  - vfg_s1_only  : Pure neural System 1 (zero online MPPI)
  - analytic_guided : Analytic field + C++ A* Guidance + 64x2 MPPI
  - cold320      : Large-budget Cold MPPI 320x2
  - cold320_guided : Large-budget Cold MPPI 320x2 + C++ A* Guidance
  - hybrid_v4    : Prior Flow-MPPI v4 hybrid baseline (16 proposals + 64x2 MPPI)
  - teacher_gate : Prior Flow v4 s1_gate baseline
  - dwa          : Known-Scale Physical DWA
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import numpy as np
import torch

from examples.study_latency import _stats
from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.study.evaluation import Trial, _env, run_trial

COURSES = (
    "gate_bend",
    "gate_slalom",
    "gate_split",
    "gate_sync",
    "gate_short",
    "gate_double",
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gru-ckpt", type=Path, default=Path("runs/study/sr_unified/vfg_gru_s31.pt"))
    p.add_argument("--mlp-ckpt", type=Path, default=Path("runs/study/sr_unified/vfg_mlp_s31.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/study/sr_latency_1core"))
    a = p.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Run under taskset -c <core> with exactly 1 logical CPU for clean latency!")
    native.configure("compiled")

    specs = {
        "vfg_gru": ("vfg_full", 64, a.gru_ckpt),
        "vfg_mlp": ("vfg_full", 64, a.mlp_ckpt),
        "vfg_analytic": ("vfg_analytic", 64, a.gru_ckpt),
        "vfg_s1_only": ("vfg_s1_only", 64, a.gru_ckpt),
        "analytic_guided": ("analytic_guided", 64, DEFAULT_CHECKPOINT),
        "cold320_guided": ("cold_guided", 320, DEFAULT_CHECKPOINT),
        "cold320": ("cold", 320, DEFAULT_CHECKPOINT),
        "cold64": ("cold", 64, DEFAULT_CHECKPOINT),
        "hybrid_v4": ("hybrid", 64, DEFAULT_CHECKPOINT),
        "teacher_v4_gate": ("s1_gate", 64, DEFAULT_CHECKPOINT),
        "dwa": ("dwa", 64, DEFAULT_CHECKPOINT),
    }

    def measure(case, key):
        seed, course, split = case
        policy, n, path = specs[key]
        trial = Trial(
            course, split, seed, policy, "exact_tracked",
            samples=n, forward=True, padding=0.05, planner_seed=seed + 9941,
        )
        trace = []
        row = run_trial(_env(), trial, str(path), step_times=trace)
        return trace, row["outcome"]

    # Warmup every controller once to populate JIT/C++/caches
    for k in specs:
        measure((716780, "gate_bend", list(HOLDOUTS)[0]), k)

    a.out.mkdir(parents=True, exist_ok=True)
    cases = list(product((926000, 926001), COURSES, HOLDOUTS))
    rng = np.random.default_rng(20261213)
    rng.shuffle(cases)
    methods = list(specs)
    logs = defaultdict(list)

    with gzip.open(a.out / "steps.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(("method", "seed", "course", "split", "step", "milliseconds", "used_s2", "outcome"))
        for i, case in enumerate(cases, 1):
            for key in rng.permutation(methods):
                trace, outcome = measure(case, str(key))
                logs[str(key)].extend(trace)
                w.writerows((str(key), *case, t, *entry, outcome) for t, entry in enumerate(trace))
            if i % 6 == 0 or i == len(cases):
                print(f"[latency] {i}/{len(cases)}", flush=True)

    stats = {}
    for k in methods:
        dt, used = np.asarray(logs[k]).T
        stats[k] = dict(
            **_stats(dt),
            episodes=len(cases),
            s2_rate=float(used.mean()),
            ms_per_episode=float(dt.sum() / len(cases)),
        )
        print(f"{k:18s} | mean={dt.mean():.3f}ms p50={np.median(dt):.3f}ms p95={np.percentile(dt,95):.3f}ms s2={used.mean()*100:.1f}%")

    payload = dict(
        meta=dict(
            backend="compiled",
            affinity=sorted(os.sched_getaffinity(0)),
            threads=1,
            torch=torch.__version__,
            sha256={k: sha256(Path(v[-1]).read_bytes()).hexdigest() for k, v in specs.items()},
        ),
        end_to_end=stats,
    )
    (a.out / "summary.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
