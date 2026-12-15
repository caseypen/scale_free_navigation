"""Single-core closed-loop times for the six paired transfer courses."""

import csv
import gzip
import json
import os
from collections import defaultdict
from hashlib import sha256
from itertools import product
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
ROOT = Path("runs/study")
SPECS = {
    "teacher": ("s1_gate", 64, DEFAULT_CHECKPOINT),
    "student": ("s1_gate", 64, ROOT / "student_strict/s31.pt"),
    "student_s1": ("s1", 64, ROOT / "student_strict/s31.pt"),
    "field_student": ("s1_gate", 64, ROOT / "route13/field_s31.pt"),
    "steering_student": ("s1_gate", 64, ROOT / "route13/steering_s31.pt"),
    "field_gate": ("field_gate", 64, DEFAULT_CHECKPOINT),
    "cold320": ("cold", 320, DEFAULT_CHECKPOINT),
    "cold64": ("cold", 64, DEFAULT_CHECKPOINT),
}


def measure(case, key):
    seed, course, split = case
    policy, n, path = SPECS[key]
    trial = Trial(
        course,
        split,
        seed,
        policy,
        "exact_tracked",
        samples=n,
        forward=True,
        padding=0.05,
        planner_seed=seed + 8243,
    )
    trace = []
    row = run_trial(_env(), trial, str(path), step_times=trace)
    if len(trace) != row["steps"] or sum(s for _, s in trace) != row["s2_steps"]:
        raise ValueError("Timing log inconsistent")
    return trace, row["outcome"]


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Use taskset with one logical CPU")
    native.configure("compiled")
    methods = list(SPECS)
    paths = {k: sha256(Path(v[-1]).read_bytes()).hexdigest() for k, v in SPECS.items()}
    out = ROOT / "latency_student"
    out.mkdir(exist_ok=False)
    cases = list(product((906000, 906001), COURSES, HOLDOUTS))
    rng = np.random.default_rng(1628)
    rng.shuffle(cases)
    for k in methods:
        measure((716780, "gate_split", list(HOLDOUTS)[0]), k)
    logs = defaultdict(list)
    with gzip.open(out / "steps.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "method",
                "seed",
                "course",
                "split",
                "step",
                "milliseconds",
                "used_s2",
                "outcome",
            )
        )
        for i, case in enumerate(cases, 1):
            for key in rng.permutation(methods):
                trace, outcome = measure(case, key)
                logs[str(key)].extend(trace)
                w.writerows(
                    (key, *case, t, *entry, outcome) for t, entry in enumerate(trace)
                )
            print(f"{i}/{len(cases)}", flush=True)
    stats = {}
    for k in methods:
        dt, used = np.asarray(logs[k]).T
        stats[k] = dict(
            **_stats(dt),
            episodes=len(cases),
            s2_rate=float(used.mean()),
            ms_per_episode=float(dt.sum() / len(cases)),
        )
        print(
            k,
            round(dt.mean(), 3),
            round(np.percentile(dt, 95), 3),
            round(used.mean(), 3),
        )
    payload = dict(
        meta=dict(
            backend="compiled",
            affinity=sorted(os.sched_getaffinity(0)),
            threads=1,
            torch=torch.__version__,
            sha256=paths,
            exact_sensor=True,
        ),
        end_to_end=stats,
    )
    (out / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
