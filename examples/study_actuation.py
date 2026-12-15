"""Closed-loop unknown input-delay experiments with identical initialization."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.study.actuation import EXTRA_METHODS, METHODS
from scale_free_nav.study.evaluation import Trial, worker
from scale_free_nav.study.ledger import ordered_log


@dataclass(frozen=True)
class InputTrial(Trial):
    input_delay: int = 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--courses",
        nargs="+",
        default=["gate_sync", "gate_slalom", "braking_turn", "fast_cut_in"],
    )
    p.add_argument(
        "--input-delays", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2]
    )
    p.add_argument(
        "--drifts",
        nargs="+",
        choices=("none", "load", "step", "light"),
        default=["none", "load", "step"],
    )
    p.add_argument(
        "--estimators",
        nargs="+",
        choices=(*METHODS, *EXTRA_METHODS),
        default=list(METHODS),
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--backend", choices=native.BACKENDS, default="compiled")
    a = p.parse_args()
    resume = vars(a).pop("resume")
    if min(a.n, a.workers) < 1:
        p.error("Positive counts required")
    torch.set_num_threads(1)
    native.configure(a.backend)
    trials = [
        InputTrial(
            c,
            k,
            s,
            "s1_gate",
            "exact_tracked",
            drift=d,
            estimator=e,
            planner_seed=s + 5700000,
            input_delay=delay,
        )
        for s, c, k, d, delay, e in product(
            range(a.start, a.start + a.n),
            a.courses,
            HOLDOUTS,
            a.drifts,
            a.input_delays,
            a.estimators,
        )
    ]
    meta = dict(
        **vars(a),
        count=len(trials),
        splits=list(HOLDOUTS),
        torch=torch.__version__,
        sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
    )
    with ordered_log(a.out, meta, [vars(t) for t in trials], resume) as (
        offset,
        append,
    ):
        jobs = [(tr, str(a.ckpt)) for tr in trials[offset:]]
        if not jobs:
            return
        with ProcessPoolExecutor(
            a.workers, initializer=native.configure, initargs=(a.backend,)
        ) as pool:
            for n, r in enumerate(pool.map(worker, jobs), offset + 1):
                append(r)
                if n % 64 == 0 or n == len(trials):
                    print(f"{n}/{len(trials)}", flush=True)


if __name__ == "__main__":
    main()
