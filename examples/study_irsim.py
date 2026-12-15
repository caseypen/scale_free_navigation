"""Run a Cartesian product of paired trials with fully independent per-episode RNGs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import time

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.envs.irsim_courses import COURSES, CUT_IN_CASES, TURN_CASES
from scale_free_nav.study.ablation import MASKS
from scale_free_nav.study.evaluation import IDENTIFIERS, POLICIES, Trial, worker
from scale_free_nav.study.ledger import ordered_log
from scale_free_nav.study.sensing import SENSORS


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--courses",
        nargs="+",
        choices=(*COURSES, *CUT_IN_CASES, *TURN_CASES),
        default=["fast_cut_in"],
    )
    p.add_argument(
        "--splits", nargs="+", choices=(*HOLDOUTS, "train"), default=list(HOLDOUTS)
    )
    p.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=["cold", "s1", "warm", "hybrid"],
    )
    p.add_argument(
        "--sensors", nargs="+", choices=SENSORS, default=["visible", "tracked"]
    )
    p.add_argument(
        "--drifts",
        nargs="+",
        choices=["none", "step", "load", "light"],
        default=["none"],
    )
    p.add_argument("--estimators", nargs="+", choices=IDENTIFIERS, default=["stale"])
    p.add_argument("--guards", nargs="+", default=["none"])
    p.add_argument(
        "--noise",
        type=float,
        default=0.012,
        help="Normalized velocity std, ID channel only",
    )
    p.add_argument(
        "--delay", type=int, default=0, help="Age (holds) of track packets only"
    )
    p.add_argument("--forward", action="store_true")
    p.add_argument(
        "--padding", type=float, help="Extra requested clearance in body lengths"
    )
    p.add_argument(
        "--sweep",
        type=int,
        help="Audit substep geometry with up to this power of two subdivisions",
    )
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--start", type=int, required=True)
    p.add_argument(
        "--planner-salt",
        type=int,
        help="Separate controller randomness from the world seed",
    )
    p.add_argument(
        "--n",
        type=int,
        required=True,
        help="Episodes per course, capability split and condition",
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--mask", choices=MASKS, default="none")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--backend",
        choices=native.BACKENDS,
        default=None,
        help="Optional geometry and rollout acceleration, default reference",
    )
    a = p.parse_args()
    native.configure(a.backend or "reference")
    if a.sweep is not None and (
        a.sweep < 2 or a.sweep & (a.sweep - 1) or set(a.drifts) != {"none"}
    ):
        p.error("Sweep needs a fixed drive and a power of two >=2")
    resume = vars(a).pop("resume")
    padding = a.padding
    if padding is None:
        vars(a).pop("padding")
    elif not np.isfinite(padding) or padding < 0:
        p.error("Nonnegative finite clearance increment required")
    if (
        min(a.n, a.iterations, a.workers) < 1
        or a.samples < 24
        or a.delay < 0
        or a.noise < 0
    ):
        p.error("Use positive counts, samples>=24 and nonnegative delay and noise")
    if a.delay and {s.removeprefix("exact_") for s in a.sensors} - {
        "jitter",
        "loss",
        "tracked",
        "predicted",
        "degraded",
        "repaired",
    }:
        p.error("Nonzero packet age requires an external track sensor")
    if set(a.guards) - {"none", "yield", "both", "blind", "slow"}:
        p.error("Unknown guard")
    torch.set_num_threads(1)
    jobs = [
        (
            Trial(
                course,
                split,
                seed,
                pol,
                sensor,
                a.samples,
                a.iterations,
                drift,
                est,
                a.noise,
                guard,
                a.delay,
                a.forward,
                a.mask,
                None
                if a.planner_salt is None
                else int(
                    np.random.SeedSequence([seed, a.planner_salt]).generate_state(1)[0]
                ),
                a.sweep,
                padding,
            ),
            str(a.ckpt),
        )
        for seed, course, split, drift, sensor, pol, est, guard in product(
            range(a.start, a.start + a.n),
            a.courses,
            a.splits,
            a.drifts,
            a.sensors,
            a.policies,
            a.estimators,
            a.guards,
        )
    ]
    meta = dict(
        **vars(a),
        count=len(jobs),
        sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    start = time()
    with ordered_log(a.out, meta, [vars(t) for t, _ in jobs], resume) as (
        offset,
        append,
    ):
        if offset == len(jobs):
            print("Already complete", a.out)
            return
        with ProcessPoolExecutor(
            a.workers,
            initializer=native.configure,
            initargs=(a.backend or "reference",),
        ) as pool:
            for n, r in enumerate(pool.map(worker, jobs[offset:]), offset + 1):
                append(r)
                if n % 48 == 0 or n == len(jobs):
                    print(f"{n}/{len(jobs)} elapsed={time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
