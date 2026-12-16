"""Frozen-policy motion-information audit on the manuscript's simulator adapters.

From the repository root, set BARN_ROOT, set BLAS/OMP threads to one and run
python -m examples.study_motion_transfer --suite barn dynabarn irsim magrobot
See reports/motion_transfer/README.md for the estimands and scope.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from examples import study_magrobot
from examples.run_case_barn import _check_barn_root, run_single_world
from examples.study_traffic import TrafficTrial
from scale_free_nav import HOLDOUTS, native, resolve_barn_root
from scale_free_nav.envs.barn_env import _BARN_VAL_WORLDS, _DYNA_VAL_WORLDS
from scale_free_nav.study.evaluation import Trial, worker as irsim_worker
from scale_free_nav.study.ledger import ordered_log

SEEDS = (31, 47, 83)
SENSORS = {
    "barn": ("positions",),
    "dynabarn": ("velocity", "positions"),
    "irsim": ("exact_tracked", "exact_visible", "exact_ray_pos"),
    "irsim_discs": ("exact_disc_hit",),
    "magrobot": ("known", "scan_arc", "none"),
}
ARMS = [("vfg_analytic", s) for s in SEEDS] + [
    ("analytic_guided", None), ("cold_guided", None)
]
IR_COURSES = ("gate_bend", "gate_slalom", "gate_split", "fast_cut_in")
MAG_COURSES = ("dynamic", "dynamic_goal", "lag", "large")
DEFAULT_RUN = Path("runs/motion_transfer")


def layouts(suite):
    if suite in ("barn", "dynabarn"):
        worlds = _BARN_VAL_WORLDS if suite == "barn" else _DYNA_VAL_WORLDS
        repeats = 1 if suite == "barn" else 3
        for world, i in product(worlds, range(repeats)):
            yield dict(world=world, seed=981000 + i)
    elif suite in ("irsim", "irsim_discs"):
        for seed, course, split in product(range(982000, 982024), IR_COURSES, HOLDOUTS):
            yield dict(seed=seed, course=course, split=split)
    elif suite == "magrobot":
        for seed, course in product(range(983000, 983040), MAG_COURSES):
            yield dict(seed=seed, course=course)
    else:
        raise ValueError(suite)


def grid(suite):
    return [
        dict(suite=suite, **layout, sensor=sensor, policy=name, training_seed=rep)
        for layout, sensor, (name, rep) in product(layouts(suite), SENSORS[suite], ARMS)
    ]


def run_one(job):
    case, ckpt, root = job
    suite, seed = case["suite"], case["seed"]
    if suite in ("barn", "dynabarn"):
        result = run_single_world(
            (suite, case["world"], case["policy"], ckpt, 64, True, root, seed, 12),
            motion_input=case["sensor"], transfer=True,
        )
    elif suite in ("irsim", "irsim_discs"):
        cls = TrafficTrial if "profile" in case else Trial
        trial = cls(
            case["course"], case["split"], seed, case["policy"], case["sensor"],
            forward=True, padding=0.05, sweep=512,
            planner_seed=int(np.random.SeedSequence([seed, 73019]).generate_state(1)[0]),
            guard=case.get("guard", "none"),
            **({"profile": case["profile"]} if "profile" in case else {}),
        )
        result = irsim_worker((trial, ckpt))
    else:
        result = study_magrobot.worker((case, ckpt, False, True))
    return {**case, **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", nargs="+", choices=SENSORS, default=list(SENSORS))
    p.add_argument("--out", type=Path, default=DEFAULT_RUN)
    p.add_argument("--ckpt-dir", type=Path, default=Path("runs/study/sr_unified"))
    p.add_argument("--barn-root")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(1)
    native.configure("compiled")
    paths = {s: args.ckpt_dir / f"vfg_gru_s{s}.pt" for s in SEEDS}
    hashes = {s: sha256(path.read_bytes()).hexdigest() for s, path in paths.items()}
    for suite in args.suite:
        root = None
        if suite in ("barn", "dynabarn"):
            path = resolve_barn_root(args.barn_root)
            if path is None:
                p.error("Set BARN_ROOT or --barn-root")
            root = str(_check_barn_root(path, suite))
        cases = grid(suite)
        cfg = dict(suite=suite, count=len(cases), sha256=hashes, torch=torch.__version__,
                   numpy=np.__version__, workers=args.workers, backend="compiled",
                   protocol=1, samples=64, iterations=2)
        start = monotonic()
        with ordered_log(args.out / suite, cfg, cases, args.resume) as (offset, append):
            jobs = [(c, str(paths.get(c["training_seed"], "")), root) for c in cases[offset:]]
            with ProcessPoolExecutor(args.workers, initializer=native.configure,
                                     initargs=("compiled",)) as pool:
                for n, row in enumerate(pool.map(run_one, jobs), offset + 1):
                    append(row)
                    if n % 50 == 0 or n == len(cases):
                        print(f"{suite} {n}/{len(cases)} {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
