"""Audit end-to-end similarity in IR-SIM, separate from MagRobot transfer.

The length and maximum speed are co-scaled. All Pi groups, the dimensionless
sample interval and the normalized layout are preserved. A fixed-command probe
isolates discrepancies upstream of the policy from trajectory feedback.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.capabilities import sample_capability
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.evaluation import Trial, run_trial
from scale_free_nav.study.ledger import ordered_log
from scale_free_nav.study.sensing import endpoint_scan

LENGTHS = (0.60, 0.003, 0.006, 0.06, 2.40)
COURSES = (
    "fast_cut_in",
    "gate_sync",
    "gate_double",
    "crossing",
    "gate_slalom",
    "dyna_barn_mixed",
)
SETTINGS = {
    "legacy": (False, "visible"),
    "motion": (True, "visible"),
    "endpoints": (True, "exact_visible"),
    "external": (True, "exact_tracked"),
}


@lru_cache(maxsize=1)
def environment():
    return CapabilityEnv("lidar_vel")


def probe(env, case, cap):
    env.reset(seed=case["seed"], options={"course": case["course"], "capability": cap})
    inner = env._episode
    movers = [o for o in inner.simulator.obstacle_list if not o.static]
    old = np.array([o.state.ravel()[:2] for o in movers])
    counts = np.zeros(7, dtype=int)
    travel = 0.0
    for _ in range(24):
        raw = inner.navigation_observation()
        actual = endpoint_scan(inner, raw, omit_limit=False)
        sensed = np.linalg.norm(raw.obstacle_velocity, axis=1) > 1.0e-7
        true = np.linalg.norm(actual.obstacle_velocity, axis=1) > 1.0e-7
        mismatch = (
            np.linalg.norm(raw.obstacle_velocity - actual.obstacle_velocity, axis=1)
            > 1.0e-6
        )
        counts += np.array(
            [
                len(raw.points),
                sensed.sum(),
                true.sum(),
                (sensed & ~true).sum(),
                (true & ~sensed).sum(),
                mismatch.sum(),
                (np.linalg.norm(raw.points, axis=1) > 6.0 - 1.0e-8).sum(),
            ]
        )
        _, _, term, trunc, _ = env.step([0.0, 0.0])
        here = np.array([o.state.ravel()[:2] for o in movers])
        if movers:
            travel += np.linalg.norm(here - old, axis=1).mean() / cap.length
        old = here
        if term or trunc:
            break
    return dict(
        ticks=inner._steps,
        travel_L=float(travel),
        threshold_L=float(movers[0].goal_threshold / cap.length) if movers else None,
        **dict(
            zip(
                ("returns", "assigned", "moving", "fp", "fn", "wrong", "range_limit"),
                counts.tolist(),
            )
        ),
    )


def worker(job):
    case, ckpt = job
    seed = case["seed"]
    split = list(HOLDOUTS)[seed % len(HOLDOUTS)]
    cap = sample_capability(np.random.default_rng(seed + 24_000_000), split)
    L = case["length_m"]
    cap = replace(cap, length=L, speed=L / 0.75)
    env = environment()
    scaled, sensor = SETTINGS[case["setting"]]
    env.scale_goal_thresholds = scaled
    checks = probe(env, case, cap) if case["setting"] in ("legacy", "motion") else None
    trial = Trial(
        case["course"], split, seed, "s1_gate", sensor, planner_seed=seed + 3_000_000
    )
    row = run_trial(env, trial, ckpt, capability=cap)
    return dict(**row, length_m=L, setting=case["setting"], probe=checks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=870000)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--courses", nargs="+", choices=COURSES, default=COURSES)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--backend", choices=native.BACKENDS, default="reference")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    resume = vars(a).pop("resume")
    if min(a.n, a.workers) < 1:
        p.error("Use positive counts")
    torch.set_num_threads(1)
    native.configure(a.backend)
    cases = [
        dict(seed=i, course=c, length_m=length, setting=s)
        for i, c, length, s in product(
            range(a.start, a.start + a.n), a.courses, LENGTHS, SETTINGS
        )
    ]
    cfg = dict(
        **vars(a),
        count=len(cases),
        lengths=LENGTHS,
        settings=SETTINGS,
        torch=torch.__version__,
        sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
    )
    with ordered_log(a.out, cfg, cases, resume) as (offset, append):
        with ProcessPoolExecutor(
            a.workers, initializer=native.configure, initargs=(a.backend,)
        ) as pool:
            for n, r in enumerate(
                pool.map(worker, [(c, str(a.ckpt)) for c in cases[offset:]]), offset + 1
            ):
                append(r)
                if n % 40 == 0 or n == len(cases):
                    print(f"{n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
