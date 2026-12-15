"""Calibration and disjoint tests for abrupt transverse speed changes.

The same motion schedule is checked after each simulated hold for every policy.
Only its calibration statistic is used to size a lateral prediction envelope.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.envs.irsim_courses import CUT_IN_CASES, TURN_CASES
from scale_free_nav.study.evaluation import Trial, _env, worker
from scale_free_nav.study.ledger import ordered_log
from scale_free_nav.study.traffic import GUARDS, PROFILES, Traffic, split_quantile


@dataclass(frozen=True)
class TrafficTrial(Trial):
    profile: str = "steady"
    risk_q: float = 0.0


def calibrate(case):
    env = _env()
    env.reset(
        seed=case["seed"], options={"course": case["course"], "split": case["split"]}
    )
    traffic = Traffic(env._episode, case["profile"], case["seed"])
    return dict(**case, score=traffic.score, trajectory=traffic.digest)


def calibration_case(seed):
    rng = np.random.default_rng(seed + 28_000_000)
    return dict(
        seed=seed,
        profile=str(rng.choice(PROFILES)),
        split=str(rng.choice(list(HOLDOUTS))),
        course=str(
            rng.choice(
                ("gate_early", "gate_late", "gate_sync", "gate_short", "gate_double")
            )
        ),
    )


PACKETS = {
    "clean": "exact_predicted",
    "noise": "exact_jitter",
    "loss": "exact_loss",
    "both": "exact_repaired",
}


def traffic_cases(a, q):
    for s, c, split in product(range(a.start, a.start + a.n), a.courses, HOLDOUTS):
        profiles = ["steady"] if c == "gate_empty" else a.profiles
        for profile, pol, delay, guard in product(
            profiles, a.policies, a.delays, a.guards
        ):
            yield TrafficTrial(
                c,
                split,
                s,
                pol,
                PACKETS[a.packet_mode]
                if a.packet_mode
                else ("exact_repaired" if delay else "exact_tracked"),
                delay=delay,
                guard=guard,
                forward=a.forward,
                profile=profile,
                planner_seed=s + 5_700_000,
                risk_q=q,
                sweep=a.sweep,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--scores", type=Path, default=Path("runs/study/traffic_cal"))
    p.add_argument("--level", type=float, default=0.90)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--delays", type=int, nargs="+", default=[0, 2, 4])
    p.add_argument(
        "--packet-mode",
        choices=PACKETS,
        help="Fix packet quality independently of delay",
    )
    p.add_argument(
        "--courses",
        nargs="+",
        choices=(*CUT_IN_CASES, *TURN_CASES),
        default=["gate_sync", "gate_empty"],
    )
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument(
        "--policies",
        nargs="+",
        choices=("s1", "s1_gate", "field_gate", "cold", "hybrid", "reflex"),
        default=["s1_gate"],
    )
    p.add_argument(
        "--guards",
        nargs="+",
        choices=("none", "yield", "slow", *GUARDS),
        default=["none", "yield", "slow", "ready", "cv_stop", "tube", "fixed"],
    )
    p.add_argument("--forward", action="store_true")
    p.add_argument("--sweep", type=int)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--backend", choices=native.BACKENDS, default="reference")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    resume = vars(a).pop("resume")
    if a.sweep is not None and (a.sweep < 2 or a.sweep & (a.sweep - 1)):
        p.error("--sweep must be a power of two >=2")
    if min(a.n, a.workers) < 1 or min(a.delays) < 0:
        p.error("Expected positive counts and non-negative packet delays")
    torch.set_num_threads(1)
    native.configure(a.backend)
    if a.calibrate:
        cases = [calibration_case(s) for s in range(a.start, a.start + a.n)]
        cfg = dict(**vars(a), count=len(cases))
        work, jobs = calibrate, cases
    else:
        raw = (a.scores / "episodes.jsonl").read_bytes()
        scores = [json.loads(row) for row in raw.splitlines()]
        cal_cfg = json.loads((a.scores / "config.json").read_text())
        if not cal_cfg.get("calibrate") or len(scores) != cal_cfg["count"]:
            p.error("Complete the calibration first")
        if any(a.start <= r["seed"] < a.start + a.n for r in scores):
            p.error("Calibration and validation seeds overlap")
        q = split_quantile([r["score"] for r in scores], a.level)
        trials = list(traffic_cases(a, q))
        cases = [vars(t) for t in trials]
        cfg = dict(
            **vars(a),
            count=len(cases),
            risk_q=q,
            scores_sha256=sha256(raw).hexdigest(),
            torch=torch.__version__,
            sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
        )
        work, jobs = worker, [(t, str(a.ckpt)) for t in trials]
    with ordered_log(a.out, cfg, cases, resume) as (offset, append):
        if offset == len(jobs):
            return
        with ProcessPoolExecutor(
            a.workers, initializer=native.configure, initargs=(a.backend,)
        ) as pool:
            for n, r in enumerate(pool.map(work, jobs[offset:]), offset + 1):
                append(r)
                if n % 72 == 0 or n == len(cases):
                    print(f"{n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
