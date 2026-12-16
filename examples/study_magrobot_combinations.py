"""Hold out combinations of stressors from MagRobot's nine-task adaptation mix."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from examples.bench_zhou_locked import (
    STRESS_SUITE, ZHOU_PPO1_CKPT, _eval_batch_worker,
)
from examples.study_motion_transfer import DEFAULT_RUN, SEEDS
from scale_free_nav import native
from scale_free_nav.study.ledger import ordered_log

# Every component occurs individually during All-9 adaptation.
COMBINATIONS = {
    "goal_delay": dict(dynamic_goal=True, delay=0.2),
    "large_delay": dict(robot_scale=1.5, delay=0.2),
    "large_goal_delay": dict(robot_scale=1.5, dynamic_goal=True, delay=0.2),
}
METHODS = [(m, s) for m in ("frozen", "adapted") for s in SEEDS] + [
    ("cold_guided", None), ("sttrl", None), ("sttrl_ft", None)
]


def grid():
    return [
        dict(suite="stress", scenario=sc, seed=seed, group=m, training_seed=s)
        for seed, sc, (m, s) in product(range(986000, 986032), COMBINATIONS, METHODS)
    ]


def checkpoint(method, seed):
    if method == "frozen":
        return Path(f"runs/study/sr_unified/vfg_gru_s{seed}.pt")
    if method == "adapted":
        return Path(f"runs/ft_s{seed}_all9_safeppo_v3/safe_ppo_film_head_60k.pt")
    if method == "sttrl":
        return Path(os.environ.get("STTRL_CHECKPOINT", ZHOU_PPO1_CKPT))
    if method == "sttrl_ft":
        return Path("runs/sttrl_ft_all9/sttrl_ft_60k.zip")
    if method != "cold_guided":
        raise ValueError(method)
    return None


def worker(case):
    name, seed = case["group"], case["training_seed"]
    kind = {"frozen": "vfg_analytic", "adapted": "vfg_analytic", "sttrl_ft": "sttrl"}.get(name, name)
    path = checkpoint(name, seed)
    spec = {**STRESS_SUITE["dynamic"], **COMBINATIONS[case["scenario"]]}
    # One reset per environment so that the native episode counter is paired too.
    [result] = _eval_batch_worker(dict(
        **case, spec=spec, kind=kind, method_id=f"{name}_{seed}",
        transfer=True, seeds=[case["seed"]], ckpt=str(path) if path else None,
    ))
    return {**case, **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_RUN)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    import stable_baselines3

    torch.set_num_threads(1)
    native.configure("compiled")
    jobs = grid()
    digests = {}
    for m, s in METHODS:
        path = checkpoint(m, s)
        if path:
            digests[f"{m}_{s}"] = sha256(path.read_bytes()).hexdigest()
    cfg = dict(protocol=1, count=len(jobs), sha256=digests, torch=torch.__version__,
               numpy=np.__version__, sb3=stable_baselines3.__version__,
               conditions=COMBINATIONS, backend="compiled", workers=a.workers)
    start = monotonic()
    with ordered_log(a.out / "combinations", cfg, jobs, a.resume) as (offset, append):
        with ProcessPoolExecutor(a.workers, initializer=native.configure, initargs=("compiled",)) as pool:
            for n, result in enumerate(pool.map(worker, jobs[offset:]), offset + 1):
                append(result)
                if n % 36 == 0 or n == len(jobs):
                    print(f"combinations {n}/{len(jobs)} {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
