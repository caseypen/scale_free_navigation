"""Collect iid procedural MPPI demonstrations, with a per-episode audit log."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import time

import numpy as np

from scale_free_nav import ScaleFreeModalMPPI, ScaleFreeMPPIConfig
from scale_free_nav.study.crossings import CrossingCurriculum, network_input


def episode(job):
    dist, seed, tracked, samples = job
    env = CrossingCurriculum(dist)
    env.reset(seed=seed)
    model = env._drive
    expert = ScaleFreeModalMPPI(
        ScaleFreeMPPIConfig(horizon=10, n_samples=samples), seed=seed
    )
    ws = None
    rows = []
    while True:
        nav = env.sense(tracked)
        args = dict(dt_sim_star=env._dt_star, min_linear_command=env._min_v)
        plan = expert.solve(
            model, env._fp, nav, prev_u=env._previous, warm_start=ws, **args
        )
        u, _, margin = expert.certify_action_with_brake(
            model,
            env._fp,
            nav,
            plan["action"],
            extra_candidates=plan["candidate_actions"],
            **args,
        )
        seq = plan["sequence"].copy()
        seq[0] = u
        ws = np.vstack((seq[1:], seq[-1]))
        if plan["clear"] or margin >= 0.0:
            obs = network_input(
                nav,
                model,
                env._fp,
                env._aspect,
                env._dt_star,
                env._previous,
                env._min_v,
            )
            rows.append((obs["field"], obs["aux"], obs["polar"], seq[:8], seed))
        _, _, term, trunc, info = env.step(u)
        if term or trunc:
            break
    if not info["is_success"]:
        rows.clear()
    return dict(
        seed=seed,
        tracked=tracked,
        success=bool(info["is_success"]),
        collision=bool(info["collision"]),
        steps=env._steps,
        retained=len(rows),
    ), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--distribution", choices=("mix", "target"), required=True)
    p.add_argument("--episodes", type=int, default=640)
    p.add_argument("--start", type=int, default=631000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    jobs = [
        (a.distribution, a.start + i, bool(i % 2), a.samples) for i in range(a.episodes)
    ]
    start = time()
    with (
        ProcessPoolExecutor(a.workers) as pool,
        (a.out / "episodes.jsonl").open("w") as log,
    ):
        batch = []
        for n, (record, rows) in enumerate(pool.map(episode, jobs), 1):
            print(json.dumps(record), file=log, flush=True)
            batch.extend(rows)
            if n % 32 == 0 or n == len(jobs):
                if batch:
                    data = {
                        k: np.asarray(v, dtype=np.int64 if k == "seed" else np.float32)
                        for k, v in zip(
                            ("sp", "aux", "polar", "act", "seed"), zip(*batch)
                        )
                    }
                    np.savez_compressed(a.out / f"batch_{n:05}.npz", **data)
                print(
                    f"{n}/{len(jobs)} steps={len(batch)} elapsed={time() - start:.2f}s",
                    flush=True,
                )
                batch.clear()


if __name__ == "__main__":
    main()
