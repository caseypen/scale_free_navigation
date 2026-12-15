"""Distil executed actions, comparing sweep-based filtering to size-matched subsampling."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.study.evaluation import Trial, _env, run_trial

COURSES = ("gate_bend", "gate_slalom")
KEYS = ("sp", "aux", "polar", "act", "seed")


def chunk(samples):
    n = max(0, len(samples) - 7)
    obs = [s for s, _ in samples[:n]]
    actions = np.asarray([a for _, a in samples], np.float32)
    return {
        "sp": np.array([o["field"] for o in obs]),
        "aux": np.array([o["aux"] for o in obs]),
        "polar": np.array([o["polar"] for o in obs]),
        "act": np.array([actions[i : i + 8] for i in range(n)]),
    }


def collect(job):
    root, i, trial = job
    log = root / f"{i:04d}.json"
    file = root / f"{i:04d}.npz"
    if log.exists():
        r = json.loads(log.read_text())
        if any(r[k] != v for k, v in vars(trial).items()) or (
            r["retained"] and sha256(file.read_bytes()).hexdigest() != r["archive"]
        ):
            raise ValueError("Incorrect cached trial")
        return r
    samples = []
    r = run_trial(_env(), trial, str(DEFAULT_CHECKPOINT), supervision=samples)
    kept = max(0, len(samples) - 7) if r["outcome"] == "success" else 0
    r.update(retained=kept)
    for k in ("p50_ms", "p95_ms", "total_ms"):
        r.pop(k)
    if kept:
        np.savez_compressed(
            file, **chunk(samples), seed=np.full(kept, trial.seed, dtype=np.int64)
        )
        r.update(archive=sha256(file.read_bytes()).hexdigest())
    log.with_suffix(".tmp").write_text(json.dumps(r, allow_nan=False))
    os.replace(log.with_suffix(".tmp"), log)
    return r


def subsets(rows):
    accepted = np.array([r["retained"] > 0 for r in rows])
    strict = np.array([r["swept_lo_L"] >= 0.025 for r in rows]) & accepted
    rng = np.random.default_rng(635913)
    sample = np.zeros_like(strict)
    for c, s in product(COURSES, HOLDOUTS):
        group = np.array([r["course"] == c and r["split"] == s for r in rows])
        sample[
            rng.choice(
                np.flatnonzero(group & accepted),
                int(sum(group & strict)),
                replace=False,
            )
        ] = True
    return {
        k: np.flatnonzero(a).tolist()
        for k, a in (("all", accepted), ("strict", strict), ("matched", sample))
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("runs/study/turn_teacher"))
    p.add_argument("--n", type=int, default=128)
    a = p.parse_args()
    torch.set_num_threads(1)
    raw = a.out / "episodes"
    raw.mkdir(parents=True, exist_ok=True)
    params = dict(
        sha256=sha256(Path(DEFAULT_CHECKPOINT).read_bytes()).hexdigest(),
        n=a.n,
        torch=torch.__version__,
    )
    cfg = a.out / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != params:
        raise ValueError("Changed collection parameters")
    cfg.write_text(json.dumps(params))
    cases = [
        Trial(
            course,
            split,
            seed,
            "s1_gate",
            "exact_tracked",
            forward=True,
            planner_seed=seed + 376111,
            padding=0.05,
            sweep=512,
        )
        for seed, course, split in product(
            range(635000, 635000 + a.n), COURSES, HOLDOUTS
        )
    ]
    jobs = [(raw, i, t) for i, t in enumerate(cases)]
    with ProcessPoolExecutor(
        a.workers, initializer=native.configure, initargs=("compiled",)
    ) as pool:
        rows = []
        for r in pool.map(collect, jobs):
            rows.append(r)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/{len(cases)}", flush=True)
    selection = subsets(rows)
    for label, ids in selection.items():
        out = a.out / label
        out.mkdir(exist_ok=True)
        if not ids:
            raise ValueError("No eligible demonstrations")
        for i in ids:
            name = out / f"batch_{i:04d}.npz"
            src = raw / f"{i:04d}.npz"
            if not name.exists():
                os.link(src, name)
            if not name.samefile(src):
                raise ValueError("Changed sample")
        if len(list(out.glob("batch_*.npz"))) != len(ids):
            raise ValueError("Unexpected extra episodes")
        print(label, len(ids), sum(rows[i]["retained"] for i in ids))
    (a.out / "demos.json").write_text(
        json.dumps(dict(params=params, rows=rows, selection=selection), allow_nan=False)
    )


if __name__ == "__main__":
    main()
