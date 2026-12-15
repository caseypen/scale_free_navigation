"""Randomized, blocked controller latency and first-command agreement.

Each measurement uses an actual shared simulator observation. Planner state is
reset *outside* the timer, including the RNG, but the previous executed command
and physical state are preserved. This complements, never replaces, timings
with the controller's own history in study_latency.
"""

import argparse
import csv
import gzip
import json
import os
import platform
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from examples.study_latency import _stats, budget_specs
from scale_free_nav import DEFAULT_CHECKPOINT, HOLDOUTS, native
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.evaluation import Planner, Trial
from scale_free_nav.study.sensing import TrackSensor

COURSES = (
    "fast_cut_in",
    "crossing",
    "right_angle",
    "barn_static",
    "dyna_barn_mixed",
    "gate_bend",
    "gate_split",
    "gate_slalom",
)


@dataclass
class Snapshot:
    trial: Trial
    step: int
    inner: SimpleNamespace
    nav: object
    model: object


def snapshots(start, n, courses=COURSES, exact=False):
    """Use one reference distribution from both an analytic and a neural policy."""
    native.enable()
    env = CapabilityEnv("lidar_vel")
    try:
        for j in range(n):
            for course in courses:
                sensor = "tracked" if course.startswith("gate") else "visible"
                if exact:
                    sensor = "exact_" + sensor
                for split in HOLDOUTS:
                    source = "cold" if j % 2 == 0 else "s1_gate"
                    trial = Trial(course, split, start + j, source, sensor)
                    env.reset(
                        seed=trial.seed, options={"course": course, "split": split}
                    )
                    inner = env._episode
                    obs_sensor = TrackSensor(sensor, 0, trial.seed)
                    expert = Planner(trial, str(DEFAULT_CHECKPOINT))
                    episode = []
                    while True:
                        nav = obs_sensor.observe(inner, inner.navigation_observation())
                        state = SimpleNamespace(
                            footprint=inner.footprint,
                            footprint_width=inner.footprint_width,
                            previous=inner.previous.copy(),
                            dt=inner.dt,
                            min_linear_command=inner.min_linear_command,
                            drive=SimpleNamespace(parameters=inner.drive.parameters),
                        )
                        episode.append(
                            Snapshot(
                                trial,
                                inner._steps,
                                state,
                                deepcopy(nav),
                                inner.drive.model,
                            )
                        )
                        act, _ = expert.act(inner, nav, inner.drive.model)
                        _, _, term, trunc, _ = env.step(act)
                        if term or trunc:
                            break
                    for ix in np.unique(np.linspace(0, len(episode) - 1, 4, dtype=int)):
                        yield episode[ix]
    finally:
        env.close()


def specs(bc):
    methods = [
        ("cold64", "cold", 64, DEFAULT_CHECKPOINT),
        ("field_gate", "field_gate", 64, DEFAULT_CHECKPOINT),
        ("flow_gate", "s1_gate", 64, DEFAULT_CHECKPOINT),
        ("bc_gate", "s1_gate", 64, bc),
        ("hybrid", "hybrid", 64, DEFAULT_CHECKPOINT),
    ]
    out = [(engine, *m) for engine in native.BACKENDS for m in methods]
    out.extend(
        ("compiled", f"cold{n}", "cold", n, DEFAULT_CHECKPOINT)
        for n in (96, 128, 192, 256, 384, 512)
    )
    return out


def measure(snap, spec, salt):
    backend, label, policy, n, ckpt = spec
    native.configure(backend)
    trial = replace(snap.trial, policy=policy, samples=n, planner_seed=salt)
    planner = Planner(trial, str(ckpt))
    start = perf_counter_ns()
    u, used = planner.act(snap.inner, snap.nav, snap.model)
    dt = (perf_counter_ns() - start) / 1e6
    return dict(
        backend=backend,
        method=label,
        course=trial.course,
        split=trial.split,
        seed=trial.seed,
        source=snap.trial.policy,
        step=snap.step,
        salt=salt,
        rays=len(snap.nav.points),
        slow_polygon=int(snap.inner.footprint._rectangle is None),
        used_s2=int(used),
        v=float(u[0]),
        w=float(u[1]),
        milliseconds=dt,
    )


def summarize(rows):
    groups = defaultdict(list)
    ref = {}

    def key(r):
        return tuple(
            r[k] for k in ("method", "course", "split", "seed", "step", "salt")
        )

    for r in rows:
        groups[r["backend"], r["method"]].append(r)
        if r["backend"] == "reference":
            if key(r) in ref:
                raise ValueError("Duplicate reference")
            ref[key(r)] = r
    result = {}
    for (engine, label), g in sorted(groups.items()):
        ms = [r["milliseconds"] for r in g]
        result[f"{engine}/{label}"] = entry = dict(
            **_stats(ms), s2=float(np.mean([r["used_s2"] for r in g]))
        )
        if key(g[0]) in ref:
            refs = [ref[key(r)] for r in g]
            errors = np.array(
                [
                    max(abs(r[a] - rr[a]) for a in ("v", "w"))
                    for r, rr in zip(g, refs, strict=True)
                ]
            )
            entry.update(
                max_error=float(errors.max()),
                differs_at_1e6=int(np.sum(errors > 1e-6)),
                switches_differ=sum(
                    int(r["used_s2"] != rr["used_s2"])
                    for r, rr in zip(g, refs, strict=True)
                ),
                speedup_mean=float(
                    np.mean([r["milliseconds"] for r in refs]) / np.mean(ms)
                ),
            )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bc", type=Path, default=Path("runs/study/ft_bc/s31.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=862000)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--cost-only", action="store_true")
    args = p.parse_args()
    if min(args.n, args.repeats) < 1:
        p.error("positive counts required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=False, parents=True)
    data = list(snapshots(args.start, args.n, exact=args.cost_only))
    methods = (
        [("compiled", *spec) for spec in budget_specs(args.bc)]
        if args.cost_only
        else specs(args.bc)
    )
    rng = np.random.default_rng(14)
    print("snapshots", len(data), flush=True)
    for i in range(5):
        for spec in methods:
            measure(data[i % len(data)], spec, i)
    rows = []
    order = list(range(len(data))) * args.repeats
    rng.shuffle(order)
    for i, case in enumerate(order):
        salt = 450000 + i
        for j in rng.permutation(len(methods)):
            rows.append(measure(data[case], methods[j], salt))
        if (i + 1) % 48 == 0:
            print(f"{i + 1}/{len(order)}", flush=True)
    with gzip.open(args.out / "steps.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        snapshots=len(data),
        exact_sensor=args.cost_only,
        repeats=args.repeats,
        torch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        affinity=sorted(os.sched_getaffinity(0)),
        seed=args.start,
        n=args.n,
        threads=torch.get_num_threads(),
        sha256={
            k: sha256(Path(path).read_bytes()).hexdigest()
            for k, path in (("bc", args.bc), ("flow", DEFAULT_CHECKPOINT))
        },
    )
    stats = summarize(rows)
    for k, d in stats.items():
        print(
            f"{k:25s} mean={d['mean_ms']:.3f} p95={d['p95_ms']:.3f} max_error={d.get('max_error')}"
        )
    (args.out / "summary.json").write_text(
        json.dumps(dict(meta=meta, stats=stats), indent=2)
    )


if __name__ == "__main__":
    main()
