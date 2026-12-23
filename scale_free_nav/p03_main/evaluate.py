"""Screen only the seen-factorial development set until the checkpoint lock."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from examples.p03_models import P03RepresentationPolicy

from scale_free_nav import Capability
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.sensing import TrackSensor

from .core import (
    ARMS,
    CELLS,
    CFG,
    COURSES,
    ROOT,
    SEEDS,
    checksum,
    digest,
    factorial,
    held,
    init,
    inputs,
    save_json,
)
from .train import CHECKS, PILOT


def manifest(test):
    prefix = "test" if test else "development"
    n = CFG["blocks" if test else "development_blocks"]
    cases = []
    for block in range(n):
        caps = factorial(CFG[prefix + "_rng_root"], block)
        for j, course in enumerate(COURSES):
            seed = (6010000 if test else 5010000) + 10 * block + j
            for k in CELLS if test else CELLS[:3]:
                cap = caps[k]
                assert held(cap.braking, cap.linear_lag) == (test and k == CELLS[-1])
                cases.append(
                    {
                        "course": course,
                        "block": block,
                        "cell": k,
                        "layout": seed,
                        "cap": vars(cap),
                    }
                )
    return cases


def model_file(arm, seed, it):
    return (
        ROOT
        / ("pilot" if seed == PILOT else "formal")
        / f"{arm}{seed}"
        / ("bc.pt" if not it else f"ema_{it}.pt")
    )


@lru_cache(4)
def policy(path):
    return P03RepresentationPolicy.load(path, device="cpu")


@lru_cache(1)
def sim():
    return CapabilityEnv("lidar_vel")


def scene_hash(w, cap):
    return digest(
        [
            w.robot.state.tolist(),
            w.robot.goal.tolist(),
            w.drive.velocity.tolist(),
            [v for k, v in vars(cap).items() if k not in ("braking", "linear_lag")],
            w.dt,
            w.max_steps,
            w.footprint._start.tolist(),
            w.min_linear_command,
            [
                [
                    x.geometry.wkb_hex,
                    x.velocity_xy.tolist() if not x.static else None,
                    x.goal.tolist() if not x.static else None,
                ]
                for x in w.simulator.obstacle_list
            ],
        ]
    )


@torch.inference_mode()
def episode(job):
    arm, seed, it, case = job
    net = policy(model_file(arm, seed, it))
    assert net.rep == arm
    cap = Capability(**case["cap"])
    env = sim()
    env.reset(
        seed=case["layout"],
        options={
            "course": case["course"],
            "capability": cap,
            "min_linear_command": -1.0,
            "command_delay_steps": 0,
        },
    )
    w = env._episode
    assert w.drive.model == cap.drive_parameters().dimensionless()
    sensor = TrackSensor("exact_visible", 0, case["layout"])
    sweep = SweepLog(w, 256)
    scene = scene_hash(w, cap)
    trace = []
    min_gap = np.inf
    while True:
        nav = sensor.observe(w, w.navigation_observation())
        start = perf_counter()
        m, f, a = inputs(
            arm,
            w.drive.model,
            w.footprint,
            nav,
            w.footprint_width,
            w.dt,
            w.previous,
            -1.0,
        )
        u = net.propose_chunk(m, a, f, min_linear_command=-1.0)[0][0]
        ms = 1e3 * (perf_counter() - start)
        _, _, term, trunc, info = env.step(u)
        sweep.record(w)
        gap = (
            min(
                w.robot.geometry.distance(b.geometry) for b in w.simulator.obstacle_list
            )
            / cap.length
        )
        min_gap = min(gap, min_gap)
        trace.append([*sweep.states[-2], *u, *w.previous, gap, ms])
        if term or trunc:
            break
    sw = sweep.finish(min_gap)
    outcome = (
        "collision"
        if info["collision"]
        else "timeout"
        if not info["is_success"]
        else "strict"
        if sw["swept_lo_L"] >= 0.025
        else "low_margin"
    )
    trace = np.asarray(trace, dtype=np.float64)
    brake = np.flatnonzero(trace[:, 5] < trace[:, 3] - 0.15)
    row = {
        **case,
        "arm": arm,
        "seed": seed,
        "iteration": it,
        "scene": scene,
        "capability": digest(case["cap"]),
        "strict": int(outcome == "strict"),
        "collision": int(outcome == "collision"),
        "outcome": outcome,
        "dt": w.dt,
        "steps": len(trace),
        "p50_ms": float(np.median(trace[:, -1])),
        "p95_ms": float(np.percentile(trace[:, -1], 95)),
        "first_brake_step": int(brake[0]) if brake.size else None,
        **sw,
    }
    return row, trace


def evaluate(arm, seed, it, test, pool, cases, hashes=None):
    name = "test" if test else "development"
    path = ROOT / name / f"{arm}{seed}_{it}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    weight = checksum(model_file(arm, seed, it))
    if test:
        assert seed in SEEDS and it in (0, 86)
        assert hashes[f"{arm}{seed}_{it}"] == weight
    if path.is_file():
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        assert len(rows) == len(cases) and all(r["weight"] == weight for r in rows)
        assert path.with_suffix(".npz").exists()
        assert all({k: r[k] for k in c} == c for r, c in zip(rows, cases, strict=True))
    else:
        start = perf_counter()
        rows, traces = [], []
        for row, t in pool.map(episode, [(arm, seed, it, c) for c in cases]):
            rows.append({**row, "weight": weight})
            traces.append(t)
        assert checksum(model_file(arm, seed, it)) == weight
        np.savez_compressed(
            path.with_suffix(".npz"),
            steps=np.concatenate(traces),
            offsets=np.cumsum([0] + [len(t) for t in traces]),
        )
        tmp = path.with_suffix(".part")
        tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        tmp.replace(path)
        print(path.name, "seconds", round(perf_counter() - start, 2), flush=True)
    print(path.name, len(rows), Counter(r["outcome"] for r in rows), flush=True)
    return rows


def check_pairing(rows, expected):
    scenes = {}
    caps = {}
    keys = set()
    for r in rows:
        key = tuple(
            r[k] for k in ("arm", "seed", "iteration", "block", "course", "cell")
        )
        assert key not in keys
        keys.add(key)
        base = r["block"], r["course"]
        assert scenes.setdefault(base, r["scene"]) == r["scene"]
        assert (
            caps.setdefault((r["block"], r["cell"]), r["capability"]) == r["capability"]
        )
    assert len(keys) == expected and len(set(scenes.values())) == len(scenes)


def run(mode, workers, until, seeds=None):
    test = mode == "test"
    cases = manifest(test)
    hashes = None
    if test:
        assert until == 86
        freeze = json.loads((ROOT / "freeze.json").read_text())
        assert freeze["cases_sha256"] == digest(cases)
        hashes = json.loads((ROOT / "weight_lock.json").read_text())["weights"]
    seeds = [PILOT] if mode == "pilot" else (seeds or SEEDS)
    times = [0, 86] if test else [i for i in CHECKS if i <= until]
    init()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for seed in seeds:
            for it in times:
                for arm in ARMS:
                    rows += evaluate(arm, seed, it, test, pool, cases, hashes)
    check_pairing(rows, len(seeds) * len(ARMS) * len(times) * len(cases))
    if mode == "pilot":
        verdict = {}
        for arm in ARMS:

            def select(it, arm=arm):
                return [r for r in rows if r["arm"] == arm and r["iteration"] == it]

            bc = select(0)
            verdict[arm] = {}
            for it in times:
                x = select(it)
                verdict[arm][it] = {
                    "strict": sum(r["strict"] for r in x),
                    "collision": sum(r["collision"] for r in x),
                    "bc_success_to_collision": sum(
                        a["strict"] * b["collision"] for a, b in zip(bc, x, strict=True)
                    ),
                }
        flag = any(
            v[0]["strict"] > v[10]["strict"] and v[0]["collision"] < v[10]["collision"]
            for v in verdict.values()
        )
        print(verdict, "continue", flag, flush=True)
        save_json(
            ROOT / f"pilot_{until}.json",
            {"continue": flag, "result": verdict, "cases_sha256": digest(cases)},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "development", "test"])
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--until", type=int, default=86, choices=[10, 86])
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    args = p.parse_args()
    run(args.mode, args.workers, args.until, args.seeds)
