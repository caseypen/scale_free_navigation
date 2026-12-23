"""Collect one joint A/B-prime/C table per domain, with all attempts accounted for."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from time import monotonic

import numpy as np
from examples.p03_collect import _concat_chunks, _pack_ep, _save_domain, _subsample_nav
from examples.study_theory_v2_p3_unified import OCC_PEEK_BUF, OCC_V_PEEK, v2_mppi_cfg

from scale_free_nav import (
    ScaleFreeModalMPPI,
    apply_occlusion_peeking_guard,
    detect_occlusion_frontiers,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor

from .core import (
    CELLS,
    CFG,
    COURSES,
    DOMAINS,
    ROOT,
    barn,
    checksum,
    digest,
    encode,
    factorial,
    init,
    save_json,
    synthetic,
    train_cap,
    train_check,
)

CROSS = ("fast_cut_in", "dyna_barn", "gate_sync", "blind_rand_occ")
DATA = ROOT / "data"


@lru_cache(None)
def environment(ir):
    return CapabilityEnv("lidar_vel") if ir else barn("mix")


def ir_spec(d, i, seed):
    if d == 2:
        cell = CELLS[(i // 6) % 3]
        return (
            COURSES[i % 3],
            cell,
            float((i // 3) % 2 - 1),
            factorial(480011, i // 18 * 6 + i % 6)[cell],
        )
    return CROSS[i % 4], "mixed", float((i // 4) % 2 - 1), train_cap(seed, ir=True)


def attempt(job):
    d, i = job
    seed = 4010000 + 10000 * d + i
    ir = d in (2, 3)
    cell = "mixed"
    if ir:
        course, cell, mv, cap = ir_spec(d, i, seed)
        env = environment(True)
        env.reset(
            seed=seed,
            options={"capability": cap, "course": course, "min_linear_command": mv},
        )
        w = env._episode
        drive, fp, aspect, dt, limit = (
            w.drive.model,
            w.footprint,
            w.footprint_width,
            w.dt,
            w.max_steps,
        )
        sensor = TrackSensor("exact_visible", 0, seed)
    elif d == 1:
        cap = train_cap(seed)
        w = environment(False)
        w.reset(seed=seed, options={"capability": cap})
        drive, fp, aspect, dt, limit = (
            w._drive,
            w._fp,
            w._aspect,
            w._dt_star,
            w._max_steps,
        )
        course, mv = w._mode, w._min_v
    else:
        w, cap = synthetic(seed)
        drive, fp, aspect, dt, limit = w.drive, w.fp, w.aspect, w.dt, w.max_steps
        course, mv = "moving", w.min_v
    train_check(cap)
    train_check(drive)
    assert drive == cap.drive_parameters().dimensionless()
    row = {
        "domain": d,
        "seed": seed,
        "course": course,
        "cell": cell,
        "min_v": mv,
        "cap": vars(cap),
        "executed": vars(drive),
        "vertices": fp._start.tolist(),
        "dt": float(dt),
        "aspect": float(aspect),
        "frames": 0,
    }
    guide = LocalGeodesicGuidance(enable_goal_lead=(d == 1))
    teacher = ScaleFreeModalMPPI(
        v2_mppi_cfg(0.0, dt, conformal=False), seed=seed + 41291
    )
    frames, actions = [], []
    warm = None
    min_gap = float("inf")
    arrived = collision = False
    for _ in range(int(limit)):
        if ir:
            obs = sensor.observe(w, w.navigation_observation())
            assert np.allclose(obs.safety_clearance, 0.025)
            nav = _subsample_nav(obs, 32)
            dense = replace(obs, safety_clearance=obs.safety_clearance + 0.045)
            prev = w.previous
        elif d == 1:
            dense = w._last_nav_dense
            nav, prev = _subsample_nav(dense, 32), w._previous
        else:
            nav, dense, prev = w.scan(32), w.scan(96), w.previous
        if not frames:
            row["initial_hash"] = digest(
                [
                    nav.points.tolist(),
                    nav.goal.tolist(),
                    nav.velocity.tolist(),
                    nav.obstacle_velocity.tolist(),
                    fp._start.tolist(),
                ]
            )
        frames.append(encode("all", drive, fp, nav, aspect, dt, prev, mv))
        goal = None
        if d != 4:
            target = guide.observe(
                dense, turn_rate=drive.turn, aspect=aspect, dt_star=dt
            )
            if d == 2:
                target = guide.query().guide_goal
            if not np.allclose(target, dense.goal):
                goal = target
        plan = teacher.solve(
            drive,
            fp,
            dense,
            min_linear_command=mv,
            prev_u=prev,
            warm_start=warm,
            dt_sim_star=dt,
            guide_goal=goal,
        )
        kw = {
            "dt_sim_star": dt,
            "min_linear_command": mv,
            "extra_candidates": plan["candidate_actions"],
        }
        u = teacher.certify_action_with_brake(drive, fp, dense, plan["action"], **kw)[0]
        if ir:
            occ = detect_occlusion_frontiers(
                drive,
                fp,
                dense,
                dt_hold=dt,
                v_peek=OCC_V_PEEK,
                peek_buffer_L=OCC_PEEK_BUF,
                hocbf_scale=0.85,
            )
            u = apply_occlusion_peeking_guard(
                u, occ, v_cur=float(dense.velocity[0]), min_linear_command=mv
            )[0]
            u = teacher.certify_action_with_brake(drive, fp, dense, u, **kw)[0]
        warm = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        actions.append(np.asarray(u, dtype=np.float32))
        if d == 4:
            arrived, collision, clr = w.step(u)
        else:
            _, _, term, trunc, info = (env if ir else w).step(u)
            arrived, collision = info["is_success"], info["collision"]
            clr = info["clearance"] if ir else w.min_gap
        min_gap = min(min_gap, float(clr))
        if arrived or collision or (d != 4 and (term or trunc)):
            break
    outcome = (
        "collision"
        if collision
        else "timeout"
        if not arrived
        else "low_margin"
        if ir and min_gap < 0.020
        else "short"
        if len(frames) < 8
        else "keep"
    )
    pk = _pack_ep(frames, actions, seed) if outcome == "keep" else None
    row.update(
        outcome=outcome, steps=len(actions), frames=0 if pk is None else len(pk[0])
    )
    return row, pk


def collect(d, workers):
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / (DOMAINS[d - 1] + ".npz")
    if out.exists():
        raise FileExistsError(out)
    n = CFG["bc_attempts"][d - 1]
    start = monotonic()
    chunks = []
    outcomes = Counter()
    with (
        ProcessPoolExecutor(workers) as pool,
        out.with_suffix(".jsonl").open("w") as log,
    ):
        for j, (row, pk) in enumerate(pool.map(attempt, [(d, i) for i in range(n)]), 1):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            outcomes[row["outcome"]] += 1
            if pk is not None:
                chunks.append(pk)
            if j % 50 == 0:
                print(d, j, n, outcomes, round(monotonic() - start, 1), flush=True)
    data = _concat_chunks(chunks)
    tmp = out.with_suffix(".part.npz")
    _save_domain(tmp, data)
    tmp.replace(out)
    meta = {
        "attempts": n,
        "counts": outcomes,
        "frames": len(data[0]),
        "elapsed": monotonic() - start,
        "sha256": checksum(out),
    }
    save_json(out.with_suffix(".json"), meta)
    print(out, meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", type=int, nargs="+", choices=range(1, 5))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    init()
    for d in args.domains:
        if args.smoke:
            row, pk = attempt((d, 0))
            print(
                d,
                row["initial_hash"],
                row["steps"],
                row["outcome"],
                digest(pk[5].tolist()) if pk is not None else None,
                flush=True,
            )
        else:
            collect(d, args.workers)
