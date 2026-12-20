"""Step 4: Occlusion-Aware Blind-Corner Defense & Unbiased Randomized Benchmark.

Evaluates the dimensionless LiDAR occlusion-frontier HOCBF peeking guard across:
  1. turns_visible    : Original IR-SIM gate_bend/slalom/split under exact_visible (72 eps, same seeds as P1/P2)
  2. blind_rand_occ   : Unbiased randomized approach (1.4-5.25L) + independent crossing phase, hidden mover (72 eps)
  3. blind_rand_empty : Exact paired 50% empty-intersection control (same walls/lengths, 0 movers, 72 eps)
  4. clear_corridor   : Continuous straight corridor with NO blind opening (48 eps -> verifies 0% slowdown!)
  5. turns_tracked    : Zero-regression check under exact_tracked (72 eps)
  6. narrow_cutin     : Zero-regression check on tight static/dynamic courses (96 eps)
  7. magrobot         : Zero-regression check on zero-shot 6 mm MagRobot 7 stress scenarios (56 eps)

Groups (all zero-retraining on frozen vfg_gru_s31.pt + P1_hocbf_full + C++17 F2^proj + Tier-1/2):
  - Base_no_occ     : No occlusion guard
  - Naive_slow_cap  : Negative control (naive global speed cap <= 0.35 everywhere)
  - Step4_occ_28    : Scale-free LiDAR occlusion-frontier HOCBF guard (v_peek=0.28, buf=0.45L)
  - Step4_occ_22    : Tighter blind-corner peeking guard (v_peek=0.22, buf=0.55L)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import random
from time import perf_counter
import warnings
import numpy as np
import torch

from scale_free_nav import HOLDOUTS, ScaleFreeMPPIConfig, native
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    STRESS_SCENARIOS,
    make_magrobot_stress_env,
)
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.statistics import cluster_estimate
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

DEFAULT_VFG_CKPT = Path("runs/study/sr_unified/vfg_gru_s31.pt")


@dataclass(frozen=True)
class OccGroup:
    group_id: str
    use_occ: bool
    v_peek: float = 0.28
    peek_buf: float = 0.45
    naive_cap: float | None = None


GROUPS = (
    OccGroup("Base_no_occ",    False),
    OccGroup("Naive_slow_cap", False, naive_cap=0.35),
    OccGroup("Step4_occ_28",   True,  v_peek=0.28, peek_buf=0.45),
    OccGroup("Step4_occ_22",   True,  v_peek=0.22, peek_buf=0.55),
)


@dataclass(frozen=True)
class OccJob:
    sim: str
    bucket: str
    course: str
    split: str
    seed: int
    sensor: str
    hw_lo: float
    hw_hi: float
    ckpt: str
    cfg: OccGroup


_ENV: CapabilityEnv | None = None


def _worker_init():
    global _ENV
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=2)
def _load_vfg(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def _run_irsim(job: OccJob) -> dict:
    env = _ENV
    assert env is not None
    env.reset(
        seed=job.seed,
        options={
            "course": job.course,
            "split": job.split,
            "half_width_range": (job.hw_lo, job.hw_hi),
            "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model = inner.drive.model
    fp = inner.footprint
    vmin = inner.min_linear_command
    pol = _load_vfg(job.ckpt)
    g = job.cfg
    fkw = {"backup_model": "projected_cbf"}

    ctrl = UnifiedScaleFreeController(
        pol,
        mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
        seed=job.seed + 7_100_000,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=True,
        use_learned_frontier=True,
        enable_goal_lead=True,
        gate_mode="tier1_tier2",
        field_kwargs=fkw,
        use_s15_projection=True,
        s15_cbf_rate="hocbf",
        s15_dt_hold=0.80,
        s15_hocbf_scale=0.85,
        s15_cbf_margin=0.025,
        s15_verify_mode="full",
        use_occlusion_guard=g.use_occ,
        occ_v_peek=g.v_peek,
        occ_peek_buffer_L=g.peek_buf,
    )
    sensor = TrackSensor(job.sensor, 0, job.seed)
    sweep = SweepLog(inner, 256)
    latencies = []
    gap = float("inf")
    impact = None

    while True:
        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        t0 = perf_counter()
        obs = network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, backup_model="projected_cbf",
        )
        act, _ = ctrl.act(
            obs, model, fp, nav,
            aspect=inner.footprint_width,
            min_linear_command=vmin,
            prev_u=inner.previous,
            dt_star=inner.dt,
        )
        if g.naive_cap is not None and act[0] > g.naive_cap:
            act = act.copy()
            act[0] = g.naive_cap
        latencies.append((perf_counter() - t0) * 1000.0)
        _, _, term, trunc, info = env.step(act)
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            if info["collision"] and inner.robot.geometry.intersects(b.geometry):
                impact = "static" if b.static else "moving"
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    n_steps = inner._steps
    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return dict(
        sim="irsim", bucket=job.bucket, course=job.course, split=job.split, seed=job.seed,
        sensor=job.sensor, group_id=g.group_id, outcome=outcome, impact=impact,
        steps=n_steps, time_star=float(n_steps * inner.dt),
        s2_rate=float(ctrl.s2_triggers / max(1, n_steps)),
        occ_rate=float(ctrl.occ_triggers / max(1, n_steps)),
        swept_free=bool(sw["swept_lo_L"] > 0.0),
        swept_strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
    )


def _run_magrobot(job: OccJob) -> dict:
    sc = STRESS_SCENARIOS[job.course]
    g = job.cfg
    vel_mode = "scan_arc" if not sc["is_static"] else "known"
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"], robot_scale=sc["robot_scale"],
        delay=sc["delay"], env_type=sc["env_type"], dynamic_goal=sc.get("dynamic_goal", False),
    )
    ctrl = FlowMicroController(
        job.ckpt, kind="vfg_full", vel_mode=vel_mode, seed=job.seed,
        matched_screen=True, transfer=True, gate_mode="tier1_tier2",
        field_kwargs={"backup_model": "projected_cbf"},
    )
    u_ctrl = ctrl.ctrl
    u_ctrl.use_s15_projection = True
    u_ctrl.s15_cbf_rate = "hocbf"
    u_ctrl.s15_dt_hold = 0.80
    u_ctrl.s15_hocbf_scale = 0.85
    u_ctrl.s15_cbf_margin = 0.025
    u_ctrl.s15_verify_mode = "full"
    u_ctrl.use_occlusion_guard = g.use_occ
    u_ctrl.occ_v_peek = g.v_peek
    u_ctrl.occ_peek_buffer_L = g.peek_buf

    try:
        random.seed(job.seed)
        obs, _ = env.reset(
            seed=job.seed, obstacle_num=sc["obstacle_num"], dynamic_goal=sc.get("dynamic_goal", False)
        )
        dt_star = float(env.dt / (env.robot_length / 2.0))
        ms = []
        for _ in range(env.max_episode_steps):
            t0 = perf_counter()
            act = ctrl.predict(obs, env)
            if g.naive_cap is not None:
                # MagRobot action[0] is in [-1, 1] mapping [0, MAX_V] -> scale cap cleanly
                cap_norm = 2.0 * g.naive_cap - 1.0
                if act[0] > cap_norm:
                    act = np.array([cap_norm, act[1]], dtype=float)
            ms.append((perf_counter() - t0) * 1000.0)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        outcome = "collision" if trunc else ("success" if info["is_success"] else "timeout")
        n_steps = len(ms)
        return dict(
            sim="magrobot", bucket=job.bucket, course=job.course, split="mag", seed=job.seed,
            sensor=vel_mode, group_id=g.group_id, outcome=outcome,
            impact=("static" if sc["is_static"] else "moving") if outcome == "collision" else None,
            steps=n_steps, time_star=float(n_steps * dt_star),
            s2_rate=float(u_ctrl.s2_triggers / max(1, n_steps)),
            occ_rate=float(u_ctrl.occ_triggers / max(1, n_steps)),
            swept_free=outcome != "collision", swept_strict=outcome == "success",
            p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        )
    finally:
        env.close()


def run_job(job: OccJob) -> dict:
    return _run_magrobot(job) if job.sim == "magrobot" else _run_irsim(job)


def build_jobs(n_seeds: int, ckpt: str) -> list[OccJob]:
    jobs = []
    splits = tuple(HOLDOUTS.keys())
    # 1. Original turns_visible & turns_tracked (exact same seeds as P1/P2)
    for s in range(730000, 730000 + n_seeds):
        for sp in splits:
            for c in ("gate_bend", "gate_slalom", "gate_split"):
                for bkt, sens in (("turns_visible", "exact_visible"), ("turns_tracked", "exact_tracked")):
                    for g in GROUPS:
                        jobs.append(OccJob("irsim", bkt, c, sp, s, sens, 0.39, 0.46, ckpt, g))
    # 2. Unbiased randomized blind-corner (50% occupied + 50% empty) + clear corridor
    for s in range(740000, 740000 + n_seeds * 3):
        for sp in splits:
            for bkt, c in (("blind_rand_occ", "blind_rand_occ"), ("blind_rand_empty", "blind_rand_empty")):
                for g in GROUPS:
                    jobs.append(OccJob("irsim", bkt, c, sp, s, "exact_visible", 0.39, 0.46, ckpt, g))
    for s in range(741000, 741000 + n_seeds * 2):
        for sp in splits:
            for g in GROUPS:
                jobs.append(OccJob("irsim", "clear_corridor", "clear_corridor", sp, s, "exact_visible", 0.39, 0.46, ckpt, g))
    # 3. Narrow static + cut-in zero-regression
    for s in range(731000, 731000 + n_seeds):
        for sp in splits:
            for c, hw in (
                ("right_angle", (0.36, 0.40)),
                ("braking_turn", (0.36, 0.40)),
                ("fast_cut_in", (0.39, 0.46)),
                ("dyna_barn_mixed", (0.39, 0.46)),
            ):
                for g in GROUPS:
                    jobs.append(OccJob("irsim", "narrow_cutin", c, sp, s, "exact_tracked", hw[0], hw[1], ckpt, g))
    # 4. Zero-shot MagRobot 7 stress scenarios
    mag_courses = ("static_1x", "delay02", "scale_1.5x", "square_1x", "dynamic_1x_scandiff", "vessel_subgoal", "maze_subgoal")
    for s in range(732000, 732000 + max(8, n_seeds)):
        for c in mag_courses:
            for g in GROUPS:
                jobs.append(OccJob("magrobot", "magrobot", c, "mag", s, "scan_arc", 0.0, 0.0, ckpt, g))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_VFG_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/step4_occlusion"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    jobs = build_jobs(a.n_seeds, str(a.ckpt))
    print(f"[Step 4 Occlusion] Running {len(jobs)} paired episodes on {a.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.map(run_job, jobs, chunksize=8), 1):
            rows.append(res)
            if i % 400 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter()-t0:.1f}s)", flush=True)

    with (a.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    by_bk = defaultdict(list)
    for r in rows:
        by_bk[(r["bucket"], r["group_id"])].append(r)
        if r["bucket"] in ("turns_visible", "blind_rand_occ"):
            by_bk[("ALL_BLIND_MOVER", r["group_id"])].append(r)
        by_bk[("ALL", r["group_id"])].append(r)

    summary = {}
    for (bkt, gid), rs in sorted(by_bk.items()):
        clusters = np.array([r["seed"] for r in rs])
        sr = cluster_estimate([float(r["outcome"] == "success") for r in rs], clusters, n_boot=2000)
        cr = cluster_estimate([float(r["outcome"] == "collision") for r in rs], clusters, n_boot=2000)
        st = cluster_estimate([float(r["swept_strict"]) for r in rs], clusters, n_boot=2000)
        s2 = cluster_estimate([float(r["s2_rate"]) for r in rs], clusters, n_boot=2000)
        occ_r = float(np.mean([r["occ_rate"] for r in rs]))
        succ_t = [r["time_star"] for r in rs if r["outcome"] == "success"]
        t_mean = float(np.mean(succ_t)) if succ_t else float(np.mean([r["time_star"] for r in rs]))
        summary[f"{bkt}|{gid}"] = dict(
            n=len(rs),
            sr=round(sr["point"], 4), sr_ci=[round(sr["lo"], 4), round(sr["hi"], 4)],
            cr=round(cr["point"], 4),
            swept_strict=round(st["point"], 4),
            s2_rate=round(s2["point"], 4),
            occ_rate=round(occ_r, 4),
            time_star_succ=round(t_mean, 2),
            p50_ms=round(float(np.median([r["p50_ms"] for r in rs])), 3),
        )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))

    order_bkts = (
        "turns_visible", "blind_rand_occ", "blind_rand_empty", "clear_corridor",
        "ALL_BLIND_MOVER", "turns_tracked", "narrow_cutin", "magrobot", "ALL",
    )
    print(f"\n=== Step 4 Occlusion-Aware Summary ({perf_counter()-t0:.1f}s) ===")
    for bkt in order_bkts:
        print(f"\n--- {bkt} ---")
        for g in GROUPS:
            v = summary[f"{bkt}|{g.group_id}"]
            print(
                f"  {g.group_id:15s} | SR={v['sr']*100:5.1f}% CR={v['cr']*100:4.1f}% "
                f"Strict={v['swept_strict']*100:5.1f}% | S2={v['s2_rate']*100:5.1f}% "
                f"OccTrig={v['occ_rate']*100:4.1f}% | T*={v['time_star_succ']:5.2f} | p50={v['p50_ms']:5.2f}ms"
            )


if __name__ == "__main__":
    main()
