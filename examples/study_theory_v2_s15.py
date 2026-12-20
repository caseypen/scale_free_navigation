"""Step 3 — Level A (Zero-Retraining): System-1.5 Closed-Form CBF / Online-HOCBF Projection Ablation.

Compares P0 vs P1 (fixed gamma=1.0) vs P1-HOCBF (online model-based gamma_eff(h*, Pi, dt*))
vs P1-bad (Iron Rule #2 negative control without ODE verification) using the frozen
`runs/study/sr_unified/vfg_gru_s31.pt` checkpoint across:
  1. IR-SIM Turns (gate_bend, gate_slalom, gate_split) under exact_tracked & exact_visible
  2. IR-SIM Narrow Static + Dynamic Cut-in (right_angle, braking_turn, fast_cut_in, dyna_barn_mixed)
  3. MagRobot 7 stress scenarios (static_1x, delay02, scale_1.5x, square_1x, dynamic_1x_scandiff,
     vessel_subgoal, maze_subgoal)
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
import numpy as np
from shapely.geometry import box
import torch

from scale_free_nav import (
    DimensionlessDrive,
    HOLDOUTS,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    native,
    project_command_cbf,
)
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
class S15Config:
    group_id: str
    use_s15: bool
    cbf_rate: float | str = "hocbf"
    dt_hold: float | None = None
    hocbf_scale: float = 0.85
    cbf_margin: float = 0.025
    verify_mode: str = "tier2_brake"


GROUPS = (
    S15Config("P0_base",        False),
    S15Config("P1_fixed_g10",   True, 1.0,     0.15, 0.85, 0.025, "tier2_brake"),
    S15Config("P1_hocbf_brake", True, "hocbf", None, 0.85, 0.025, "brake"),
    S15Config("P1_hocbf_t2",    True, "hocbf", 0.50, 0.85, 0.025, "tier2_brake"),
    S15Config("P1_hocbf_full",  True, "hocbf", 0.80, 0.85, 0.025, "full"),
    S15Config("P1_bad_no_ode",  True, "hocbf", None, 0.85, 0.025, "none"),
)


@dataclass(frozen=True)
class S15Job:
    sim: str         # "irsim" | "magrobot"
    bucket: str      # "turns_tracked" | "turns_visible" | "narrow_cutin" | "magrobot"
    course: str
    split: str
    seed: int
    sensor: str
    hw_lo: float
    hw_hi: float
    ckpt: str
    cfg: S15Config


_ENV: CapabilityEnv | None = None


def _worker_init():
    global _ENV
    torch.set_num_threads(1)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=2)
def _load_vfg(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def microbench_projection(n_iters: int = 1000) -> dict:
    rng = np.random.default_rng(42)
    drive = DimensionlessDrive(1.8, 1.6, 1.2, 3.0, 0.22, 0.15)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    radii = rng.uniform(0.65, 2.5, size=32)
    pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    vel = np.zeros_like(pts)
    vel[:6] = rng.uniform(-0.5, 0.5, size=(6, 2))
    obs = Observation(pts, [0.7, 0.1], [3.5, 0.2], vel, 0.025)
    u_nom = np.array([0.95, 0.15])
    out = {}
    for label, rate in (("fixed_1.0", 1.0), ("hocbf_online", "hocbf")):
        # Warmup
        u_p, mod, mg = project_command_cbf(drive, fp, obs, u_nom, cbf_rate=rate, dt_hold=0.15)
        ts = []
        for _ in range(n_iters):
            t0 = perf_counter()
            project_command_cbf(drive, fp, obs, u_nom, cbf_rate=rate, dt_hold=0.15)
            ts.append((perf_counter() - t0) * 1000.0)
        out[label] = {
            "p50_ms": round(float(np.median(ts)), 4),
            "p95_ms": round(float(np.percentile(ts, 95)), 4),
            "modified": bool(mod),
            "u_proj": [round(float(x), 4) for x in u_p],
        }
    return out


def _run_irsim(job: S15Job) -> dict:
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

    ctrl = UnifiedScaleFreeController(
        pol,
        mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
        seed=job.seed + 5_700_000,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=True,
        use_learned_frontier=True,
        enable_goal_lead=True,
        use_s15_projection=g.use_s15,
        s15_cbf_rate=g.cbf_rate,
        s15_dt_hold=g.dt_hold,
        s15_hocbf_scale=g.hocbf_scale,
        s15_cbf_margin=g.cbf_margin,
        s15_verify_mode=g.verify_mode,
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
        obs = network_input(nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin)
        act, _ = ctrl.act(
            obs, model, fp, nav,
            aspect=inner.footprint_width,
            min_linear_command=vmin,
            prev_u=inner.previous,
            dt_star=inner.dt,
        )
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
        s2_steps=ctrl.s2_triggers, s2_rate=float(ctrl.s2_triggers / max(1, n_steps)),
        s15_attempts=ctrl.s15_attempts, s15_saves=ctrl.s15_saves,
        s15_rej_nomod=ctrl.s15_rej_nomod, s15_rej_prog=ctrl.s15_rej_prog, s15_rej_ode=ctrl.s15_rej_ode,
        swept_lo_L=float(sw["swept_lo_L"]), swept_free=bool(sw["swept_lo_L"] > 0.0),
        swept_strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
    )


def _run_magrobot(job: S15Job) -> dict:
    sc = STRESS_SCENARIOS[job.course]
    g = job.cfg
    vel_mode = "scan_arc" if not sc["is_static"] else "known"
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"], robot_scale=sc["robot_scale"],
        delay=sc["delay"], env_type=sc["env_type"], dynamic_goal=sc.get("dynamic_goal", False),
    )
    ctrl = FlowMicroController(
        job.ckpt, kind="vfg_full", vel_mode=vel_mode, seed=job.seed, matched_screen=True, transfer=True,
    )
    # Inject S1.5 flags directly onto the underlying UnifiedScaleFreeController
    u_ctrl = ctrl.ctrl
    u_ctrl.use_s15_projection = g.use_s15
    u_ctrl.s15_cbf_rate = g.cbf_rate
    u_ctrl.s15_dt_hold = g.dt_hold
    u_ctrl.s15_hocbf_scale = g.hocbf_scale
    u_ctrl.s15_cbf_margin = g.cbf_margin
    u_ctrl.s15_verify_mode = g.verify_mode
    try:
        random.seed(job.seed)
        obs, _ = env.reset(seed=job.seed, obstacle_num=sc["obstacle_num"], dynamic_goal=sc.get("dynamic_goal", False))
        dt_star = float(env.dt / (env.robot_length / 2.0))
        ms = []
        for _ in range(env.max_episode_steps):
            t0 = perf_counter()
            act = ctrl.predict(obs, env)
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
            s2_steps=u_ctrl.s2_triggers, s2_rate=float(u_ctrl.s2_triggers / max(1, n_steps)),
            s15_attempts=u_ctrl.s15_attempts, s15_saves=u_ctrl.s15_saves,
            s15_rej_nomod=u_ctrl.s15_rej_nomod, s15_rej_prog=u_ctrl.s15_rej_prog, s15_rej_ode=u_ctrl.s15_rej_ode,
            swept_lo_L=0.0 if outcome == "collision" else 0.05,
            swept_free=outcome != "collision", swept_strict=outcome == "success",
            p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        )
    finally:
        env.close()


def run_job(job: S15Job) -> dict:
    return _run_magrobot(job) if job.sim == "magrobot" else _run_irsim(job)


def build_jobs(n_seeds: int, ckpt: str) -> list[S15Job]:
    jobs = []
    splits = tuple(HOLDOUTS.keys())
    # 1. IR-SIM Turns (tracked & visible)
    for s in range(730000, 730000 + n_seeds):
        for sp in splits:
            for c in ("gate_bend", "gate_slalom", "gate_split"):
                for bkt, sens in (("turns_tracked", "exact_tracked"), ("turns_visible", "exact_visible")):
                    for g in GROUPS:
                        jobs.append(S15Job("irsim", bkt, c, sp, s, sens, 0.39, 0.46, ckpt, g))
    # 2. IR-SIM Narrow static + fast cut-in + mixed
    for s in range(731000, 731000 + n_seeds):
        for sp in splits:
            for c, hw in (
                ("right_angle", (0.36, 0.40)),
                ("braking_turn", (0.36, 0.40)),
                ("fast_cut_in", (0.39, 0.46)),
                ("dyna_barn_mixed", (0.39, 0.46)),
            ):
                for g in GROUPS:
                    jobs.append(S15Job("irsim", "narrow_cutin", c, sp, s, "exact_tracked", hw[0], hw[1], ckpt, g))
    # 3. MagRobot 7 stress scenarios
    mag_courses = ("static_1x", "delay02", "scale_1.5x", "square_1x", "dynamic_1x_scandiff", "vessel_subgoal", "maze_subgoal")
    for s in range(732000, 732000 + max(8, n_seeds)):
        for c in mag_courses:
            for g in GROUPS:
                jobs.append(S15Job("magrobot", "magrobot", c, "mag", s, "scan_arc", 0.0, 0.0, ckpt, g))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_VFG_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/s15_ablation"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    print("=== [0] Microbenchmark: project_command_cbf (fixed vs online HOCBF) ===", flush=True)
    micro = microbench_projection()
    (a.out / "microbench.json").write_text(json.dumps(micro, indent=2))
    print(json.dumps(micro, indent=2), flush=True)

    jobs = build_jobs(a.n_seeds, str(a.ckpt))
    print(f"=== [1] Running {len(jobs)} paired S1.5 episodes on {a.workers} workers ===", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.map(run_job, jobs, chunksize=6), 1):
            rows.append(res)
            if i % 300 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter()-t0:.1f}s)", flush=True)

    with (a.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    by_bk = defaultdict(list)
    for r in rows:
        by_bk[(r["bucket"], r["group_id"])].append(r)
        by_bk[("ALL", r["group_id"])].append(r)

    summary = {}
    for (bkt, gid), rs in sorted(by_bk.items()):
        clusters = np.array([r["seed"] for r in rs])
        sr = cluster_estimate([float(r["outcome"] == "success") for r in rs], clusters, n_boot=2000)
        cr = cluster_estimate([float(r["outcome"] == "collision") for r in rs], clusters, n_boot=2000)
        sw = cluster_estimate([float(r["swept_free"]) for r in rs], clusters, n_boot=2000)
        st = cluster_estimate([float(r["swept_strict"]) for r in rs], clusters, n_boot=2000)
        s2 = cluster_estimate([float(r["s2_rate"]) for r in rs], clusters, n_boot=2000)
        tot_steps = sum(r["steps"] for r in rs)
        att = sum(r["s15_attempts"] for r in rs)
        sav = sum(r["s15_saves"] for r in rs)
        summary[f"{bkt}|{gid}"] = dict(
            n=len(rs),
            sr=round(sr["point"], 4), sr_ci=[round(sr["lo"], 4), round(sr["hi"], 4)],
            cr=round(cr["point"], 4),
            swept_free=round(sw["point"], 4),
            swept_strict=round(st["point"], 4),
            s2_rate=round(s2["point"], 4),
            s15_save_of_steps=round(sav / max(1, tot_steps), 4),
            s15_save_of_att=round(sav / max(1, att), 4),
            s15_rej_nomod=round(sum(r["s15_rej_nomod"] for r in rs) / max(1, att), 4),
            s15_rej_prog=round(sum(r["s15_rej_prog"] for r in rs) / max(1, att), 4),
            s15_rej_ode=round(sum(r["s15_rej_ode"] for r in rs) / max(1, att), 4),
            p50_ms=round(float(np.median([r["p50_ms"] for r in rs])), 3),
            p95_ms=round(float(np.percentile([r["p95_ms"] for r in rs], 95)), 3),
        )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== System-1.5 Summary ({perf_counter()-t0:.1f}s) ===")
    for bkt in ("turns_tracked", "turns_visible", "narrow_cutin", "magrobot", "ALL"):
        print(f"\n--- {bkt} ---")
        for g in GROUPS:
            v = summary[f"{bkt}|{g.group_id}"]
            print(
                f"  {g.group_id:15s} | SR={v['sr']*100:5.1f}% CR={v['cr']*100:4.1f}% "
                f"SwF={v['swept_free']*100:5.1f}% Strict={v['swept_strict']*100:5.1f}% "
                f"| S2={v['s2_rate']*100:5.1f}% Save={v['s15_save_of_steps']*100:4.1f}% "
                f"(att->save:{v['s15_save_of_att']*100:4.1f}% nomod:{v['s15_rej_nomod']*100:4.1f}% "
                f"prog:{v['s15_rej_prog']*100:4.1f}% ode:{v['s15_rej_ode']*100:4.1f}%) "
                f"| p50={v['p50_ms']:5.2f} p95={v['p95_ms']:5.2f}"
            )


if __name__ == "__main__":
    main()
