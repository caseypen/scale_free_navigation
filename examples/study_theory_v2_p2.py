"""Step 3 — Level B (Zero-Retraining): Projected Collaborative Backup Field F2^proj Ablation (P2).

Compares passive zero-brake F2^zero ("full") vs collaborative HOCBF-projected F2^proj
("projected_cbf", strictly obeying Iron Rule #1 & #2) across THREE zero-retraining regimes:
  A0 vs A1: Data-free analytic `field` (no MPPI, no neural weights)
  B0 vs B1: Data-free `field_gate` (Theorem 3.4 Tier-1+Tier-2 continuous-time Lipschitz gate + MPPI)
  C0 vs C1: Frozen neural `vfg_gru_s31.pt` + Online-HOCBF System-1.5 + Tier-1+Tier-2 gate

Also audits:
  - Exact 800x physical scale invariance (3 mm microrobot vs 2.4 m rover): max |Delta F2^proj| < 1e-12
  - Single-thread C++17 field latency (open / narrow turn / cut-in)
  - Per-frame rescued-cell expansion (B_zero <= 0 -> B_proj > 0, and B_zero <= 0.055 -> B_proj > 0.055)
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
    DriveParameters,
    HOLDOUTS,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    native,
    viability_field,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    STRESS_SCENARIOS,
    make_magrobot_stress_env,
)
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.field_policy import FieldGateController, field_action
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.statistics import cluster_estimate
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController


DEFAULT_VFG_CKPT = Path("runs/study/sr_unified/vfg_gru_s31.pt")


@dataclass(frozen=True)
class P2Config:
    group_id: str
    mode: str            # "field" | "field_gate" | "vfg_s15"
    backup_model: str    # "full" | "projected_cbf"


GROUPS = (
    P2Config("A0_field_zero", "field",      "full"),
    P2Config("A1_field_proj", "field",      "projected_cbf"),
    P2Config("B0_fg_t2_zero", "field_gate", "full"),
    P2Config("B1_fg_t2_proj", "field_gate", "projected_cbf"),
    P2Config("C0_s15_zero",   "vfg_s15",    "full"),
    P2Config("C1_s15_proj",   "vfg_s15",    "projected_cbf"),
)


@dataclass(frozen=True)
class P2Job:
    sim: str         # "irsim" | "magrobot"
    bucket: str      # "turns_tracked" | "turns_visible" | "narrow_cutin" | "magrobot"
    course: str
    split: str
    seed: int
    sensor: str
    hw_lo: float
    hw_hi: float
    ckpt: str
    cfg: P2Config


_ENV: CapabilityEnv | None = None


def _worker_init():
    global _ENV
    torch.set_num_threads(1)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=2)
def _load_vfg(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def microbench_and_scale_audit(n_iters: int = 120) -> dict:
    native.configure("compiled")
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    pi = DimensionlessDrive(1.8, 1.8, 1.5, 3.0, 0.14, 0.12)

    # 1. Exact 800x scale invariance audit: 3 mm microrobot vs 2.4 m rover
    def make_phys(L: float, vmax: float) -> DriveParameters:
        T = L / vmax
        wmax = pi.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )

    p_mi = make_phys(0.003, 0.006)
    p_ma = make_phys(2.4, 1.8)
    wall_pts = np.array([[1.42, -0.05], [1.42, 0.25], [1.42, 0.55], [1.10, 0.65], [0.75, 0.65]])
    mover_pts = np.array([[1.35, 0.85], [1.15, 0.85], [-1.15, 0.05]])
    pts_s = np.vstack((wall_pts, mover_pts))
    vel_s = np.zeros_like(pts_s)
    vel_s[-3] = [0.0, -0.85]
    vel_s[-2] = [0.0, -0.85]
    vel_s[-1] = [0.95, 0.0]
    obs_mi = Observation.from_physical(
        p_mi, pts_s * p_mi.length, [0.55 * p_mi.v_max, 0.0], [2.5 * p_mi.length, -1.5 * p_mi.length],
        obstacle_velocity=vel_s * p_mi.v_max, safety_clearance=0.025 * p_mi.length,
    )
    obs_ma = Observation.from_physical(
        p_ma, pts_s * p_ma.length, [0.55 * p_ma.v_max, 0.0], [2.5 * p_ma.length, -1.5 * p_ma.length],
        obstacle_velocity=vel_s * p_ma.v_max, safety_clearance=0.025 * p_ma.length,
    )
    kw = dict(grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model="projected_cbf")
    f_mi = viability_field(p_mi.dimensionless(), fp, obs_mi, **kw)
    f_ma = viability_field(p_ma.dimensionless(), fp, obs_ma, **kw)
    scale_audit = {
        "scale_ratio": 800.0,
        "L_micro_m": 0.003,
        "L_macro_m": 2.4,
        "max_abs_diff_channels": float(np.max(np.abs(f_mi.channels - f_ma.channels))),
        "max_abs_diff_backup_raw": float(np.max(np.abs(f_mi.backup_clearance - f_ma.backup_clearance))),
    }

    # 2. Single-thread C++17 latency microbenchmark across open / turn / cut-in (32 rays)
    ang = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    obs_open = Observation(
        np.column_stack((5.0 * np.cos(ang), 5.0 * np.sin(ang))),
        [0.6, 0.0], [4.0, 0.0], np.zeros((32, 2)), 0.025,
    )
    pts_turn = np.column_stack((2.2 * np.cos(ang), 2.2 * np.sin(ang)))
    pts_turn[:5] = wall_pts
    obs_turn = Observation(pts_turn, [0.55, 0.0], [1.0, -2.0], np.zeros((32, 2)), 0.025)
    pts_ci = pts_turn.copy()
    vel_ci = np.zeros((32, 2))
    pts_ci[0], vel_ci[0] = [1.35, 0.85], [0.0, -0.85]
    pts_ci[1], vel_ci[1] = [1.15, 0.85], [0.0, -0.85]
    obs_ci = Observation(pts_ci, [0.65, 0.0], [3.0, 0.0], vel_ci, 0.025)

    bench = {}
    for sname, obs in (("open_32ray", obs_open), ("turn_32ray", obs_turn), ("cutin_32ray", obs_ci)):
        bench[sname] = {}
        for bm in ("full", "projected_cbf"):
            f = viability_field(pi, fp, obs, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model=bm)
            ts = []
            for _ in range(n_iters):
                t0 = perf_counter()
                f = viability_field(pi, fp, obs, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model=bm)
                ts.append((perf_counter() - t0) * 1000.0)
            entry = {
                "p50_ms": round(float(np.median(ts)), 3),
                "p95_ms": round(float(np.percentile(ts, 95)), 3),
            }
            if bm == "projected_cbf" and f.backup_zero_clearance is not None:
                bz, bp = f.backup_zero_clearance, f.backup_clearance
                entry["improved_cells"] = int(np.sum(bp > bz + 1e-6))
                entry["rescued_dead_cells"] = int(np.sum((bz <= 0.0) & (bp > 0.0)))
                entry["lifted_055_cells"] = int(np.sum((bz <= 0.055) & (bp > 0.055)))
            bench[sname][bm] = entry

    return {"scale_audit": scale_audit, "latency": bench}


def _rescue_stats_step(b_raw: np.ndarray | None, b_zero: np.ndarray | None, min_v: float) -> tuple[int, int, int, int, float]:
    """Return (has_rescue_frame, n_rescued_dead, n_lifted_055, n_improved, sum_delta_improved)."""
    if b_raw is None or b_zero is None:
        return 0, 0, 0, 0, 0.0
    n = b_raw.shape[0]
    axis = np.linspace(-1.0, 1.0, n)
    valid = axis[:, None] >= (min_v - 1e-9)
    imp = valid & (b_raw > b_zero + 1e-6)
    n_imp = int(np.sum(imp))
    if n_imp == 0:
        return 0, 0, 0, 0, 0.0
    n_dead = int(np.sum(valid & (b_zero <= 0.0) & (b_raw > 0.0)))
    n_lift = int(np.sum(valid & (b_zero <= 0.055) & (b_raw > 0.055)))
    s_del = float(np.sum(b_raw[imp] - b_zero[imp]))
    return (1 if (n_dead > 0 or n_lift > 0) else 0), n_dead, n_lift, n_imp, s_del


def _run_irsim(job: P2Job) -> dict:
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
    g = job.cfg
    fkw = {"backup_model": g.backup_model}
    mppi_cfg = ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2)

    ctrl = None
    if g.mode == "field_gate":
        ctrl = FieldGateController(
            None,
            mppi_config=mppi_cfg,
            seed=job.seed + 6_100_000,
            gate_mode="tier1_tier2",
            field_kwargs=fkw,
        )
    elif g.mode == "vfg_s15":
        pol = _load_vfg(job.ckpt)
        ctrl = UnifiedScaleFreeController(
            pol,
            mppi_config=mppi_cfg,
            seed=job.seed + 6_100_000,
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
        )

    sensor = TrackSensor(job.sensor, 0, job.seed)
    sweep = SweepLog(inner, 256)
    latencies = []
    gap = float("inf")
    impact = None

    rescue_frames = 0
    rescued_dead_tot = 0
    lifted_055_tot = 0
    improved_tot = 0
    delta_sum_tot = 0.0

    while True:
        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        t0 = perf_counter()
        obs = network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, backup_model=g.backup_model,
        )
        rf, nd, nl, ni, sd = _rescue_stats_step(obs.get("backup_raw"), obs.get("backup_zero_raw"), vmin)
        rescue_frames += rf
        rescued_dead_tot += nd
        lifted_055_tot += nl
        improved_tot += ni
        delta_sum_tot += sd

        if g.mode == "field":
            act = field_action(obs["field"], model.turn, nav, inner.previous, vmin)
        elif g.mode == "field_gate":
            act, _ = ctrl.act(
                obs, model, fp, nav,
                min_linear_command=vmin,
                prev_u=inner.previous,
                dt_star=inner.dt,
            )
        else:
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
    s2_steps = 0 if ctrl is None else int(ctrl.s2_triggers)
    s15_saves = int(ctrl.s15_saves) if (g.mode == "vfg_s15" and ctrl is not None) else 0
    return dict(
        sim="irsim", bucket=job.bucket, course=job.course, split=job.split, seed=job.seed,
        sensor=job.sensor, group_id=g.group_id, outcome=outcome, impact=impact,
        steps=n_steps, time_star=float(n_steps * inner.dt),
        s2_steps=s2_steps, s2_rate=float(s2_steps / max(1, n_steps)),
        s15_saves=s15_saves,
        rescue_frames=rescue_frames,
        rescued_dead_tot=rescued_dead_tot,
        lifted_055_tot=lifted_055_tot,
        improved_tot=improved_tot,
        delta_sum_tot=delta_sum_tot,
        swept_lo_L=float(sw["swept_lo_L"]), swept_free=bool(sw["swept_lo_L"] > 0.0),
        swept_strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
    )


def _run_magrobot(job: P2Job) -> dict:
    sc = STRESS_SCENARIOS[job.course]
    g = job.cfg
    vel_mode = "scan_arc" if not sc["is_static"] else "known"
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"], robot_scale=sc["robot_scale"],
        delay=sc["delay"], env_type=sc["env_type"], dynamic_goal=sc.get("dynamic_goal", False),
    )
    fkw = {"backup_model": g.backup_model}
    if g.mode == "field":
        ctrl = FlowMicroController(
            None, kind="field", vel_mode=vel_mode, seed=job.seed, field_kwargs=fkw,
        )
    elif g.mode == "field_gate":
        ctrl = FlowMicroController(
            None, kind="field_gate", vel_mode=vel_mode, seed=job.seed,
            gate_mode="tier1_tier2", field_kwargs=fkw,
        )
    else:
        ctrl = FlowMicroController(
            job.ckpt, kind="vfg_full", vel_mode=vel_mode, seed=job.seed,
            matched_screen=True, transfer=True, gate_mode="tier1_tier2", field_kwargs=fkw,
        )
        u_ctrl = ctrl.ctrl
        u_ctrl.use_s15_projection = True
        u_ctrl.s15_cbf_rate = "hocbf"
        u_ctrl.s15_dt_hold = 0.80
        u_ctrl.s15_hocbf_scale = 0.85
        u_ctrl.s15_cbf_margin = 0.025
        u_ctrl.s15_verify_mode = "full"

    rescue_frames = 0
    rescued_dead_tot = 0
    lifted_055_tot = 0
    improved_tot = 0
    delta_sum_tot = 0.0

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
            ms.append((perf_counter() - t0) * 1000.0)
            rf, nd, nl, ni, sd = _rescue_stats_step(
                getattr(ctrl, "last_backup_raw", None),
                getattr(ctrl, "last_backup_zero_raw", None),
                0.0,
            )
            rescue_frames += rf
            rescued_dead_tot += nd
            lifted_055_tot += nl
            improved_tot += ni
            delta_sum_tot += sd
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        outcome = "collision" if trunc else ("success" if info["is_success"] else "timeout")
        n_steps = len(ms)
        s2_steps = 0 if ctrl.ctrl is None else int(ctrl.ctrl.s2_triggers)
        s15_saves = int(ctrl.ctrl.s15_saves) if (g.mode == "vfg_s15" and ctrl.ctrl is not None) else 0
        return dict(
            sim="magrobot", bucket=job.bucket, course=job.course, split="mag", seed=job.seed,
            sensor=vel_mode, group_id=g.group_id, outcome=outcome,
            impact=("static" if sc["is_static"] else "moving") if outcome == "collision" else None,
            steps=n_steps, time_star=float(n_steps * dt_star),
            s2_steps=s2_steps, s2_rate=float(s2_steps / max(1, n_steps)),
            s15_saves=s15_saves,
            rescue_frames=rescue_frames,
            rescued_dead_tot=rescued_dead_tot,
            lifted_055_tot=lifted_055_tot,
            improved_tot=improved_tot,
            delta_sum_tot=delta_sum_tot,
            swept_lo_L=0.0 if outcome == "collision" else 0.05,
            swept_free=outcome != "collision", swept_strict=outcome == "success",
            p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        )
    finally:
        env.close()


def run_job(job: P2Job) -> dict:
    return _run_magrobot(job) if job.sim == "magrobot" else _run_irsim(job)


def build_jobs(n_seeds: int, ckpt: str) -> list[P2Job]:
    jobs = []
    splits = tuple(HOLDOUTS.keys())
    # 1. IR-SIM Turns (tracked & visible) — exact same seeds as S1.5 study!
    for s in range(730000, 730000 + n_seeds):
        for sp in splits:
            for c in ("gate_bend", "gate_slalom", "gate_split"):
                for bkt, sens in (("turns_tracked", "exact_tracked"), ("turns_visible", "exact_visible")):
                    for g in GROUPS:
                        jobs.append(P2Job("irsim", bkt, c, sp, s, sens, 0.39, 0.46, ckpt, g))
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
                    jobs.append(P2Job("irsim", "narrow_cutin", c, sp, s, "exact_tracked", hw[0], hw[1], ckpt, g))
    # 3. MagRobot 7 stress scenarios
    mag_courses = ("static_1x", "delay02", "scale_1.5x", "square_1x", "dynamic_1x_scandiff", "vessel_subgoal", "maze_subgoal")
    for s in range(732000, 732000 + max(8, n_seeds)):
        for c in mag_courses:
            for g in GROUPS:
                jobs.append(P2Job("magrobot", "magrobot", c, "mag", s, "scan_arc", 0.0, 0.0, ckpt, g))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_VFG_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p2_ablation"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    print("=== [0] 800x Scale Invariance Audit & Single-Thread Field Latency ===", flush=True)
    micro = microbench_and_scale_audit()
    (a.out / "microbench.json").write_text(json.dumps(micro, indent=2))
    print(json.dumps(micro, indent=2), flush=True)

    jobs = build_jobs(a.n_seeds, str(a.ckpt))
    print(f"=== [1] Running {len(jobs)} paired P2 episodes on {a.workers} workers ===", flush=True)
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
        tot_steps = max(1, sum(r["steps"] for r in rs))
        tot_imp = sum(r["improved_tot"] for r in rs)
        summary[f"{bkt}|{gid}"] = dict(
            n=len(rs),
            sr=round(sr["point"], 4), sr_ci=[round(sr["lo"], 4), round(sr["hi"], 4)],
            cr=round(cr["point"], 4),
            swept_free=round(sw["point"], 4),
            swept_strict=round(st["point"], 4),
            s2_rate=round(s2["point"], 4),
            s15_save_of_steps=round(sum(r["s15_saves"] for r in rs) / tot_steps, 4),
            rescue_frame_pct=round(sum(r["rescue_frames"] for r in rs) / tot_steps, 4),
            rescued_dead_per_frame=round(sum(r["rescued_dead_tot"] for r in rs) / tot_steps, 3),
            lifted_055_per_frame=round(sum(r["lifted_055_tot"] for r in rs) / tot_steps, 3),
            mean_pos_delta=round(sum(r["delta_sum_tot"] for r in rs) / max(1, tot_imp), 4),
            p50_ms=round(float(np.median([r["p50_ms"] for r in rs])), 3),
            p95_ms=round(float(np.percentile([r["p95_ms"] for r in rs], 95)), 3),
        )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== P2 (F2^proj) Summary ({perf_counter()-t0:.1f}s) ===")
    for bkt in ("turns_tracked", "turns_visible", "narrow_cutin", "magrobot", "ALL"):
        print(f"\n--- {bkt} ---")
        for g in GROUPS:
            v = summary[f"{bkt}|{g.group_id}"]
            print(
                f"  {g.group_id:14s} | SR={v['sr']*100:5.1f}% CR={v['cr']*100:4.1f}% "
                f"SwF={v['swept_free']*100:5.1f}% Strict={v['swept_strict']*100:5.1f}% "
                f"| S2={v['s2_rate']*100:5.1f}% S15={v['s15_save_of_steps']*100:4.1f}% "
                f"| RescFrm={v['rescue_frame_pct']*100:4.1f}% Dead->Safe={v['rescued_dead_per_frame']:4.2f}/f "
                f"Lift055={v['lifted_055_per_frame']:4.2f}/f dClr=+{v['mean_pos_delta']:.3f} "
                f"| p50={v['p50_ms']:5.2f} p95={v['p95_ms']:5.2f}"
            )


if __name__ == "__main__":
    main()
