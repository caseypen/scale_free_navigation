"""Plan 2 — Stage A (Zero-Retraining): Action-Grid Resolution & Closed-Form Lipschitz Gate Ablation.

Runs three paired benchmarks on a single C++17 CPU thread per worker:
  0. Single-frame latency microbenchmark for N in {7, 11, 15, 21} (4ch, 5ch, conformal, Tier-1, Tier-2).
  1. Part A1: Training-free analytic `field` and `field_gate` over N in {7, 11, 15, 21}
     under narrow static gates (half_width=(0.36, 0.40)), high Pi_turn in [2.5, 3.6], and BARN/mixed.
  2. Part A2: Fixed trained policy (`backbone_joint_s31.pt`) with 3 gates:
       - `magic`       : heuristic 0.055 cell check
       - `tier1`       : Theorem 3.4 Eq. (3.9) zero-rollout Lipschitz grid certificate
       - `tier1_tier2` : Theorem 3.4 Eqs. (3.9)-(3.10) grid + narrow-gap 1-trajectory certificate
     plus `s1_only` and `cold` MPPI references, auditing continuous-time swept safety and
     step-level False-Accept Rate via SweepLog.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import shapely
import torch
from shapely.geometry import box

from scale_free_nav import (
    Capability,
    DCSVFFlowPolicy,
    DimensionlessDrive,
    HOLDOUTS,
    Observation,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    backup_clearance_single,
    lipschitz_cert_margin,
    native,
    viability_field,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.representation import far_polar_map
from scale_free_nav.study.clearance import SweepLog, _transform, minimum_distance, speed_bound
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.field_policy import accepts, accepts_certified, field_action
from scale_free_nav.study.sensing import TrackSensor


DEFAULT_BACKBONE = Path("runs/study/sr_unified/backbone_joint_s31.pt")
GRIDS = (7, 11, 15, 21)


def sample_high_turn_capability(seed: int) -> Capability:
    rng = np.random.default_rng(seed + 91_000_000)
    vals = {
        k: float(rng.uniform(*v)) for k, v in UNIVERSAL_RANGES.items()
    }
    vals["turn"] = float(rng.uniform(2.50, 3.60))
    vals["aspect"] = float(rng.uniform(0.35, 0.58))
    return Capability(**vals)


def run_microbench(n_iters: int = 300) -> dict:
    """Single-thread C++17 vs Python microbenchmark for N in {7, 11, 15, 21}."""
    rng = np.random.default_rng(2026)
    drive = DimensionlessDrive(1.8, 2.0, 2.2, 3.5, 0.12, 0.10)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    radii = rng.uniform(0.9, 3.2, size=32)
    pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    vel = np.zeros_like(pts)
    vel[:8] = rng.uniform(-0.6, 0.6, size=(8, 2))
    obs = Observation(pts, [0.5, 0.1], [3.5, 0.4], vel, 0.025)
    u_cand = np.array([0.55, 0.12])

    out = {"cpp": {}, "python": {}}
    for backend_name, enable_cpp in (("cpp", True), ("python", False)):
        if enable_cpp:
            native.enable()
        else:
            native.disable()
        rows = {}
        for n in GRIDS:
            # Warmup
            fld = viability_field(drive, fp, obs, grid_size=n, steps_per_phase=12, terminal_hold=0.5)
            # 4ch standard
            t_4ch = []
            for _ in range(n_iters):
                t0 = perf_counter()
                fld = viability_field(drive, fp, obs, grid_size=n, steps_per_phase=12, terminal_hold=0.5)
                t_4ch.append((perf_counter() - t0) * 1000.0)
            # 5ch conformal
            t_5ch = []
            for _ in range(n_iters):
                t0 = perf_counter()
                viability_field(
                    drive, fp, obs, grid_size=n, steps_per_phase=12, terminal_hold=0.5,
                    dyn_conformal_q=1.2, obs_packet_age=0.1, dyn_conformal_t_cap=1.25,
                    split_static_dynamic=True,
                )
                t_5ch.append((perf_counter() - t0) * 1000.0)
            # Tier-1 check
            t_t1 = []
            for _ in range(n_iters):
                t0 = perf_counter()
                accepts_certified(
                    fld.channels, u_cand, obs, drive, fp,
                    backup_raw=fld.backup_clearance, tier2=False,
                )
                t_t1.append((perf_counter() - t0) * 1000.0)
            # Tier-2 single rollout
            t_t2 = []
            for _ in range(n_iters):
                t0 = perf_counter()
                backup_clearance_single(
                    drive, fp, obs, u_cand, steps_per_phase=12, terminal_hold=0.5,
                    dyn_conformal_q=1.2, dyn_conformal_t_cap=1.25,
                )
                t_t2.append((perf_counter() - t0) * 1000.0)
            t1_eps, t2_eps = lipschitz_cert_margin(
                drive, fp, grid_size=n, horizon=0.8,
                stop_time_est=float(drive.stop_time(np.array([1.0, 1.0]), 0.01)),
                terminal_hold=0.5,
                dt_sub=max(0.8, float(drive.stop_time(np.array([1.0, 1.0]), 0.01)), 0.5) / 12.0,
                max_obs_speed=0.6,
            )
            rows[str(n)] = {
                "h_g": round(2.0 / (n - 1), 4),
                "field_4ch_p50_ms": round(float(np.median(t_4ch)), 4),
                "field_4ch_p95_ms": round(float(np.percentile(t_4ch, 95)), 4),
                "field_5ch_conf_p50_ms": round(float(np.median(t_5ch)), 4),
                "tier1_check_p50_ms": round(float(np.median(t_t1)), 4),
                "tier2_rollout_p50_ms": round(float(np.median(t_t2)), 4),
                "tier1_eps_L": round(t1_eps, 4),
                "tier2_eps_L": round(t2_eps, 4),
            }
        out[backend_name] = rows
    native.disable()
    return out


@dataclass(frozen=True)
class StageAJob:
    part: str            # "A1" | "A2"
    bucket: str          # "narrow_gate" | "high_turn" | "barn_mixed" | "turn_dynamic"
    course: str
    split: str
    seed: int
    controller: str      # "field" | "field_gate" | "s1_only" | "s1_gate" | "cold"
    gate_mode: str       # "none" | "magic" | "tier1" | "tier1_tier2"
    grid_size: int
    half_width_lo: float
    half_width_hi: float
    high_turn: bool
    ckpt: str
    exact_offset: bool = False


_ENV: CapabilityEnv | None = None


def _worker_init():
    global _ENV
    torch.set_num_threads(1)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=2)
def _load_policy(ckpt_path: str) -> DCSVFFlowPolicy:
    return DCSVFFlowPolicy.load(ckpt_path, device="cpu")


def _audit_s1_holds(sweep: SweepLog, s1_hold_mask: list[bool]) -> tuple[int, int, float]:
    """Compute exact per-hold continuous-time swept collisions and <0.025L breaches on S1-accepted holds."""
    if not any(s1_hold_mask):
        return 0, 0, float("inf")
    states = np.asarray(sweep.states)
    commands = np.asarray(sweep.commands)
    shifts = np.asarray(sweep.shifts)
    idx_s1 = np.flatnonzero(np.asarray(s1_hold_mask, dtype=bool))

    def distances(poses, offsets):
        corners = _transform(sweep.vertices, poses)
        res = np.full(len(corners), np.inf)
        if not sweep.static.is_empty:
            res = shapely.distance(shapely.polygons(corners * sweep.length), sweep.static)
        for j, geom in enumerate(sweep.moving):
            q = shapely.polygons((corners - offsets[:, j, None, :]) * sweep.length)
            res = np.minimum(res, shapely.distance(q, geom))
        return res / sweep.length

    # Evaluate 17 sample points per S1 hold [0, 1] + rigorous Lipschitz lower bound
    fracs = np.linspace(0.0, 1.0, 17)
    delta = np.diff(shifts, axis=0)
    obs_speed = np.max(np.linalg.norm(delta, axis=-1), axis=1, initial=0.0) / sweep.dt
    bound_all = speed_bound(sweep.model, sweep.dt, sweep.radius, obs_speed) * sweep.dt

    n_coll = 0
    n_breach = 0
    min_s1_lo = float("inf")
    for h_i in idx_s1:
        st_rep = np.repeat(states[h_i : h_i + 1], len(fracs), axis=0)
        cmd_rep = np.repeat(commands[h_i : h_i + 1], len(fracs), axis=0)
        poses = sweep.model.step(st_rep, cmd_rep, fracs * sweep.dt)
        offs = shifts[h_i][None, :, :] + fracs[:, None, None] * delta[h_i][None, :, :]
        d_samples = distances(poses, offs)
        d_hi = float(np.min(d_samples))
        # Refine with exact bisection if close to breach
        if d_hi < 0.08:
            ep = np.array([d_samples[0], d_samples[-1]])
            def _eval_one(ii, f):
                p = sweep.model.step(
                    np.repeat(states[h_i : h_i + 1], len(f), axis=0),
                    np.repeat(commands[h_i : h_i + 1], len(f), axis=0),
                    f * sweep.dt,
                )
                o = shifts[h_i][None, :, :] + f[:, None, None] * delta[h_i][None, :, :]
                return distances(p, o)
            d_lo, d_hi, _ = minimum_distance(ep, np.array([bound_all[h_i]]), _eval_one, 128)
        else:
            d_lo = max(0.0, d_hi - 0.5 * bound_all[h_i] / 16.0)
        min_s1_lo = min(min_s1_lo, d_lo)
        if d_hi <= 1e-9 or d_lo <= 1e-9:
            n_coll += 1
        if d_lo < 0.025:
            n_breach += 1
    return n_coll, n_breach, min_s1_lo


def run_job(job: StageAJob) -> dict:
    env = _ENV
    assert env is not None
    cap = sample_high_turn_capability(job.seed) if job.high_turn else None
    _, meta = env.reset(
        seed=job.seed,
        options={
            "course": job.course,
            "split": job.split,
            "capability": cap,
            "half_width_range": (job.half_width_lo, job.half_width_hi),
            "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model = inner.drive.model
    fp = inner.footprint
    vmin = inner.min_linear_command

    policy = _load_policy(job.ckpt) if job.controller in ("s1_only", "s1_gate") else None
    cfg = ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2)
    mppi = ScaleFreeModalMPPI(cfg, seed=job.seed + 5_700_000)
    sensor = TrackSensor("exact_tracked", 0, job.seed)
    sweep = SweepLog(inner, 256)

    prev_seq = None
    latencies = []
    s2_steps = 0
    tier1_steps = 0
    tier2_steps = 0
    s1_hold_mask: list[bool] = []
    gap = float("inf")
    impact = None

    while True:
        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        t0 = perf_counter()

        used_s2 = False
        reason = "none"
        if job.controller == "cold":
            used_s2 = True
        else:
            # Gate field at requested resolution grid_size
            gate_fld = viability_field(
                model,
                fp,
                nav,
                grid_size=job.grid_size,
                steps_per_phase=12,
                terminal_hold=0.5,
                min_linear_command=vmin,
            )
            if job.controller in ("field", "field_gate"):
                u = field_action(gate_fld.channels, model.turn, nav, inner.previous, vmin)
            else:
                # Fixed 11x11 policy input so proposal u is identical across gate grid sizes
                if job.grid_size == 11:
                    sp_pol = gate_fld.channels.astype(np.float32)
                else:
                    pol_fld = viability_field(
                        model, fp, nav, grid_size=11, steps_per_phase=12, terminal_hold=0.5, min_linear_command=vmin
                    )
                    sp_pol = pol_fld.channels.astype(np.float32)
                dist = np.linalg.norm(nav.goal)
                angle = np.arctan2(nav.goal[1], nav.goal[0])
                aux = np.r_[
                    nav.velocity, dist, np.sin(angle), np.cos(angle),
                    model.turn, model.acceleration, model.braking, model.angular_acceleration,
                    model.linear_lag, model.angular_lag, inner.footprint_width, inner.dt, inner.previous,
                ].astype(np.float32)
                pol_map = far_polar_map(nav)
                u = policy.sample_chunks(
                    sp_pol, aux, obs_polar=pol_map, n_samples=1, min_linear_command=vmin, deterministic=True,
                )[0, 0]

            if job.gate_mode == "none":
                used_s2 = False
                reason = "s1_only"
            elif job.gate_mode == "magic":
                ok = accepts(gate_fld.channels, u, nav, margin=0.055)
                used_s2 = not ok
                reason = "magic" if ok else "reject_magic"
            elif job.gate_mode in ("tier1", "tier1_tier2"):
                ok, reason = accepts_certified(
                    gate_fld.channels,
                    u,
                    nav,
                    model,
                    fp,
                    backup_raw=gate_fld.backup_clearance,
                    steps_per_phase=12,
                    terminal_hold=0.5,
                    tier2=(job.gate_mode == "tier1_tier2"),
                    use_exact_offset=job.exact_offset,
                )
                used_s2 = not ok
            else:
                raise ValueError(job.gate_mode)

        if used_s2:
            s2_steps += 1
            kw = dict(min_linear_command=vmin, dt_sim_star=inner.dt)
            plan = mppi.solve(model, fp, nav, prev_u=inner.previous, warm_start=prev_seq, **kw)
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
            action, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
            )
        else:
            prev_seq = None
            action = u
            if reason == "tier1":
                tier1_steps += 1
            elif reason == "tier2":
                tier2_steps += 1

        latencies.append((perf_counter() - t0) * 1000.0)
        s1_hold_mask.append(not used_s2)

        _, _, term, trunc, info = env.step(action)
        sweep.record(inner)
        for obstacle in inner.simulator.obstacle_list:
            if info["collision"] and inner.robot.geometry.intersects(obstacle.geometry):
                impact = "static" if obstacle.static else "moving"
            gap = min(gap, inner.robot.geometry.distance(obstacle.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    n_steps = inner._steps
    sw = sweep.finish(gap)
    s1_fa_coll, s1_fa_breach, s1_min_swept = _audit_s1_holds(sweep, s1_hold_mask)
    s1_steps = n_steps - s2_steps
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return {
        **asdict(job),
        "outcome": outcome,
        "impact": impact,
        "steps": n_steps,
        "time_star": float(n_steps * inner.dt),
        "s2_steps": s2_steps,
        "s1_steps": s1_steps,
        "tier1_steps": tier1_steps,
        "tier2_steps": tier2_steps,
        "s2_rate": float(s2_steps / max(1, n_steps)),
        "min_gap_L": float(gap),
        "swept_lo_L": float(sw["swept_lo_L"]),
        "swept_hi_L": float(sw["swept_hi_L"]),
        "swept_free": bool(sw["swept_lo_L"] > 0.0),
        "s1_fa_coll_steps": s1_fa_coll,
        "s1_fa_breach_steps": s1_fa_breach,
        "ep_fa_coll": bool(s1_fa_coll > 0),
        "ep_fa_breach": bool(s1_fa_breach > 0),
        "s1_min_swept_L": None if not np.isfinite(s1_min_swept) else float(s1_min_swept),
        "p50_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "turn": float(meta["capability"]["turn"]),
    }


def build_jobs(n_seeds: int, ckpt: str) -> list[StageAJob]:
    jobs: list[StageAJob] = []
    splits = tuple(HOLDOUTS.keys())

    # Build shared paired scenario definitions
    scenarios = []
    # 1. Narrow static gates (half_width=(0.36, 0.40))
    for s in range(700000, 700000 + n_seeds):
        for course in ("right_angle", "braking_turn"):
            for sp in splits:
                scenarios.append(("narrow_gate", course, sp, s, 0.36, 0.40, False))
    # 2. High Pi_turn in [2.5, 3.6] + narrow gates
    for s in range(701000, 701000 + 3 * n_seeds):
        for course in ("right_angle", "braking_turn"):
            scenarios.append(("high_turn", course, "train", s, 0.36, 0.40, True))
    # 3. BARN static + DynaBARN mixed
    for s in range(702000, 702000 + n_seeds):
        for course in ("barn_static", "dyna_barn_mixed"):
            for sp in splits:
                scenarios.append(("barn_mixed", course, sp, s, 0.39, 0.46, False))

    # Part A1: Analytic field & field_gate over N in {7, 11, 15, 21}
    for bucket, course, sp, s, hw_lo, hw_hi, ht in scenarios:
        for n in GRIDS:
            jobs.append(StageAJob("A1", bucket, course, sp, s, "field", "none", n, hw_lo, hw_hi, ht, ckpt))
            jobs.append(StageAJob("A1", bucket, course, sp, s, "field_gate", "magic", n, hw_lo, hw_hi, ht, ckpt))
            jobs.append(StageAJob("A1", bucket, course, sp, s, "field_gate", "tier1_tier2", n, hw_lo, hw_hi, ht, ckpt))

    # Part A2: Fixed trained policy + 3 safety gates over N in {7, 11, 15, 21} + s1_only + cold
    for bucket, course, sp, s, hw_lo, hw_hi, ht in scenarios:
        jobs.append(StageAJob("A2", bucket, course, sp, s, "s1_only", "none", 11, hw_lo, hw_hi, ht, ckpt))
        jobs.append(StageAJob("A2", bucket, course, sp, s, "cold", "none", 11, hw_lo, hw_hi, ht, ckpt))
        for n in GRIDS:
            for gm in ("magic", "tier1", "tier1_tier2"):
                jobs.append(StageAJob("A2", bucket, course, sp, s, "s1_gate", gm, n, hw_lo, hw_hi, ht, ckpt))
    return jobs


def summarize(rows: list[dict]) -> dict:
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        key = (r["part"], r["controller"], r["gate_mode"], r["grid_size"], r["bucket"])
        groups[key].append(r)
        groups[(r["part"], r["controller"], r["gate_mode"], r["grid_size"], "ALL")].append(r)

    summary = {}
    for key, rs in sorted(groups.items()):
        n = len(rs)
        s1_tot = sum(r["s1_steps"] for r in rs)
        t1_tot = sum(r["tier1_steps"] for r in rs)
        t2_tot = sum(r["tier2_steps"] for r in rs)
        fa_coll_steps = sum(r["s1_fa_coll_steps"] for r in rs)
        fa_breach_steps = sum(r["s1_fa_breach_steps"] for r in rs)
        succ_t = [r["time_star"] for r in rs if r["outcome"] == "success"]
        summary["|".join(map(str, key))] = {
            "n": n,
            "sr": round(sum(r["outcome"] == "success" for r in rs) / n, 4),
            "cr": round(sum(r["outcome"] == "collision" for r in rs) / n, 4),
            "to": round(sum(r["outcome"] == "timeout" for r in rs) / n, 4),
            "swept_free": round(sum(r["swept_free"] for r in rs) / n, 4),
            "ep_fa_coll": round(sum(r["ep_fa_coll"] for r in rs) / n, 4),
            "ep_fa_breach": round(sum(r["ep_fa_breach"] for r in rs) / n, 4),
            "step_fa_coll_rate": round(fa_coll_steps / max(1, s1_tot), 5),
            "step_fa_breach_rate": round(fa_breach_steps / max(1, s1_tot), 5),
            "s1_steps": s1_tot,
            "tier1_share": round(t1_tot / max(1, s1_tot), 4),
            "tier2_share": round(t2_tot / max(1, s1_tot), 4),
            "s2_rate": round(float(np.mean([r["s2_rate"] for r in rs])), 4),
            "time_star_succ": round(float(np.mean(succ_t)), 3) if succ_t else None,
            "p50_ms": round(float(np.median([r["p50_ms"] for r in rs])), 3),
            "p95_ms": round(float(np.percentile([r["p95_ms"] for r in rs], 95)), 3),
        }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_BACKBONE)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/stage_a"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    print("=== [0] Running single-thread C++17 vs Python microbenchmark ===", flush=True)
    micro = run_microbench(n_iters=200)
    (a.out / "microbench.json").write_text(json.dumps(micro, indent=2))
    print(json.dumps(micro["cpp"], indent=2), flush=True)

    jobs = build_jobs(a.n_seeds, str(a.ckpt))
    print(f"=== Running {len(jobs)} Stage-A paired episodes on {a.workers} workers ===", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.map(run_job, jobs, chunksize=8), 1):
            rows.append(res)
            if i % 500 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter() - t0:.1f}s)", flush=True)

    with (a.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Stage-A Summary (ALL buckets, total {perf_counter()-t0:.1f}s) ===")
    for k, v in summary.items():
        if k.endswith("|ALL"):
            print(
                f"{k:42s} SR={v['sr']*100:5.1f}% CR={v['cr']*100:4.1f}% "
                f"SwFree={v['swept_free']*100:5.1f}% FA_coll={v['ep_fa_coll']*100:4.1f}% "
                f"S2={v['s2_rate']*100:5.1f}% (T1={v['tier1_share']*100:4.1f}% T2={v['tier2_share']*100:4.1f}%) "
                f"p50={v['p50_ms']:5.2f}ms p95={v['p95_ms']:5.2f}ms"
            )


if __name__ == "__main__":
    main()
