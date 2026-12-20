"""Plan 1 (Zero-Retraining): Static/Dynamic Separation & 2D Conformal Tube Ablation (D0-D3 + BR86 ref).

1. Calibrates 2D scene-level split-conformal quantiles q_{1-alpha} (alpha in {0.10, 0.05})
   per Eq. (4.2) on strictly disjoint calibration seeds (660000+).
2. Evaluates D0, D1 (+0.15 global), D2 (dyn-only const 0.08/0.15/0.22), D3 (2D conformal a=0.10/0.05),
   and legacy BR-V8.6 reference across 4 paired scenario buckets:
     - B1_narrow_static : IR-SIM right_angle/braking_turn (narrow 0.36-0.40) + barn_static
                          + MagRobot vessel_subgoal, maze_subgoal
     - B2_dynamic_cutin : IR-SIM fast_cut_in, dyna_barn + gate_sync (5 traffic.py profiles)
     - B3_mixed_narrow  : IR-SIM dyna_barn_mixed, gate_bend, gate_slalom, gate_split
                          + MagRobot dynamic_1x_scandiff
     - B4_delay_loss    : IR-SIM gate_sync (5 traffic profiles) + dyna_barn_mixed
                          under exact_repaired (20% loss + jitter + delay=2, packet age a* > 0)
3. Reports paired cluster bootstrap 95% CIs (scale_free_nav.study.statistics) for SR, swept_free,
   static vs. moving collision rates, timeout rate, S2 trigger rate, time_star, and P50/P95 ms.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
from time import perf_counter
import numpy as np
import torch

from scale_free_nav import (
    HOLDOUTS,
    ScaleFreeModalMPPI,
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
from scale_free_nav.study.field_policy import accepts_certified, field_action
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.statistics import cluster_estimate
from scale_free_nav.study.traffic import HORIZON as CAL_HORIZON, PROFILES, Traffic, split_quantile


_ENV: CapabilityEnv | None = None


def _worker_init():
    global _ENV
    torch.set_num_threads(1)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


def _calibrate_2d_episode(spec: tuple[str, str, int, str | None]) -> dict:
    """Measure scene-level 2D split-conformal non-CV residual S_j per Eq. (4.2)."""
    course, split, seed, profile = spec
    env = _ENV
    assert env is not None
    env.reset(seed=seed, options={"course": course, "split": split, "min_linear_command": -1.0})
    inner = env._episode
    traffic = None
    if profile is not None:
        traffic = Traffic(inner, profile, seed)
        inner.obstacle_commands = traffic
    phys = inner.drive.parameters
    dt = inner.dt
    movers = [b for b in inner.simulator.obstacle_list if not b.static]
    if not movers:
        return dict(course=course, split=split, seed=seed, profile=profile, score_2d=0.0, n_movers=0)

    pos_hist = []
    vel_hist = []
    # Passive rollout of movers (robot holds zero command) to measure true mover 2D non-CV residuals
    max_steps = min(inner.max_steps, 80)
    zero_cmd = np.zeros(2, dtype=float)
    for _ in range(max_steps):
        pos_hist.append(np.array([b.state.ravel()[:2] / phys.length for b in movers], dtype=float))
        vel_hist.append(np.array([b.velocity_xy.ravel()[:2] / phys.v_max for b in movers], dtype=float))
        _, _, term, trunc, _ = env.step(zero_cmd)
        if term or trunc:
            break
    pos_hist.append(np.array([b.state.ravel()[:2] / phys.length for b in movers], dtype=float))
    vel_hist.append(np.array([b.velocity_xy.ravel()[:2] / phys.v_max for b in movers], dtype=float))

    P = np.asarray(pos_hist)  # (T, M, 2)
    V = np.asarray(vel_hist)  # (T, M, 2)
    K = min(len(P) - 1, math.ceil(CAL_HORIZON / dt))
    score = 0.0
    max_err_by_h = {}
    for m in range(1, K + 1):
        t = m * dt
        err = np.linalg.norm(P[m:] - P[:-m] - t * V[:-m], axis=-1)
        denom = 0.5 * t * (t + dt)
        s_m = float(np.max(err) / denom)
        score = max(score, s_m)
        max_err_by_h[m] = float(np.max(err))
    return dict(
        course=course,
        split=split,
        seed=seed,
        profile=profile,
        score_2d=score,
        dt=dt,
        n_movers=len(movers),
    )


def run_2d_calibration(workers: int, n_cal: int = 240) -> dict:
    """Calibrate disjoint 2D conformal quantiles (seeds 660000..660000+n_cal-1)."""
    rng = np.random.default_rng(660000)
    splits = tuple(HOLDOUTS.keys())
    dyn_courses = ("fast_cut_in", "dyna_barn", "dyna_barn_mixed", "gate_bend", "gate_slalom", "gate_split")

    specs_mixed = []
    specs_traffic = []
    for i in range(n_cal):
        seed = 660000 + i
        sp = str(rng.choice(splits))
        # Half traffic non-uniform profiles, half general 2D dynamic courses
        if i % 2 == 0:
            prof = str(rng.choice(PROFILES))
            specs_mixed.append(("gate_sync", sp, seed, prof))
            specs_traffic.append(("gate_sync", sp, seed + 10_000, prof))
        else:
            c = str(rng.choice(dyn_courses))
            specs_mixed.append((c, sp, seed, None))
            specs_traffic.append(("gate_sync", sp, seed + 10_000, str(rng.choice(PROFILES))))

    with ProcessPoolExecutor(workers, initializer=_worker_init) as pool:
        res_mixed = list(pool.map(_calibrate_2d_episode, specs_mixed, chunksize=4))
        res_traffic = list(pool.map(_calibrate_2d_episode, specs_traffic, chunksize=4))

    s_mix = [r["score_2d"] for r in res_mixed]
    s_trf = [r["score_2d"] for r in res_traffic]
    s_gen = [r["score_2d"] for r in res_mixed if r["profile"] is None]
    return {
        "n_cal": n_cal,
        "cal_horizon": CAL_HORIZON,
        "mixed_2d": {
            "n": len(s_mix),
            "q90": round(split_quantile(s_mix, 0.90), 4),
            "q95": round(split_quantile(s_mix, 0.95), 4),
            "median": round(float(np.median(s_mix)), 4),
            "p75": round(float(np.percentile(s_mix, 75)), 4),
            "max": round(float(np.max(s_mix)), 4),
        },
        "traffic_2d": {
            "n": len(s_trf),
            "q90": round(split_quantile(s_trf, 0.90), 4),
            "q95": round(split_quantile(s_trf, 0.95), 4),
            "median": round(float(np.median(s_trf)), 4),
            "max": round(float(np.max(s_trf)), 4),
        },
        "general_2d_only": {
            "n": len(s_gen),
            "q90": round(split_quantile(s_gen, 0.90), 4),
            "q95": round(split_quantile(s_gen, 0.95), 4),
            "median": round(float(np.median(s_gen)), 4),
            "max": round(float(np.max(s_gen)), 4),
        },
    }


@dataclass(frozen=True)
class GroupSpec:
    group_id: str
    dyn_margin_mode: str = "unified"
    static_extra_buffer: float = 0.0
    dyn_const_buffer: float = 0.0
    dyn_conformal_q: float = 0.0
    dyn_conformal_t_cap: float | None = 0.85
    dyn_conformal_cap: float | None = 0.65
    neutral_soft_band: bool = True


def build_groups(q90: float, q95: float, *, t_cap: float = 0.85, r_cap: float = 0.65) -> list[GroupSpec]:
    return [
        GroupSpec("D0_base", "unified", 0.0, 0.0, 0.0, None, None, True),
        GroupSpec("D1_global15", "unified", 0.15, 0.0, 0.0, None, None, True),
        GroupSpec("D2_const08", "unified", 0.0, 0.08, 0.0, None, None, True),
        GroupSpec("D2_const15", "unified", 0.0, 0.15, 0.0, None, None, True),
        GroupSpec("D2_const22", "unified", 0.0, 0.22, 0.0, None, None, True),
        GroupSpec("D3_conf_a10", "unified", 0.0, 0.0, q90, t_cap, r_cap, True),
        GroupSpec("D3_conf_a05", "unified", 0.0, 0.0, q95, t_cap, r_cap, True),
        GroupSpec("BR86_legacy", "legacy", 0.0, 0.0, 0.0, None, None, False),
    ]


@dataclass(frozen=True)
class DynJob:
    sim: str             # "irsim" | "magrobot"
    bucket: str          # B1_narrow_static | B2_dynamic_cutin | B3_mixed_narrow | B4_delay_loss
    course: str
    split: str
    seed: int
    profile: str | None
    sensor: str
    delay: int
    controller: str      # "field_gate" | "cold"
    grid_size: int
    half_width_lo: float
    half_width_hi: float
    group: GroupSpec


def _make_mppi_cfg(g: GroupSpec, obs_age: float, dt_ref: float) -> ScaleFreeMPPIConfig:
    kw = dict(
        horizon=8,
        n_samples=64,
        n_iters=2,
        dyn_margin_mode=g.dyn_margin_mode,
        static_extra_buffer=g.static_extra_buffer,
        dyn_const_buffer=g.dyn_const_buffer,
        dyn_conformal_q=g.dyn_conformal_q,
        obs_packet_age=obs_age,
        dt_ref_star=dt_ref,
        dyn_conformal_t_cap=g.dyn_conformal_t_cap,
        dyn_conformal_cap=g.dyn_conformal_cap,
    )
    if g.neutral_soft_band and g.dyn_margin_mode == "unified":
        # Isolate the hard static/dynamic margin law without legacy BR3 soft shaping
        kw.update(dyn_soft_band=0.24, dyn_br3_band=0.0, w_dyn_br3=0.0)
    return ScaleFreeMPPIConfig(**kw)


def _run_irsim(job: DynJob) -> dict:
    env = _ENV
    assert env is not None
    env.reset(
        seed=job.seed,
        options={
            "course": job.course,
            "split": job.split,
            "half_width_range": (job.half_width_lo, job.half_width_hi),
            "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model = inner.drive.model
    fp = inner.footprint
    vmin = inner.min_linear_command
    g = job.group

    sensor = TrackSensor(job.sensor, job.delay, job.seed)
    sweep = SweepLog(inner, 256)
    traffic = None
    if job.profile is not None:
        traffic = Traffic(inner, job.profile, job.seed)
        inner.obstacle_commands = traffic

    mppi_cfg = _make_mppi_cfg(g, 0.0, inner.dt)
    mppi = ScaleFreeModalMPPI(mppi_cfg, seed=job.seed + 5_700_000)
    prev_seq = None
    latencies = []
    s2_steps = 0
    gap = float("inf")
    impact = None

    while True:
        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        # Dynamic packet age a* = packet_ticks * dt* (non-zero in B4_delay_loss!)
        ticks = sensor.packet_ticks if sensor.packet_ticks is not None else job.delay
        obs_age = float(ticks * inner.dt) if (job.delay > 0 or job.sensor.endswith("repaired")) else 0.0

        # Apply D1 global static buffer to nav_eff for field & MPPI consistently
        nav_field = (
            replace(nav, safety_clearance=nav.safety_clearance + g.static_extra_buffer)
            if g.static_extra_buffer > 0.0
            else nav
        )
        # Update MPPI dynamic packet age in place (same RNG/state)
        if mppi.cfg.obs_packet_age != obs_age:
            mppi.cfg = replace(mppi.cfg, obs_packet_age=obs_age)

        t0 = perf_counter()
        if job.controller == "cold":
            used_s2 = True
        else:
            fkw = dict(
                steps_per_phase=12,
                terminal_hold=0.5,
                dyn_const_buffer=g.dyn_const_buffer if g.dyn_margin_mode == "unified" else 0.0,
                dyn_conformal_q=g.dyn_conformal_q if g.dyn_margin_mode == "unified" else 0.0,
                obs_packet_age=obs_age if g.dyn_margin_mode == "unified" else 0.0,
                dt_ref_star=inner.dt,
                dyn_conformal_t_cap=g.dyn_conformal_t_cap if g.dyn_margin_mode == "unified" else None,
                dyn_conformal_cap=g.dyn_conformal_cap if g.dyn_margin_mode == "unified" else None,
            )
            fld = viability_field(
                model, fp, nav_field, grid_size=job.grid_size, min_linear_command=vmin, **fkw
            )
            u = field_action(fld.channels, model.turn, nav_field, inner.previous, vmin)
            ok, _ = accepts_certified(
                fld.channels,
                u,
                nav_field,
                model,
                fp,
                backup_raw=fld.backup_clearance,
                tier2=True,
                use_exact_offset=True,
                **fkw,
            )
            used_s2 = not ok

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

        latencies.append((perf_counter() - t0) * 1000.0)
        _, _, term, trunc, info = env.step(action)
        sweep.record(inner)
        if traffic is not None:
            traffic.verify(inner)
        for obstacle in inner.simulator.obstacle_list:
            if info["collision"] and inner.robot.geometry.intersects(obstacle.geometry):
                impact = "static" if obstacle.static else "moving"
            gap = min(gap, inner.robot.geometry.distance(obstacle.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    n_steps = inner._steps
    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return {
        "sim": "irsim",
        "bucket": job.bucket,
        "course": job.course,
        "split": job.split,
        "seed": job.seed,
        "profile": job.profile or "none",
        "sensor": job.sensor,
        "delay": job.delay,
        "controller": job.controller,
        "group_id": g.group_id,
        "outcome": outcome,
        "impact": impact,
        "steps": n_steps,
        "time_star": float(n_steps * inner.dt),
        "s2_steps": s2_steps,
        "s2_rate": float(s2_steps / max(1, n_steps)),
        "min_gap_L": float(gap),
        "swept_lo_L": float(sw["swept_lo_L"]),
        "swept_free": bool(sw["swept_lo_L"] > 0.0),
        "p50_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "traffic_score": None if traffic is None else float(traffic.score),
    }


def _run_magrobot(job: DynJob) -> dict:
    g = job.group
    sc = STRESS_SCENARIOS[job.course]
    vel_mode = sc.get("vel_mode", "known")
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"],
        robot_scale=sc["robot_scale"],
        delay=sc["delay"],
        env_type=sc["env_type"],
        dynamic_goal=sc.get("dynamic_goal", False),
    )
    dt_star = float(env.dt / (env.robot_length / 2.0))
    # On MagRobot, D1 global +0.15L is applied once via env.safe_dist (seen by both S1 & S2),
    # so keep mppi_cfg.static_extra_buffer=0.0 to avoid double-counting.
    mppi_cfg = _make_mppi_cfg(replace(g, static_extra_buffer=0.0), 0.0, dt_star)
    fkw = dict(
        grid_size=job.grid_size,
        dyn_const_buffer=g.dyn_const_buffer if g.dyn_margin_mode == "unified" else 0.0,
        dyn_conformal_q=g.dyn_conformal_q if g.dyn_margin_mode == "unified" else 0.0,
        dt_ref_star=dt_star,
        dyn_conformal_t_cap=g.dyn_conformal_t_cap if g.dyn_margin_mode == "unified" else None,
        dyn_conformal_cap=g.dyn_conformal_cap if g.dyn_margin_mode == "unified" else None,
    )
    if g.static_extra_buffer > 0.0:
        # Apply global +0.15L buffer cleanly on MagRobot via safe_dist wrapper in controller
        env_extra_mm = g.static_extra_buffer * float(env.robot_length)
    else:
        env_extra_mm = 0.0

    kind = "cold_mppi" if job.controller == "cold" else "field_gate"
    ctrl = FlowMicroController(
        None,
        kind=kind,
        vel_mode=vel_mode,
        seed=job.seed,
        matched_screen=True,
        mppi_config=mppi_cfg,
        field_kwargs=fkw,
        gate_mode="tier1_tier2",
    )
    try:
        random.seed(job.seed)
        obs, _ = env.reset(
            seed=job.seed,
            obstacle_num=sc["obstacle_num"],
            dynamic_goal=sc.get("dynamic_goal", False),
        )
        orig_safe_dist = env.safe_dist
        ms = []
        gap = float("inf")
        for _ in range(env.max_episode_steps):
            t0 = perf_counter()
            if env_extra_mm > 0.0:
                env.safe_dist = orig_safe_dist + env_extra_mm
            action = ctrl.predict(obs, env)
            if env_extra_mm > 0.0:
                env.safe_dist = orig_safe_dist
            ms.append((perf_counter() - t0) * 1000.0)
            obs, _, term, trunc, info = env.step(action)
            gap = min(gap, float(np.min(env.laser_data - env.rectangle_robot_scan)))
            if term or trunc:
                break
        outcome = "collision" if trunc else ("success" if info["is_success"] else "timeout")
        impact = ("static" if sc["is_static"] else "moving") if outcome == "collision" else None
        s2_steps = len(ms) if job.controller == "cold" else ctrl.ctrl.s2_triggers
        return {
            "sim": "magrobot",
            "bucket": job.bucket,
            "course": job.course,
            "split": "mag",
            "seed": job.seed,
            "profile": "none",
            "sensor": vel_mode,
            "delay": 0,
            "controller": job.controller,
            "group_id": g.group_id,
            "outcome": outcome,
            "impact": impact,
            "steps": len(ms),
            "time_star": float(len(ms) * dt_star),
            "s2_steps": s2_steps,
            "s2_rate": float(s2_steps / max(1, len(ms))),
            "min_gap_L": float(gap / env.robot_length),
            "swept_lo_L": float(max(0.0, gap / env.robot_length)) if outcome != "collision" else 0.0,
            "swept_free": outcome != "collision",
            "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "traffic_score": None,
        }
    finally:
        env.close()


def run_job(job: DynJob) -> dict:
    if job.sim == "magrobot":
        return _run_magrobot(job)
    return _run_irsim(job)


def build_jobs(groups: list[GroupSpec], n_seeds: int, grid_size: int) -> list[DynJob]:
    jobs: list[DynJob] = []
    splits = tuple(HOLDOUTS.keys())
    controllers = ("field_gate", "cold")

    # Bucket 1: Narrow pure-static (IR-SIM + MagRobot vessel/maze)
    b1_irsim = []
    for s in range(710000, 710000 + n_seeds):
        for sp in splits:
            b1_irsim.append(("right_angle", sp, s, 0.36, 0.40))
            b1_irsim.append(("braking_turn", sp, s, 0.36, 0.40))
            b1_irsim.append(("barn_static", sp, s, 0.39, 0.46))
    for course, sp, s, hw_lo, hw_hi in b1_irsim:
        for ctrl in controllers:
            for g in groups:
                jobs.append(DynJob("irsim", "B1_narrow_static", course, sp, s, None, "exact_tracked", 0, ctrl, grid_size, hw_lo, hw_hi, g))
    for s in range(711000, 711000 + 2 * n_seeds):
        for course in ("vessel_subgoal", "maze_subgoal"):
            for ctrl in controllers:
                for g in groups:
                    jobs.append(DynJob("magrobot", "B1_narrow_static", course, "mag", s, None, "known", 0, ctrl, grid_size, 0.0, 0.0, g))

    # Bucket 2: Uniform & non-uniform dynamic cut-ins
    for s in range(712000, 712000 + n_seeds):
        for sp in splits:
            for course in ("fast_cut_in", "dyna_barn"):
                for ctrl in controllers:
                    for g in groups:
                        jobs.append(DynJob("irsim", "B2_dynamic_cutin", course, sp, s, None, "exact_tracked", 0, ctrl, grid_size, 0.39, 0.46, g))
            for prof in PROFILES:
                for ctrl in controllers:
                    for g in groups:
                        jobs.append(DynJob("irsim", "B2_dynamic_cutin", "gate_sync", sp, s, prof, "exact_tracked", 0, ctrl, grid_size, 0.39, 0.46, g))

    # Bucket 3: Mixed static+dynamic narrow corridors (IR-SIM + MagRobot dynamic_1x_scandiff)
    for s in range(713000, 713000 + n_seeds):
        for sp in splits:
            for course in ("dyna_barn_mixed", "gate_bend", "gate_slalom", "gate_split"):
                for ctrl in controllers:
                    for g in groups:
                        jobs.append(DynJob("irsim", "B3_mixed_narrow", course, sp, s, None, "exact_tracked", 0, ctrl, grid_size, 0.39, 0.46, g))
    for s in range(714000, 714000 + 2 * n_seeds):
        for ctrl in controllers:
            for g in groups:
                jobs.append(DynJob("magrobot", "B3_mixed_narrow", "dynamic_1x_scandiff", "mag", s, None, "scan_diff", 0, ctrl, grid_size, 0.0, 0.0, g))

    # Bucket 4: Delayed & lossy sensing (exact_repaired, delay=2 -> packet age a* > 0)
    for s in range(715000, 715000 + n_seeds):
        for sp in splits:
            for prof in PROFILES:
                for ctrl in controllers:
                    for g in groups:
                        jobs.append(DynJob("irsim", "B4_delay_loss", "gate_sync", sp, s, prof, "exact_repaired", 2, ctrl, grid_size, 0.39, 0.46, g))
            for ctrl in controllers:
                for g in groups:
                    jobs.append(DynJob("irsim", "B4_delay_loss", "dyna_barn_mixed", sp, s, None, "exact_repaired", 2, ctrl, grid_size, 0.39, 0.46, g))
    return jobs


def summarize_with_bootstrap(rows: list[dict]) -> dict:
    from collections import defaultdict

    buckets_map = defaultdict(list)
    for r in rows:
        buckets_map[(r["controller"], r["bucket"], r["group_id"])].append(r)
        buckets_map[(r["controller"], "ALL", r["group_id"])].append(r)
        if r["sim"] == "magrobot":
            buckets_map[(r["controller"], f"MAG_{r['course']}", r["group_id"])].append(r)

    out = {}
    for key, rs in sorted(buckets_map.items()):
        clusters = np.array([r["seed"] for r in rs])
        sr = cluster_estimate([float(r["outcome"] == "success") for r in rs], clusters, n_boot=2000)
        cr = cluster_estimate([float(r["outcome"] == "collision") for r in rs], clusters, n_boot=2000)
        cr_stat = cluster_estimate([float(r["outcome"] == "collision" and r["impact"] == "static") for r in rs], clusters, n_boot=2000)
        cr_mov = cluster_estimate([float(r["outcome"] == "collision" and r["impact"] == "moving") for r in rs], clusters, n_boot=2000)
        to = cluster_estimate([float(r["outcome"] == "timeout") for r in rs], clusters, n_boot=2000)
        sw = cluster_estimate([float(r["swept_free"]) for r in rs], clusters, n_boot=2000)
        s2 = cluster_estimate([float(r["s2_rate"]) for r in rs], clusters, n_boot=2000)
        t_succ = cluster_estimate([float(r["time_star"]) if r["outcome"] == "success" else np.nan for r in rs], clusters, n_boot=2000)
        out["|".join(key)] = {
            "n": len(rs),
            "sr": round(sr["point"], 4), "sr_ci": [round(sr["lo"], 4), round(sr["hi"], 4)],
            "cr": round(cr["point"], 4), "cr_ci": [round(cr["lo"], 4), round(cr["hi"], 4)],
            "cr_static": round(cr_stat["point"], 4),
            "cr_moving": round(cr_mov["point"], 4),
            "to": round(to["point"], 4),
            "swept_free": round(sw["point"], 4), "swept_free_ci": [round(sw["lo"], 4), round(sw["hi"], 4)],
            "s2_rate": round(s2["point"], 4),
            "time_star_succ": None if t_succ is None else round(t_succ["point"], 3),
            "p50_ms": round(float(np.median([r["p50_ms"] for r in rs])), 3),
            "p95_ms": round(float(np.percentile([r["p95_ms"] for r in rs], 95)), 3),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=6)
    p.add_argument("--n-cal", type=int, default=240)
    p.add_argument("--grid-size", type=int, default=11)
    p.add_argument("--t-cap", type=float, default=0.85)
    p.add_argument("--r-cap", type=float, default=0.65)
    p.add_argument("--cal-source", choices=("mixed_2d", "traffic_2d"), default="traffic_2d")
    p.add_argument("--cal-file", type=Path, default=None)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/dyn_ablation"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    if a.cal_file is not None and a.cal_file.exists():
        cal = json.loads(a.cal_file.read_text())
        print(f"=== [1] Loaded existing 2D calibration from {a.cal_file} ===", flush=True)
    else:
        print(f"=== [1] Running disjoint 2D conformal calibration (n_cal={a.n_cal}) ===", flush=True)
        cal = run_2d_calibration(a.workers, n_cal=a.n_cal)
        (a.out / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2), flush=True)
    if a.calibrate_only:
        return

    q90 = cal[a.cal_source]["q90"]
    q95 = cal[a.cal_source]["q95"]
    groups = build_groups(q90, q95, t_cap=a.t_cap, r_cap=a.r_cap)
    jobs = build_jobs(groups, a.n_seeds, a.grid_size)
    print(
        f"=== [2] Running {len(jobs)} D0-D3 paired episodes on {a.workers} workers "
        f"(q90={q90}, q95={q95}, t_cap={a.t_cap}, r_cap={a.r_cap}) ===",
        flush=True,
    )
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.map(run_job, jobs, chunksize=6), 1):
            rows.append(res)
            if i % 500 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter() - t0:.1f}s)", flush=True)

    with (a.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize_with_bootstrap(rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Plan 1 (D0-D3) Summary ({perf_counter()-t0:.1f}s) ===")
    for k, v in summary.items():
        ctrl, bucket, gid = k.split("|")
        if bucket in ("B1_narrow_static", "B2_dynamic_cutin", "B3_mixed_narrow", "B4_delay_loss", "ALL"):
            print(
                f"{ctrl:10s} | {bucket:16s} | {gid:11s} | "
                f"SR={v['sr']*100:5.1f}% CR={v['cr']*100:4.1f}% (S={v['cr_static']*100:4.1f} M={v['cr_moving']*100:4.1f}) "
                f"TO={v['to']*100:4.1f}% SwFree={v['swept_free']*100:5.1f}% S2={v['s2_rate']*100:5.1f}% "
                f"t*={v['time_star_succ']} p95={v['p95_ms']:5.2f}ms"
            )


if __name__ == "__main__":
    main()
