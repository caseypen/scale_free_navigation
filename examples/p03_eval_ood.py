"""P0-3 Controlled Evaluation Across All 4 Generalization Axes + Paired Cluster-Bootstrap 95% CIs.

Evaluates equal-budget models A (RawPoints+Pi), B (Pure-Kinematic Grid+Pi), C (Full DCSVF+Pi)
across paired training seeds (31, 47, 83), in BOTH:
  - `pure_s1`: raw unmodified neural policy (0% S1.5, 0% S2, 0% occlusion guard) — isolates pure representation!
  - `dual_v2`: unified verified dual-system (fixed P0-2 Tier-2 verifier, S1.5 HOCBF, S2 MPPI, VoR=OFF)

Four Generalization Axes (zero overlap with training seeds or domains):
  1. `seen_pi`          : IR-SIM unseen layouts, seen Pi split (`split="train"`, 24 layouts x 3 seeds = 72/rep)
  2. `unseen_combo`     : IR-SIM unseen layouts, HELD-OUT Pi combinations (`HOLDOUTS`, 72 layouts x 3 seeds = 216/rep) [PRIMARY]
  3. `ood_extreme_weak` : IR-SIM extreme out-of-range weak brake [0.28, 0.45] + heavy lag [0.50, 0.75] (24 layouts x 3 seeds = 72/rep)
     `ood_extreme_agile`: IR-SIM extreme agile microrobot-like brake [8.0, 14.0] + lag [0.015, 0.035], min_v=0 (24 layouts x 3 seeds = 72/rep)
  4. `fleet_external`   : Zero-shot unseen simulator FleetWorld (Limo 64 + Scout 64, x 3 seeds = 384/rep)
     `zhou_external`    : Zero-shot unseen 6.0 mm MagRobot Stress All-9 (144 scenes x 3 seeds = 432/rep)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_limo_scout_dcsvf import robot_drive_and_fp
from examples.bench_zhou_locked import DYNAMIC_STRESS_KEYS, STATIC_STRESS_KEYS, STRESS_SUITE
from examples.fleet_scenarios import (
    CLEARANCE,
    DT,
    HardwareMismatchPlant,
    SCENARIO_NAMES,
    load_fleet_world_module,
    make_fleet_scenario,
)
from examples.p03_collect import _subsample_nav
from examples.p03_models import (
    P03ControllerPolicyAdapter,
    P03RepresentationPolicy,
    build_co_registered_obs,
)
from examples.study_theory_v2_p3_unified import (
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_mppi_cfg,
)
from scale_free_nav import (
    Capability,
    DriveParameters,
    HOLDOUTS,
    Observation,
    OnlinePlantID,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    native,
)
from shapely.geometry import box
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    MAX_ACCELERATION,
    MAX_ANGULAR_ACCELERATION,
    MAX_ANGULAR_VELOCITY,
    MAX_VELOCITY,
    extract_scan,
    make_magrobot_stress_env,
    normalize_action,
)
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.vor_network import UnifiedScaleFreeController


def _worker_init() -> None:
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")


@lru_cache(maxsize=32)
def _load_p03(path: str) -> P03RepresentationPolicy:
    return P03RepresentationPolicy.load(path, device="cpu")


def _sample_extreme_cap(kind: str, seed: int) -> tuple[Capability, float]:
    rng = np.random.default_rng(seed + (101 if kind == "ood_extreme_weak" else 202))
    if kind == "ood_extreme_weak":
        # Strictly outside training braking [0.65, 4.20] and linear_lag [0.02, 0.45]!
        cap = Capability(
            length=float(rng.uniform(0.65, 0.95)),
            speed=float(rng.uniform(0.85, 1.25)),
            turn=float(rng.uniform(0.85, 1.45)),
            acceleration=float(rng.uniform(0.50, 0.90)),
            braking=float(rng.uniform(0.28, 0.45)),
            angular_acceleration=float(rng.uniform(1.0, 1.8)),
            linear_lag=float(rng.uniform(0.50, 0.75)),
            angular_lag=float(rng.uniform(0.30, 0.50)),
            aspect=float(rng.uniform(0.35, 0.65)),
        )
        return cap, -1.0
    if kind == "ood_extreme_agile":
        # Strictly outside training braking max 4.20 (matches 6mm MagRobot low-Re regime!)
        cap = Capability(
            length=float(rng.uniform(0.005, 0.012)),
            speed=float(rng.uniform(0.002, 0.005)),
            turn=float(rng.uniform(1.8, 3.8)),
            acceleration=float(rng.uniform(8.0, 14.0)),
            braking=float(rng.uniform(8.0, 14.0)),
            angular_acceleration=float(rng.uniform(8.0, 16.0)),
            linear_lag=float(rng.uniform(0.015, 0.035)),
            angular_lag=float(rng.uniform(0.015, 0.035)),
            aspect=float(rng.uniform(0.40, 0.60)),
        )
        return cap, 0.0
    raise ValueError(kind)


# ===========================================================================
# IR-SIM Axes 1, 2, 3 Worker
# ===========================================================================
_IR_ENV: CapabilityEnv | None = None


def _ir_init():
    global _IR_ENV
    _worker_init()
    _IR_ENV = CapabilityEnv("lidar_vel")


def _ir_p03_worker(job: dict) -> dict:
    env = _IR_ENV
    assert env is not None
    axis = job["axis"]
    opts = {
        "course": job["course"],
        "half_width_range": (0.72, 0.88),
        "min_linear_command": -1.0,
    }
    if axis in ("ood_extreme_weak", "ood_extreme_agile"):
        cap, min_v = _sample_extreme_cap(axis, int(job["layout_seed"]))
        opts["capability"] = cap
        opts["min_linear_command"] = min_v
    else:
        opts["split"] = job["split"]

    env.reset(seed=int(job["layout_seed"]), options=opts)
    inner = env._episode
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    sensor = TrackSensor("exact_visible", 0, int(job["layout_seed"]))
    sweep = SweepLog(inner, 256)

    pol_raw = _load_p03(job["ckpt"])
    rep = pol_raw.rep
    mode = job["mode"]  # "pure_s1" | "dual_v2"

    ctrl = None
    if mode == "dual_v2":
        mcfg = v2_mppi_cfg(0.0, inner.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.032)
        ctrl = UnifiedScaleFreeController(
            P03ControllerPolicyAdapter(pol_raw),
            mppi_config=deepcopy(mcfg),
            seed=int(job["layout_seed"]) + 7_100_000,
            use_guidance=True,
            use_warm_start=True,
            use_dyn_screen=True,
            use_vor_gate=False,
            use_learned_frontier=False,
            enable_goal_lead=True,
            gate_mode="tier1_tier2",
            field_kwargs={"backup_model": "full"},
            use_s15_projection=True,
            s15_cbf_rate="hocbf",
            s15_dt_hold=0.80,
            s15_hocbf_scale=0.85,
            s15_cbf_margin=0.025,
            s15_verify_mode="full",
            use_occlusion_guard=True,
            occ_v_peek=OCC_V_PEEK,
            occ_peek_buffer_L=OCC_PEEK_BUF,
        )

    gap = float("inf")
    steps = 0
    ms = []
    while True:
        nav = sensor.observe(inner, inner.navigation_observation())
        t0 = perf_counter()
        nav32 = _subsample_nav(nav, 32)
        bundle = build_co_registered_obs(
            model, fp, nav32,
            aspect=inner.footprint_width, dt_star=inner.dt, prev_u=inner.previous, min_v=vmin,
        )
        if mode == "pure_s1":
            if rep == "A":
                chunk, _ = pol_raw.propose_chunk(bundle["raw_pts"], bundle["aux"], bundle["fp_verts"], min_linear_command=vmin)
            else:
                chunk, _ = pol_raw.propose_chunk(
                    bundle["field_b" if rep == "B" else "field_c"], bundle["aux"], min_linear_command=vmin
                )
            act = chunk[0]
        else:
            obs_d = {
                "field": bundle["field_c"],  # physics verifier & progress gate always read true passive F2^zero!
                "aux": bundle["aux"],
                "backup_raw": bundle["backup_raw_c"],
                "grid_obs_matched": False,
            }
            # Pass bundle as obs_spatial via a lightweight wrapper dict for the policy adapter
            obs_ctrl = dict(obs_d)
            # Temporarily attach bundle so P03ControllerPolicyAdapter reads A/B/C cleanly while verifier uses obs_d['field']
            pol_adapter = ctrl.policy
            pol_adapter._bundle = bundle
            act, _ = ctrl.act(
                obs_ctrl, model, fp, nav, aspect=inner.footprint_width,
                min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=0.0,
            )
        ms.append((perf_counter() - t0) * 1e3)
        _, _, term, trunc, info = env.step(act)
        steps += 1
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return dict(
        axis=axis, mode=mode, rep=rep, train_seed=int(job["train_seed"]),
        course=job["course"], split=job.get("split", axis), layout_seed=int(job["layout_seed"]),
        key=f"{axis}|{job.get('split', axis)}|{job['course']}|{job['layout_seed']}|{job['train_seed']}",
        outcome=outcome,
        arrival=int(outcome == "success"),
        strict=int(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        collision=int(outcome == "collision"),
        s2_rate=round(ctrl.s2_triggers / max(1, steps), 4) if ctrl is not None else 0.0,
        p50_ms=round(float(np.median(ms)), 2),
    )


# Patch adapter cleanly so obs_spatial stays numpy for UnifiedScaleFreeController while policy reads A/B/C
class _BundleAdapter:
    vor_head = None

    def __init__(self, model: P03RepresentationPolicy):
        self.model = model
        self.rep = model.rep
        self._bundle: dict | None = None

    def propose_chunk(self, obs_spatial, aux, obs_polar=None, *, min_linear_command: float = -1.0):
        b = self._bundle
        assert b is not None
        if self.rep == "A":
            return self.model.propose_chunk(b["raw_pts"], b["aux"], b["fp_verts"], min_linear_command=min_linear_command)
        key = "field_b" if self.rep == "B" else "field_c"
        return self.model.propose_chunk(b[key], b["aux"], min_linear_command=min_linear_command)


P03ControllerPolicyAdapter = _BundleAdapter  # noqa: F811


# ===========================================================================
# Axis 4a: External Unseen Simulator — FleetWorld Limo (64) & Scout (64)
# ===========================================================================
def _fleet_p03_worker(job: dict) -> list[dict]:
    pol_raw = _load_p03(job["ckpt"])
    rep = pol_raw.rep
    mode = job["mode"]  # "pure_s1" | "dual_v2"
    train_seed = int(job["train_seed"])
    fw_mod, _ = load_fleet_world_module()
    out = []

    for pay in job["payloads"]:
        cfg = deepcopy(pay["cfg"])
        world = fw_mod.FleetWorld(cfg)
        plant = HardwareMismatchPlant(cfg["robots"], pay["hw_mismatch"])
        initial_gap = float(np.min(world.minimum_gap))
        goals = np.asarray(cfg["goals"], dtype=float)
        n_rob = len(cfg["robots"])
        seed_ep = int(pay["seed"])
        rob_meta = [robot_drive_and_fp(r) for r in cfg["robots"]]
        oids = [OnlinePlantID(rob_meta[i][0], DT, v_min=cfg["robots"][i]["v_min"]) for i in range(n_rob)]

        ctrls = []
        if mode == "dual_v2":
            mppi_cfg = ScaleFreeMPPIConfig(
                horizon=12, dt_star=0.24, n_samples=64, n_iters=2,
                proj_frac=0.50, proj_horizon=4, proj_cbf_margin=0.045,
            )
            for idx in range(n_rob):
                c_obj = UnifiedScaleFreeController(
                    _BundleAdapter(pol_raw), mppi_config=deepcopy(mppi_cfg), seed=seed_ep + 1009 * idx,
                    margin=0.055, use_guidance=True, use_warm_start=True, use_dyn_screen=True,
                    use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
                    gate_mode="tier1_tier2", field_kwargs={"backup_model": "full"},
                    use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
                    s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
                )
                c_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
                ctrls.append(c_obj)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        s2_steps = 0
        total_ctrl_steps = 0

        for _ in range(int(cfg["simulation"]["max_steps"])):
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            for i in range(n_rob):
                phys, fp, aspect, min_v_cmd = rob_meta[i]
                if world.goal_reached[i]:
                    nom_cmds[i] = 0.0; prev_us[i] = 0.0
                    continue
                pose = world.poses[i]
                data = world.observe(i)
                mask = np.asarray(data["mask"], dtype=bool)
                pts_w = np.asarray(data["points"], dtype=float)[mask]
                vels_w = np.asarray(data["velocities"], dtype=float)[mask]
                c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
                if len(pts_w) > 0:
                    dp = pts_w - pose[:2]
                    pts_b = np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]))
                    vels_b = np.column_stack((c * vels_w[:, 0] + s * vels_w[:, 1], -s * vels_w[:, 0] + c * vels_w[:, 1]))
                else:
                    pts_b = np.zeros((0, 2)); vels_b = np.zeros((0, 2))
                dg = goals[i, :2] - pose[:2]
                g_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)

                d_use = oids[i].adapted_drive()
                dt_star = DT / phys.time_scale
                clr_use = oids[i].recommended_clearance_m(0.024)
                nav_dense = Observation.from_physical(
                    phys, pts_b, [actual[i, 0], actual[i, 1]], g_b,
                    obstacle_velocity=vels_b, safety_clearance=clr_use,
                )
                nav32 = _subsample_nav(nav_dense, 32)
                if oids[i].delay_hat > 0:
                    nav_dense = oids[i].compensate_nav(nav_dense, d_use)
                    nav32 = oids[i].compensate_nav(nav32, d_use)
                bundle = build_co_registered_obs(
                    d_use, fp, nav32, aspect=aspect, dt_star=dt_star, prev_u=prev_us[i], min_v=min_v_cmd,
                )
                if mode == "pure_s1":
                    if rep == "A":
                        chunk, _ = pol_raw.propose_chunk(bundle["raw_pts"], bundle["aux"], bundle["fp_verts"], min_linear_command=min_v_cmd)
                    else:
                        chunk, _ = pol_raw.propose_chunk(bundle["field_b" if rep == "B" else "field_c"], bundle["aux"], min_linear_command=min_v_cmd)
                    u_norm = chunk[0]
                else:
                    ctrls[i].policy._bundle = bundle
                    obs_d = {"field": bundle["field_c"], "aux": bundle["aux"], "backup_raw": bundle["backup_raw_c"], "grid_obs_matched": False}
                    u_norm, used_s2 = ctrls[i].act(
                        obs_d, d_use, fp, nav_dense,
                        aspect=aspect, min_linear_command=min_v_cmd, prev_u=prev_us[i], dt_star=dt_star,
                    )
                    s2_steps += int(used_s2)
                total_ctrl_steps += 1
                u_norm = np.array([np.clip(float(u_norm[0]), min_v_cmd, 1.0), np.clip(float(u_norm[1]), -1.0, 1.0)])
                prev_us[i] = u_norm
                nom_cmds[i] = oids[i].invert_command(u_norm[0] * phys.v_max, u_norm[1] * phys.omega_max)

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            for i in range(n_rob):
                oids[i].update(actual[i], nom_cmds[i], world.actual[i])
            unresolved |= bool(np.any(res["clearance_unresolved"]) or np.any(res["collision_unresolved"]))
            minimum_gap = min(minimum_gap, float(np.min(res["minimum_gap"])))
            if res["collision"]:
                terminal = "collision"; break
            if world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001:
                terminal = "arrival"; break

        reached = (terminal == "arrival")
        strict_arr = bool(reached and (not unresolved) and (minimum_gap >= CLEARANCE - 1e-9))
        rk = pay["robot_key"]
        out.append(dict(
            axis=f"fleet_{rk}", mode=mode, rep=rep, train_seed=train_seed,
            course=pay["scenario"], split=rk, layout_seed=seed_ep,
            key=f"fleet_{rk}|{pay['scenario']}|{seed_ep}|{train_seed}",
            outcome=terminal,
            arrival=int(reached),
            strict=int(strict_arr),
            collision=int(terminal == "collision"),
            s2_rate=round(s2_steps / max(1, total_ctrl_steps), 4) if mode == "dual_v2" else 0.0,
            p50_ms=0.0,
        ))
    return out


# ===========================================================================
# Axis 4b: External Unseen 6.0 mm MagRobot Stress All-9 (Zero-Shot Cross-Scale!)
# ===========================================================================
def _zhou_p03_worker(job: dict) -> list[dict]:
    pol_raw = _load_p03(job["ckpt"])
    rep = pol_raw.rep
    mode = job["mode"]
    train_seed = int(job["train_seed"])
    scenario_name = job["scenario"]
    seeds = job["seeds"]
    sc = STRESS_SUITE[scenario_name]
    is_static = bool(sc["is_static"])
    vel_mode = "none" if is_static else "known"
    use_conf = bool(sc["delay"] > 0.0)

    env = make_magrobot_stress_env(
        is_static=sc["is_static"], obstacle_num=sc["obstacle_num"],
        robot_scale=sc["robot_scale"], delay=sc["delay"],
        env_type=sc["env_type"], dynamic_goal=sc["dynamic_goal"],
    )
    rows = []
    try:
        for s in seeds:
            np.random.seed(s)
            random.seed(s)
            env.reset(seed=s, obstacle_num=env.obstacle_num, dynamic_goal=env.dynamic_goal)
            L = float(env.robot_length)
            W = float(env.robot_width)
            aspect = W / L
            fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
            phys = DriveParameters(L, MAX_VELOCITY, MAX_ANGULAR_VELOCITY, MAX_ACCELERATION, MAX_ACCELERATION, MAX_ANGULAR_ACCELERATION, 1.0, 1.0)
            d_model = phys.dimensionless()
            dt_star = float(env.dt) / phys.time_scale
            clr = float(env.safe_dist)

            ctrl = None
            if mode == "dual_v2":
                mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)
                ctrl = UnifiedScaleFreeController(
                    _BundleAdapter(pol_raw), mppi_config=deepcopy(mcfg), seed=s,
                    use_guidance=True, use_warm_start=True, use_dyn_screen=True,
                    use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
                    gate_mode="tier1_tier2", field_kwargs={"backup_model": "full"},
                    use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
                    s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
                    use_occlusion_guard=bool(not is_static), occ_v_peek=OCC_V_PEEK, occ_peek_buffer_L=OCC_PEEK_BUF,
                )

            prev_u = np.zeros(2, dtype=float)
            steps = 0
            outcome = "timeout"
            for _ in range(int(env.max_episode_steps)):
                pts96, vel96, _, _ = extract_scan(env, n_rays=96, vel_mode=vel_mode)
                pts32, vel32, _, _ = extract_scan(env, n_rays=32, vel_mode=vel_mode)
                c, sn = np.cos(env.robot.yaw), np.sin(env.robot.yaw)
                tgt = getattr(env, "sub_goal", env.goal)
                gw = np.array([tgt.x - env.robot.x, tgt.y - env.robot.y])
                goal_b = np.array([c * gw[0] + sn * gw[1], -sn * gw[0] + c * gw[1]])
                v_cur = [float(env.robot.vx), float(env.robot.vw)]
                nav32 = Observation.from_physical(phys, pts32, v_cur, goal_b, obstacle_velocity=vel32, safety_clearance=clr)
                nav96 = Observation.from_physical(phys, pts96, v_cur, goal_b, obstacle_velocity=vel96, safety_clearance=clr)
                bundle = build_co_registered_obs(d_model, fp, nav32, aspect=aspect, dt_star=dt_star, prev_u=prev_u, min_v=0.0)
                if mode == "pure_s1":
                    if rep == "A":
                        chunk, _ = pol_raw.propose_chunk(bundle["raw_pts"], bundle["aux"], bundle["fp_verts"], min_linear_command=0.0)
                    else:
                        chunk, _ = pol_raw.propose_chunk(bundle["field_b" if rep == "B" else "field_c"], bundle["aux"], min_linear_command=0.0)
                    u_norm = chunk[0]
                else:
                    ctrl.policy._bundle = bundle
                    obs_d = {"field": bundle["field_c"], "aux": bundle["aux"], "backup_raw": bundle["backup_raw_c"], "grid_obs_matched": False}
                    u_norm, _ = ctrl.act(
                        obs_d, d_model, fp, nav96, aspect=aspect,
                        min_linear_command=0.0, prev_u=prev_u, dt_star=dt_star,
                    )
                u_fwd = np.array([np.clip(float(u_norm[0]), 0.0, 1.0), np.clip(float(u_norm[1]), -1.0, 1.0)])
                prev_u = u_fwd.copy()
                act_env = normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)
                _, _, term, trunc, info = env.step(act_env)
                steps += 1
                if term or trunc:
                    outcome = "collision" if trunc else ("success" if info.get("is_success", False) else "timeout")
                    break

            rows.append(dict(
                axis="zhou_magrobot", mode=mode, rep=rep, train_seed=train_seed,
                course=scenario_name, split="dyn" if not is_static else "stat", layout_seed=int(s),
                key=f"zhou_magrobot|{scenario_name}|{s}|{train_seed}",
                outcome=outcome,
                arrival=int(outcome == "success"),
                strict=int(outcome == "success"),
                collision=int(outcome == "collision"),
                s2_rate=round(ctrl.s2_triggers / max(1, steps), 4) if ctrl is not None else 0.0,
                p50_ms=0.0,
            ))
    finally:
        env.close()
    return rows


# ===========================================================================
# Paired Cluster-Bootstrap 95% CIs (by layout_seed cluster, 30,000 resamples)
# ===========================================================================
def paired_cluster_bootstrap(rows: list[dict], axis: str, mode: str, r1: str, r2: str, metric: str = "strict", n_boot: int = 30000) -> dict:
    m1 = {r["key"]: r for r in rows if r["axis"] == axis and r["mode"] == mode and r["rep"] == r1}
    m2 = {r["key"]: r for r in rows if r["axis"] == axis and r["mode"] == mode and r["rep"] == r2}
    keys = sorted(set(m1) & set(m2))
    assert len(keys) > 0, f"No paired keys for {axis} {mode} {r1} vs {r2}"
    # Group by layout_seed cluster
    clusters: dict[int, list[float]] = {}
    v1_all, v2_all = [], []
    for k in keys:
        a_v = float(m1[k][metric])
        b_v = float(m2[k][metric])
        v1_all.append(a_v); v2_all.append(b_v)
        cid = int(m1[k]["layout_seed"])
        clusters.setdefault(cid, []).append(a_v - b_v)
    c_sums = np.array([sum(v) for v in clusters.values()], dtype=float)
    c_cnts = np.array([len(v) for v in clusters.values()], dtype=float)
    rng = np.random.default_rng(20261222)
    idx = rng.integers(0, len(c_sums), size=(n_boot, len(c_sums)))
    deltas = 100.0 * (c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(
        n_pairs=len(keys),
        n_clusters=len(c_sums),
        r1_pct=round(100.0 * float(np.mean(v1_all)), 2),
        r2_pct=round(100.0 * float(np.mean(v2_all)), 2),
        delta_pp=round(100.0 * float(np.mean(v1_all) - np.mean(v2_all)), 2),
        ci95=[round(float(lo), 2), round(float(hi), 2)],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--prefix", type=str, default="bc", help="'bc' or 'ppo'")
    p.add_argument("--suffix", type=str, default="", help="'' for bc, '_ema' for ppo")
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 47, 83])
    p.add_argument("--modes", nargs="+", default=["pure_s1", "dual_v2"])
    p.add_argument("--include-fleet", action="store_true")
    p.add_argument("--include-zhou", action="store_true")
    p.add_argument("--zhou-seeds", type=int, default=16)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ir_jobs = []
    splits_ho = tuple(HOLDOUTS.keys())
    courses = ("gate_bend", "gate_slalom", "gate_split")

    for rep in ("A", "B", "C"):
        for sd in a.seeds:
            ckpt = str(a.model_dir / f"{a.prefix}_{rep}_s{sd}{a.suffix}.pt")
            assert Path(ckpt).exists(), f"Missing {ckpt}"
            for mode in a.modes:
                # Axis 1: Seen Pi (24 layouts)
                for ls in range(971000, 971008):
                    for c in courses:
                        ir_jobs.append(dict(axis="seen_pi", split="train", course=c, layout_seed=ls, rep=rep, train_seed=sd, mode=mode, ckpt=ckpt))
                # Axis 2: Unseen Pi Combinations (HOLDOUTS, 72 layouts — PRIMARY!)
                for ls in range(972000, 972008):
                    for sp in splits_ho:
                        for c in courses:
                            ir_jobs.append(dict(axis="unseen_combo", split=sp, course=c, layout_seed=ls, rep=rep, train_seed=sd, mode=mode, ckpt=ckpt))
                # Axis 3a: Extreme Weak-Brake / Heavy-Lag OOD (24 layouts)
                for ls in range(973000, 973008):
                    for c in courses:
                        ir_jobs.append(dict(axis="ood_extreme_weak", split="ood_weak", course=c, layout_seed=ls, rep=rep, train_seed=sd, mode=mode, ckpt=ckpt))
                # Axis 3b: Extreme Agile Microrobot-like OOD (24 layouts)
                for ls in range(974000, 974008):
                    for c in courses:
                        ir_jobs.append(dict(axis="ood_extreme_agile", split="ood_agile", course=c, layout_seed=ls, rep=rep, train_seed=sd, mode=mode, ckpt=ckpt))

    t0 = perf_counter()
    print(f"[P0-3 Eval ({a.prefix})] Running {len(ir_jobs)} IR-SIM episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_ir_init) as pool:
        rows = list(pool.map(_ir_p03_worker, ir_jobs, chunksize=4))
    print(f"  IR-SIM done in {perf_counter()-t0:.1f}s", flush=True)

    if a.include_fleet:
        t1 = perf_counter()
        f_pays = [make_fleet_scenario(rk, sc, sd) for rk in ("limo", "scout") for sc in SCENARIO_NAMES for sd in range(960000, 960016)]
        f_jobs = []
        for rep in ("A", "B", "C"):
            for sd in a.seeds:
                ckpt = str(a.model_dir / f"{a.prefix}_{rep}_s{sd}{a.suffix}.pt")
                for mode in a.modes:
                    for i in range(0, len(f_pays), 4):
                        f_jobs.append(dict(ckpt=ckpt, mode=mode, train_seed=sd, payloads=f_pays[i:i+4]))
        print(f"[P0-3 Eval ({a.prefix})] Running {len(f_jobs)*4} FleetWorld episodes on {a.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
            for ch in pool.map(_fleet_p03_worker, f_jobs):
                rows.extend(ch)
        print(f"  FleetWorld done in {perf_counter()-t1:.1f}s", flush=True)

    if a.include_zhou:
        t2 = perf_counter()
        z_jobs = []
        for rep in ("A", "B", "C"):
            for sd in a.seeds:
                ckpt = str(a.model_dir / f"{a.prefix}_{rep}_s{sd}{a.suffix}.pt")
                for mode in a.modes:
                    for sc in STRESS_SUITE:
                        for s0 in range(930000, 930000 + a.zhou_seeds, 8):
                            z_jobs.append(dict(ckpt=ckpt, mode=mode, train_seed=sd, scenario=sc, seeds=list(range(s0, min(s0 + 8, 930000 + a.zhou_seeds)))))
        print(f"[P0-3 Eval ({a.prefix})] Running {len(z_jobs)*8} Zhou 6mm MagRobot episodes on {a.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
            for ch in pool.map(_zhou_p03_worker, z_jobs):
                rows.extend(ch)
        print(f"  Zhou MagRobot done in {perf_counter()-t2:.1f}s", flush=True)

    with (a.out / f"eval_{a.prefix}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    axes = ["seen_pi", "unseen_combo", "ood_extreme_weak", "ood_extreme_agile"]
    if a.include_fleet:
        axes.extend(["fleet_limo", "fleet_scout"])
    if a.include_zhou:
        axes.append("zhou_magrobot")

    summary = {"prefix": a.prefix, "seeds": a.seeds, "modes": a.modes, "results": {}, "contrasts": {}}
    print(f"\n================ P0-3 SUMMARY ({a.prefix}) ================")
    for mode in a.modes:
        summary["results"][mode] = {}
        summary["contrasts"][mode] = {}
        print(f"\n--- Mode: {mode} ---")
        for ax in axes:
            summary["results"][mode][ax] = {}
            line_parts = []
            for rep in ("A", "B", "C"):
                sub = [r for r in rows if r["axis"] == ax and r["mode"] == mode and r["rep"] == rep]
                d = dict(
                    n=len(sub),
                    strict=round(100.0 * float(np.mean([r["strict"] for r in sub])), 2),
                    arrival=round(100.0 * float(np.mean([r["arrival"] for r in sub])), 2),
                    cr=round(100.0 * float(np.mean([r["collision"] for r in sub])), 2),
                    s2=round(100.0 * float(np.mean([r["s2_rate"] for r in sub])), 1),
                )
                summary["results"][mode][ax][rep] = d
                line_parts.append(f"{rep}:{d['strict']:5.2f}% (Arr={d['arrival']:5.1f} CR={d['cr']:4.1f} S2={d['s2']:4.1f})")
            ca = paired_cluster_bootstrap(rows, ax, mode, "C", "A", "strict")
            cb = paired_cluster_bootstrap(rows, ax, mode, "C", "B", "strict")
            ba = paired_cluster_bootstrap(rows, ax, mode, "B", "A", "strict")
            summary["contrasts"][mode][ax] = {"C-A": ca, "C-B": cb, "B-A": ba}
            print(f"  {ax:18s} | " + " | ".join(line_parts))
            print(f"                     | C-A: {ca['delta_pp']:+6.2f} pp {ca['ci95']} | C-B: {cb['delta_pp']:+6.2f} pp {cb['ci95']} | B-A: {ba['delta_pp']:+6.2f} pp {ba['ci95']}")

    (a.out / f"summary_{a.prefix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[P0-3 EVAL COMPLETE] -> {a.out / f'summary_{a.prefix}.json'}")


if __name__ == "__main__":
    main()
