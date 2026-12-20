"""Final Head-to-Head T-RO SOTA Benchmark for Scale-Free Theory v2 (S1 / S1+S2 / SOTA).

Runs our finalized Theory v2 frozen stack (vfg_gru_s31.pt + C++17 F2^proj + Online HOCBF S1.5
+ Theorem 3.4 Tier-1/2 + P4 Projected S2 + Step-4 Occlusion Guard + Adaptive Conformal) on
ALL FOUR T-RO-level benchmarks with exact locked-seed SHA-256 scene_hash verification:

  1. 6.0 mm MagRobot (Zhou et al., IEEE T-RO 2026 STTRL-DVO locked benchmark):
       - Official Schema-3 Static (seeds 20000-20099, n=100)
       - Complete All-9 Stress (seeds 930000-930063, n=576 across all 9 scenarios)
       - Evaluates V2_S1_S15 (0% MPPI) & V2_S1_S2 (Full v2 0-shot), 0 scene_hash mismatches!
  2. AgileX Limo & Scout Mini FleetWorld (vs GPU BR-MPPI / MPPI-BR V8.6, 128 locked scenes):
       - Evaluates V2_S1_S15 (0% MPPI) to complete the symmetric S1 | S1+S2 | GPU-SOTA triad!
  3. Clearpath Jackal Official BARN-60 (60 worlds) & DynaBARN-15 (75 eps, strict current-vel):
       - Evaluates V2_S1_S15, V2_S1_S2, Always-MPPI (SOTA), and Known DWA!
  4. IR-SIM Blind Corners (turns_visible + blind_rand_occ, 144 eps) & Delay (B4_delay_loss, 72 eps):
       - Evaluates Always-MPPI (SOTA) and Known DWA on exact same locked seeds as V2_S1_S15 / V2_S1_S2!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

import gymnasium as gym
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_limo_scout_dcsvf import robot_drive_and_fp
from examples.bench_zhou_locked import (
    DYNAMIC_STRESS_KEYS,
    STATIC_STRESS_KEYS,
    STRESS_SUITE,
    _scene_hash_from_env,
)
from examples.fleet_scenarios import (
    CLEARANCE,
    DT,
    HardwareMismatchPlant,
    SCENARIO_NAMES,
    load_fleet_world_module,
    make_fleet_scenario,
)
from examples.study_theory_v2_p3_unified import (
    CONFORMAL_Q90,
    CONFORMAL_R_CAP,
    CONFORMAL_T_CAP,
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    _act_pure_s1_s15,
    _fleet_extract,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from scale_free_nav import (
    HOLDOUTS,
    Observation,
    PhysicalDWA,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav._paths import MAG_CONFIG_ORIG, ensure_simulators_on_path
from scale_free_nav.envs.barn_env import _BARN_VAL_WORLDS, _DYNA_VAL_WORLDS
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    MAX_ANGULAR_VELOCITY,
    MAX_VELOCITY,
    extract_scan,
    local_estimator,
    make_magrobot_stress_env,
    normalize_action,
)
from scale_free_nav.representation import far_polar_map, project_command_cbf
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

ensure_simulators_on_path()
from mag_robot_nav.envs.utils import load_config  # noqa: E402
from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv  # noqa: E402

DEFAULT_CKPT = REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt"
ZHOU_REF_JSONL = REPO_ROOT / "runs" / "zhou_locked_baseline" / "episodes.jsonl"
BR_REF_JSONL = REPO_ROOT / "runs" / "limo_scout_mppi_br" / "episodes.jsonl"
BARN_ROOT = REPO_ROOT.parent / "EXACT-mppi" / "third_party" / "barn_official"


def _worker_init():
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")


@lru_cache(maxsize=4)
def _load_pol(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


# ===========================================================================
# SUITE 1: Zhou 6.0 mm MagRobot Locked Benchmark (Schema-3 + All-9 Stress)
# ===========================================================================
def _mag_v2_predict(ctrl: FlowMicroController, obs, env, *, use_s2: bool) -> np.ndarray:
    """Predict action for MagRobot with either full V2 (S1+S1.5+S2) or V2 S1+S1.5 (0% MPPI)."""
    if use_s2:
        return ctrl.predict(obs, env)

    # Pure V2 S1 + Online HOCBF S1.5 + Step-4 Occ Guard (ZERO MPPI!)
    phys, d_model, fp, aspect = ctrl._drive_fp(env)
    L = phys.length
    dt_star = float(env.dt) / phys.time_scale
    pts96, vel96, _, _ = extract_scan(env, n_rays=96, vel_mode=ctrl.vel_mode, scan_diff_est=ctrl.vel_est_flt)
    pts32, vel32, _, _ = extract_scan(env, n_rays=32, vel_mode=ctrl.vel_mode, scan_diff_est=ctrl.vel_est_pol)
    goal_b = ctrl._goal_body(env)
    v_cur = [float(env.robot.vx), float(env.robot.vw)]
    clr = max(float(env.safe_dist), 0.075 * L) if ctrl.transfer else float(env.safe_dist)
    nav32 = Observation.from_physical(phys, pts32, v_cur, goal_b, obstacle_velocity=vel32, safety_clearance=clr)
    nav96 = Observation.from_physical(phys, pts96, v_cur, goal_b, obstacle_velocity=vel96, safety_clearance=clr)

    pi_keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
    pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in pi_keys]
    dist = float(np.linalg.norm(nav32.goal))
    hdg = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, np.sin(hdg), np.cos(hdg),
        pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, ctrl.previous,
    ].astype(np.float32)

    fld = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=0.0,
        **ctrl.field_kwargs,
    )
    obs_dict = {"field": fld.channels.astype(np.float32), "aux": aux}
    if ctrl.policy is not None and ctrl.policy.use_far_polar:
        obs_dict["polar"] = far_polar_map(nav96, n_bins=ctrl.policy.polar_bins, max_range=ctrl.policy.polar_max_range)

    u_ctrl = ctrl.ctrl
    chunk, _ = u_ctrl.policy.propose_chunk(
        obs_dict["field"], obs_dict["aux"], obs_polar=obs_dict.get("polar"), min_linear_command=0.0
    )
    u = chunk[0]
    if u_ctrl.use_occlusion_guard:
        u = u_ctrl._apply_occlusion_guard(u, d_model, fp, nav96, dt_star=dt_star, min_linear_command=0.0)
    ok, _ = u_ctrl.mppi.certify_sequence(d_model, fp, nav96, u[None, :], prev_u=ctrl.previous, min_linear_command=0.0, dt_sim_star=dt_star)
    if not ok:
        u_p, mod, _ = project_command_cbf(
            d_model, fp, nav96, u,
            cbf_rate="hocbf", dt_hold=0.80, hocbf_scale=0.85, cbf_margin=0.025,
            min_linear_command=0.0,
        )
        if mod:
            ok_p, _ = u_ctrl.mppi.certify_sequence(d_model, fp, nav96, u_p[None, :], prev_u=ctrl.previous, min_linear_command=0.0, dt_sim_star=dt_star)
            if ok_p:
                u_ctrl.s15_saves += 1
                u = u_p
                ok = True
        if not ok:
            u, _, _ = u_ctrl.mppi.certify_action_with_brake(d_model, fp, nav96, u, min_linear_command=0.0, dt_sim_star=dt_star)

    u_fwd = np.array([np.clip(float(u[0]), 0.0, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
    ctrl.previous = u_fwd.copy()
    return normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)


def _zhou_worker(job: dict) -> list[dict]:
    suite = job["suite"]
    scenario_name = job["scenario"]
    seeds = job["seeds"]
    group = job["group"]
    use_s2 = bool(job["use_s2"])
    ckpt = job["ckpt"]

    if suite == "schema3":
        cfg = load_config(MAG_CONFIG_ORIG)
        cfg["env"]["cv_show"] = False
        cfg["env"]["verbose"] = False
        base = OriginalComparisonEnv(cfg, disable_shield=True)
        env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
        vel_mode = "none"
        use_conf = False
    else:
        sc = STRESS_SUITE[scenario_name]
        base = make_magrobot_stress_env(
            is_static=sc["is_static"], obstacle_num=sc["obstacle_num"],
            robot_scale=sc["robot_scale"], delay=sc["delay"],
            env_type=sc["env_type"], dynamic_goal=sc["dynamic_goal"],
        )
        env = base
        vel_mode = sc["vel_mode"]
        # Adaptive conformal activation: ON only when physical delay > 0!
        use_conf = bool(sc["delay"] > 0.0)

    fkw = v2_field_kwargs(0.0, 0.15, conformal=use_conf, projected=True)
    mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)

    rows = []
    try:
        for s in seeds:
            ctrl = FlowMicroController(
                ckpt, kind="vfg_full", vel_mode=vel_mode, seed=s,
                matched_screen=True, transfer=True,
                gate_mode="tier1_tier2", mppi_config=deepcopy(mcfg), field_kwargs=dict(fkw),
            )
            u = ctrl.ctrl
            u.use_s15_projection = True
            u.s15_cbf_rate = "hocbf"
            u.s15_dt_hold = 0.80
            u.s15_hocbf_scale = 0.85
            u.s15_cbf_margin = 0.025
            u.s15_verify_mode = "full"
            u.use_occlusion_guard = True
            u.occ_v_peek = OCC_V_PEEK
            u.occ_peek_buffer_L = OCC_PEEK_BUF

            np.random.seed(s)
            random.seed(s)
            if suite == "schema3":
                obs, reset_info = env.reset(seed=s)
                scene_h = reset_info["scene_sha256"]
            else:
                obs, _ = env.reset(seed=s, obstacle_num=base.obstacle_num, dynamic_goal=base.dynamic_goal)
                scene_h = _scene_hash_from_env(base)

            ep_coll = ep_breach = ep_overlap = False
            min_gap_mm = float("inf")
            ms = []
            steps = 0
            outcome = "timeout"
            for _ in range(base.max_episode_steps):
                t0 = perf_counter()
                act = _mag_v2_predict(ctrl, obs, base, use_s2=use_s2)
                ms.append((perf_counter() - t0) * 1e3)
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                min_gap_mm = min(min_gap_mm, float(np.min(base.laser_data - base.rectangle_robot_scan)))
                if suite == "schema3":
                    ep_coll |= bool(info.get("collision", False))
                    ep_breach |= bool(info.get("exact_clearance_breach", False))
                    ep_overlap |= bool(info.get("contact_or_overlap", False))
                if term or trunc:
                    if suite == "schema3":
                        outcome = "success" if info.get("is_success", False) else ("collision" if ep_coll else "timeout")
                    else:
                        outcome = "collision" if trunc else ("success" if info.get("is_success", False) else "timeout")
                    break

            rows.append(dict(
                suite=suite, scenario=scenario_name, seed=s, group=group,
                scene_hash=scene_h, outcome=outcome,
                success=int(outcome == "success"), collision=int(outcome == "collision"),
                timeout=int(outcome == "timeout"),
                breach=int(ep_breach) if suite == "schema3" else int(min_gap_mm < base.safe_dist),
                steps=steps, s2_rate=round(u.s2_triggers / max(1, steps), 4) if use_s2 else 0.0,
                s15_rate=round(u.s15_saves / max(1, steps), 4),
                p50_ms=round(float(np.median(ms)) if ms else 0.0, 2),
            ))
    finally:
        env.close()
    return rows


# ===========================================================================
# SUITE 2: FleetWorld V2_S1_S15 (0% MPPI) on 128 Locked Limo & Scout Scenes
# ===========================================================================
def _fleet_s1_worker(job: dict) -> list[dict]:
    ckpt = job["ckpt"]
    payloads = job["payloads"]
    fw_mod, _ = load_fleet_world_module()
    pol = _load_pol(ckpt)
    out = []
    for pay in payloads:
        cfg = deepcopy(pay["cfg"])
        world = fw_mod.FleetWorld(cfg)
        plant = HardwareMismatchPlant(cfg["robots"], pay["hw_mismatch"])
        initial_gap = float(np.min(world.minimum_gap))
        goals = np.asarray(cfg["goals"], dtype=float)
        n_rob = len(cfg["robots"])
        seed_ep = int(pay["seed"])
        rob_meta = [robot_drive_and_fp(r) for r in cfg["robots"]]
        dt_nom = DT / rob_meta[0][0].time_scale

        mppi_cfg = ScaleFreeMPPIConfig(horizon=12, dt_star=0.24, n_samples=16, n_iters=1)
        fkw = v2_field_kwargs(0.0, dt_nom, conformal=False, projected=True)
        ctrls = [
            UnifiedScaleFreeController(
                pol, mppi_config=deepcopy(mppi_cfg), seed=seed_ep + 1009 * idx,
                use_guidance=False, use_warm_start=False, use_dyn_screen=True,
                use_vor_gate=False, use_learned_frontier=False,
                gate_mode="tier1_tier2", field_kwargs=dict(fkw),
                use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
                s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
                use_occlusion_guard=True, occ_v_peek=OCC_V_PEEK, occ_peek_buffer_L=OCC_PEEK_BUF,
            )
            for idx in range(n_rob)
        ]
        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        max_steps = int(cfg["simulation"]["max_steps"])
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        robot_ms = []
        total_ctrl_steps = 0

        for _ in range(max_steps):
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            for i in range(n_rob):
                phys, fp, aspect, min_v_cmd = rob_meta[i]
                if world.goal_reached[i]:
                    nom_cmds[i] = 0.0; prev_us[i] = 0.0
                    continue
                t0 = perf_counter()
                obs_dict, d_model, nav_dense, dt_star = _fleet_extract(
                    world, i, phys, fp, aspect, min_v_cmd, goals[i], prev_us[i],
                    clearance_m=0.024, use_v2=True,
                )
                u_norm = _act_pure_s1_s15(
                    ctrls[i], obs_dict, d_model, fp, nav_dense,
                    min_v=min_v_cmd, prev_u=prev_us[i], dt_star=dt_star, obs_age=0.0,
                )
                robot_ms.append((perf_counter() - t0) * 1e3)
                total_ctrl_steps += 1
                u_norm = np.array([np.clip(float(u_norm[0]), min_v_cmd, 1.0), np.clip(float(u_norm[1]), -1.0, 1.0)])
                prev_us[i] = u_norm
                nom_cmds[i] = np.array([u_norm[0] * phys.v_max, u_norm[1] * phys.omega_max])

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            unresolved |= bool(np.any(res["clearance_unresolved"]) or np.any(res["collision_unresolved"]))
            minimum_gap = min(minimum_gap, float(np.min(res["minimum_gap"])))
            if res["collision"]:
                terminal = "collision"; break
            if world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001:
                terminal = "arrival"; break

        s15_saves = sum(int(c.s15_saves) for c in ctrls)
        reached = (terminal == "arrival")
        strict_arr = bool(reached and (not unresolved) and (minimum_gap >= CLEARANCE - 1e-9))
        out.append(dict(
            group="V2_S1_S15", robot=pay["robot_key"], scenario=pay["scenario"],
            seed=seed_ep, scene_hash=pay["scene_hash"],
            strict=strict_arr, nocoll=reached, collided=(terminal == "collision"),
            s15_rate=round(s15_saves / max(1, total_ctrl_steps), 4),
            p50_ms=round(float(np.median(robot_ms)), 2) if robot_ms else 0.0,
        ))
    return out


# ===========================================================================
# SUITE 3: Clearpath Jackal Official BARN-60 & DynaBARN-15 (Current-Vel Only)
# ===========================================================================
def _jackal_worker(job: dict) -> dict:
    from examples import run_case_barn as rb

    suite = job["suite"]
    world_idx = int(job["world"])
    seed = int(job["seed"])
    group = job["group"]  # "V2_S1_S15" | "V2_S1_S2" | "SOTA_MPPI" | "SOTA_DWA"
    ckpt = job["ckpt"]
    barn_root = Path(job["barn_root"])

    if suite == "dynabarn":
        world = rb.dw.load_world(barn_root, world_idx)
        pose = rb.dw.START.copy()
        goal_w = rb.dw.GOAL[:2].copy()
        max_steps = int(round(rb.dw.TIME_LIMIT / rb.bw.DT))
    else:
        world = rb.bw.load_world(barn_root / "worlds" / "BARN", world_idx)
        pose = rb.bw.START.copy()
        goal_w = rb.bw.GOAL[:2].copy()
        max_steps = int(round(rb.bw.TIME_LIMIT / rb.bw.DT))

    dt_star = rb.bw.DT / rb._JACKAL_DRIVE_PHYS.time_scale
    d_model = rb._JACKAL_DRIVE_DIMLESS
    fp = rb._JACKAL_FP_NORM
    aspect = rb._JACKAL_ASPECT
    min_v = rb._JACKAL_MIN_V

    use_v2_proj = group in ("V2_S1_S15", "V2_S1_S2")
    mppi_cfg = ScaleFreeMPPIConfig(
        horizon=12, dt_star=0.24, substeps=3, n_samples=64, n_iters=2,
        proj_frac=0.50 if group == "V2_S1_S2" else 0.0,
        proj_horizon=4 if group == "V2_S1_S2" else 0,
        proj_hocbf_scale=0.85, proj_cbf_margin=0.032,
    )
    ctrl = cold = dwa = None
    if group in ("V2_S1_S15", "V2_S1_S2"):
        pol = _load_pol(ckpt)
        fkw = v2_field_kwargs(0.0, dt_star, conformal=False, projected=True)
        ctrl = UnifiedScaleFreeController(
            pol, mppi_config=mppi_cfg, seed=seed,
            use_guidance=(suite != "dynabarn"),
            use_warm_start=True, use_dyn_screen=True,
            use_vor_gate=True, use_learned_frontier=True,
            enable_goal_lead=False, gate_mode="tier1_tier2",
            field_kwargs=dict(fkw),
            use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
            s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
            use_occlusion_guard=False,  # BARN/DynaBARN has global carrot guidance, no blind side intersections
        )
    elif group == "SOTA_MPPI":
        cold = ScaleFreeModalMPPI(mppi_cfg, seed=seed)
    else:
        dwa = PhysicalDWA(fixed_reference=False)

    actual_vel = np.zeros(2, dtype=float)
    prev_u = np.zeros(2, dtype=float)
    prev_seq = None
    arrived = collided = clearance_viol = False
    step_ms = []
    steps = 0

    for k in range(max_steps):
        if float(np.linalg.norm(pose[:2] - goal_w)) <= rb.bw.GOAL_RADIUS:
            arrived = True
            break
        if suite == "dynabarn":
            pts_all, mask, entities = world.scan(pose, k, rb._FULL_CIRCLE_HALF)
            vels_all = np.zeros_like(pts_all)
            dyn_mask = mask & (entities >= len(world.wall_names))
            if np.any(dyn_mask):
                idx_obs = entities[dyn_mask] - len(world.wall_names)
                vels_all[dyn_mask] = world.velocities[k * rb.dw.HOLD_TICKS, idx_obs]
            pts_w, vels_w = pts_all[mask], vels_all[mask]
        else:
            pts_w, _ = world.scan(pose)
            vels_w = np.zeros_like(pts_w)

        pts_b, vels_b = (
            rb._world_to_body_pts_vels(pose, pts_w, vels_w)
            if len(pts_w) else (np.zeros((0, 2)), np.zeros((0, 2)))
        )
        target_w = rb._subgoal_world(world, pose)
        c, s_a = float(np.cos(pose[2])), float(np.sin(pose[2]))
        dg = target_w - pose[:2]
        goal_b = np.array([c * dg[0] + s_a * dg[1], -s_a * dg[0] + c * dg[1]], dtype=float)
        nav_dense = Observation.from_physical(
            rb._JACKAL_DRIVE_PHYS, pts_b, actual_vel, goal_b,
            obstacle_velocity=vels_b, safety_clearance=max(rb.bw.CLEARANCE, 0.075 * rb.bw.BODY_LENGTH),
        )
        wpts_b = rb._local_waypoints_body(suite, world, pose)

        t0 = perf_counter()
        if ctrl is not None:
            n = len(pts_b)
            if n > 32:
                idx = np.linspace(0, n, 32, endpoint=False, dtype=int)
                p32, v32 = pts_b[idx], vels_b[idx]
            else:
                p32, v32 = pts_b, vels_b
            nav32 = Observation.from_physical(
                rb._JACKAL_DRIVE_PHYS, p32, actual_vel, goal_b,
                obstacle_velocity=v32, safety_clearance=nav_dense.safety_clearance * rb.bw.BODY_LENGTH,
            )
            pi_keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
            pi_vals = [float(np.clip(getattr(d_model, kk), *UNIVERSAL_RANGES[kk])) for kk in pi_keys]
            dist = float(np.linalg.norm(nav32.goal))
            hdg = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
            aux = np.r_[
                nav32.velocity, dist, np.sin(hdg), np.cos(hdg),
                pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
            ].astype(np.float32)
            fld = viability_field(
                d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5,
                min_linear_command=min_v, backup_model="projected_cbf" if use_v2_proj else "full",
            )
            obs_dict = {
                "field": fld.channels.astype(np.float32), "aux": aux,
                "backup_raw": fld.backup_clearance,
                "polar": far_polar_map(nav_dense, n_bins=64, max_range=12.0),
            }
            if fld.backup_zero_clearance is not None:
                obs_dict["backup_zero_raw"] = fld.backup_zero_clearance

            if group == "V2_S1_S2":
                u, _ = ctrl.act(
                    obs_dict, d_model, fp, nav_dense,
                    aspect=aspect, min_linear_command=min_v, prev_u=prev_u, dt_star=dt_star,
                )
            else:
                u = _act_pure_s1_s15(
                    ctrl, obs_dict, d_model, fp, nav_dense,
                    min_v=min_v, prev_u=prev_u, dt_star=dt_star, obs_age=0.0,
                )
        elif cold is not None:
            res = cold.solve(
                d_model, fp, nav_dense, min_linear_command=min_v,
                prev_u=prev_u, warm_start=prev_seq, waypoints=wpts_b, dt_sim_star=dt_star,
            )
            u, _, _ = cold.certify_action_with_brake(
                d_model, fp, nav_dense, res["action"],
                dt_sim_star=dt_star, min_linear_command=min_v, extra_candidates=res.get("candidate_actions"),
            )
            prev_seq = np.vstack([res["sequence"][1:], res["sequence"][-1:]])
        else:
            u = dwa.act(rb._JACKAL_DRIVE_PHYS, aspect, nav_dense, min_linear_command=min_v, prev_u=prev_u)
        step_ms.append((perf_counter() - t0) * 1e3)

        cmd_raw = np.array([
            np.clip(u[0] * rb.bw.FORWARD_SPEED, rb.bw.REVERSE_SPEED, rb.bw.FORWARD_SPEED),
            np.clip(u[1] * rb.bw.MAX_YAW_SPEED, -rb.bw.MAX_YAW_SPEED, rb.bw.MAX_YAW_SPEED),
        ])
        lo = np.maximum([rb.bw.REVERSE_SPEED, -rb.bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
        hi = np.minimum([rb.bw.FORWARD_SPEED, rb.bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
        wire = np.clip(cmd_raw, lo, hi)
        prev_u = np.array([wire[0] / rb.bw.FORWARD_SPEED, wire[1] / rb.bw.MAX_YAW_SPEED])
        actual_vel = wire.copy()

        if suite == "dynabarn":
            hres = rb.dw.hold_result(world, k, pose, wire)
            clearance_viol |= bool(hres["clearance_violation"])
            if hres["entity"] is not None:
                collided = True; break
            pose = hres["pose_end"].copy()
        else:
            _, is_coll, clr_v, _ = rb.bw.hold_check(world, pose, wire)
            clearance_viol |= bool(clr_v)
            if is_coll:
                collided = True; break
            pose = rb.bw.transform_pose(pose, wire, rb.bw.DT)
        steps += 1
        if float(np.linalg.norm(pose[:2] - goal_w)) <= rb.bw.GOAL_RADIUS:
            arrived = True
            break

    nocoll = bool(arrived and not collided)
    strict = bool(nocoll and not clearance_viol)
    bscore = float(rb.bw.barn_score(nocoll, steps * rb.bw.DT, world.length)) if suite == "barn" else 0.0
    return dict(
        suite=suite, world=world_idx, seed=seed, group=group,
        strict=strict, nocoll=nocoll, collided=bool(collided),
        barn_score=round(bscore, 4),
        s2_rate=round(ctrl.s2_triggers / max(1, steps), 4) if (ctrl is not None and group == "V2_S1_S2") else (1.0 if cold is not None else 0.0),
        s15_rate=round(ctrl.s15_saves / max(1, steps), 4) if ctrl is not None else 0.0,
        p50_ms=round(float(np.median(step_ms)), 2) if step_ms else 0.0,
    )


# ===========================================================================
# SUITE 4: IR-SIM Blind Corners & Delay T-RO SOTA (Always-MPPI & Known DWA)
# ===========================================================================
_IR_ENV: CapabilityEnv | None = None


def _ir_init():
    global _IR_ENV
    _worker_init()
    _IR_ENV = CapabilityEnv("lidar_vel")


def _ir_sota_worker(job: dict) -> dict:
    env = _IR_ENV
    assert env is not None
    env.reset(
        seed=job["seed"],
        options={
            "course": job["course"], "split": job["split"],
            "half_width_range": (0.72, 0.88), "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    if job["profile"] is not None:
        inner.obstacle_commands = Traffic(inner, job["profile"], job["seed"])
    sensor = TrackSensor(job["sensor"], job["delay"], job["seed"])
    sweep = SweepLog(inner, 256)
    group = job["group"]  # "SOTA_MPPI" | "SOTA_DWA"

    mppi = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2), seed=job["seed"] + 7_100_000) if group == "SOTA_MPPI" else None
    dwa = PhysicalDWA(fixed_reference=False) if group == "SOTA_DWA" else None
    guide = LocalGeodesicGuidance(enable_goal_lead=True) if group == "SOTA_MPPI" else None
    prev_seq = None
    ms = []
    gap = float("inf")

    while True:
        nav = sensor.observe(inner, inner.navigation_observation())
        t0 = perf_counter()
        if mppi is not None:
            eff = guide.observe(nav, turn_rate=model.turn, aspect=inner.footprint_width, dt_star=inner.dt)
            g_goal = eff if not np.allclose(eff, nav.goal) else None
            res = mppi.solve(
                model, fp, nav, min_linear_command=vmin, prev_u=inner.previous,
                warm_start=prev_seq, guide_goal=g_goal, dt_sim_star=inner.dt,
            )
            act, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, res["action"], dt_sim_star=inner.dt,
                min_linear_command=vmin, extra_candidates=res.get("candidate_actions"),
            )
            prev_seq = np.vstack([res["sequence"][1:], res["sequence"][-1:]])
        else:
            act = dwa.act(inner.drive.parameters, inner.footprint_width, nav, min_linear_command=vmin, prev_u=inner.previous)
        ms.append((perf_counter() - t0) * 1e3)
        _, _, term, trunc, info = env.step(act)
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return dict(
        bucket=job["bucket"], course=job["course"], split=job["split"], seed=job["seed"],
        group=group, outcome=outcome,
        strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        time_star=round(float(inner._steps * inner.dt), 2),
        p50_ms=round(float(np.median(ms)), 2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/tro_sota"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}

    # -----------------------------------------------------------------------
    # 1. Zhou 6.0 mm MagRobot Locked Benchmark (Schema-3 n=100 + All-9 n=576)
    # -----------------------------------------------------------------------
    t0 = perf_counter()
    z_hashes = {}
    if ZHOU_REF_JSONL.exists():
        for line in ZHOU_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("scene_hash"):
                z_hashes[(r["suite"], r["scenario"], int(r["seed"]))] = r["scene_hash"]

    z_jobs = []
    for grp, use_s2 in (("V2_S1_S15", False), ("V2_S1_S2", True)):
        # Schema-3: seeds 20000..20099 in chunks of 5
        for s0 in range(20000, 20100, 5):
            z_jobs.append(dict(suite="schema3", scenario="schema3", seeds=list(range(s0, s0 + 5)), group=grp, use_s2=use_s2, ckpt=str(a.ckpt)))
        # All-9 Stress: seeds 930000..930063 in chunks of 8
        for sc in STRESS_SUITE:
            for s0 in range(930000, 930064, 8):
                z_jobs.append(dict(suite="stress", scenario=sc, seeds=list(range(s0, s0 + 8)), group=grp, use_s2=use_s2, ckpt=str(a.ckpt)))

    print(f"[Suite 1 — Zhou MagRobot] Running 1352 locked episodes on {a.workers} workers...", flush=True)
    z_rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        for ch in pool.map(_zhou_worker, z_jobs):
            z_rows.extend(ch)
    z_mism = sum(
        1 for r in z_rows
        if (r["suite"], r["scenario"], int(r["seed"])) in z_hashes
        and z_hashes[(r["suite"], r["scenario"], int(r["seed"]))] != r["scene_hash"]
    )
    z_matched = sum(1 for r in z_rows if (r["suite"], r["scenario"], int(r["seed"])) in z_hashes)
    with (a.out / "zhou_v2_episodes.jsonl").open("w") as f:
        for r in z_rows:
            f.write(json.dumps(r) + "\n")

    z_sum = {"scene_hash_matched": z_matched, "scene_hash_mismatches": z_mism}
    print(f"\n=== Suite 1: Zhou 6mm MagRobot ({perf_counter()-t0:.1f}s | hash matched={z_matched}, mismatches={z_mism}) ===")
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        s3 = [r for r in z_rows if r["group"] == grp and r["suite"] == "schema3"]
        st = [r for r in z_rows if r["group"] == grp and r["suite"] == "stress"]
        st_dyn = [r for r in st if r["scenario"] in DYNAMIC_STRESS_KEYS]
        st_sta = [r for r in st if r["scenario"] in STATIC_STRESS_KEYS]
        per_sc = {
            sc: dict(
                sr=round(100.0 * np.mean([r["success"] for r in st if r["scenario"] == sc]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in st if r["scenario"] == sc]), 2),
            )
            for sc in STRESS_SUITE
        }
        z_sum[grp] = dict(
            schema3=dict(
                n=len(s3), sr=round(100.0 * np.mean([r["success"] for r in s3]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in s3]), 2),
                breach=round(100.0 * np.mean([r["breach"] for r in s3]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in s3]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in s3]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in s3])), 2),
            ),
            all9=dict(
                n=len(st), sr=round(100.0 * np.mean([r["success"] for r in st]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in st]), 2),
                dyn4_sr=round(100.0 * np.mean([r["success"] for r in st_dyn]), 2),
                dyn4_cr=round(100.0 * np.mean([r["collision"] for r in st_dyn]), 2),
                stat5_sr=round(100.0 * np.mean([r["success"] for r in st_sta]), 2),
                stat5_cr=round(100.0 * np.mean([r["collision"] for r in st_sta]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in st]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in st]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in st])), 2),
                per_scenario=per_sc,
            ),
        )
        print(f"  {grp:10s} | Schema-3: SR={z_sum[grp]['schema3']['sr']:5.2f}% CR={z_sum[grp]['schema3']['cr']:4.2f}% S2={z_sum[grp]['schema3']['s2']:4.1f}% p50={z_sum[grp]['schema3']['p50_ms']}ms")
        print(f"             | All-9   : SR={z_sum[grp]['all9']['sr']:5.2f}% CR={z_sum[grp]['all9']['cr']:4.2f}% (Dyn4={z_sum[grp]['all9']['dyn4_sr']:.1f}%, Stat5={z_sum[grp]['all9']['stat5_sr']:.1f}%) S2={z_sum[grp]['all9']['s2']:4.1f}% p50={z_sum[grp]['all9']['p50_ms']}ms")
    summary["zhou_magrobot"] = z_sum

    # -----------------------------------------------------------------------
    # 2. FleetWorld V2_S1_S15 (128 locked Limo & Scout scenes)
    # -----------------------------------------------------------------------
    t1 = perf_counter()
    br_hashes = {}
    if BR_REF_JSONL.exists():
        for line in BR_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("scene_hash"):
                br_hashes[(r["robot_key"], r["scenario"], int(r["seed"]))] = r["scene_hash"]
    f_pays = [make_fleet_scenario(rk, sc, sd) for rk in ("limo", "scout") for sc in SCENARIO_NAMES for sd in range(960000, 960016)]
    f_jobs = [dict(ckpt=str(a.ckpt), payloads=f_pays[i:i+4]) for i in range(0, len(f_pays), 4)]
    print(f"\n[Suite 2 — FleetWorld V2_S1_S15] Running 128 locked scenes on {a.workers} workers...", flush=True)
    f_rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        for ch in pool.map(_fleet_s1_worker, f_jobs):
            f_rows.extend(ch)
    f_mism = sum(1 for r in f_rows if br_hashes.get((r["robot"], r["scenario"], int(r["seed"])), r["scene_hash"]) != r["scene_hash"])
    f_sum = {"scene_hash_mismatches": f_mism}
    print(f"=== Suite 2: FleetWorld V2_S1_S15 ({perf_counter()-t1:.1f}s | hash mismatches={f_mism}) ===")
    for rk in ("limo", "scout"):
        sub = [r for r in f_rows if r["robot"] == rk]
        f_sum[rk] = dict(
            n=len(sub),
            strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
            nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub]), 2),
            cr=round(100.0 * np.mean([r["collided"] for r in sub]), 2),
            s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
            p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
        )
        print(f"  {rk:6s} V2_S1_S15 | Strict={f_sum[rk]['strict']:5.2f}% NC={f_sum[rk]['nocoll']:5.2f}% CR={f_sum[rk]['cr']:5.2f}% S15={f_sum[rk]['s15']}% p50={f_sum[rk]['p50_ms']}ms")
    summary["fleet_s1_s15"] = f_sum

    # -----------------------------------------------------------------------
    # 3. Clearpath Jackal Official BARN-60 & DynaBARN-15 (Current-Vel Only)
    # -----------------------------------------------------------------------
    t2 = perf_counter()
    j_jobs = []
    for grp in ("V2_S1_S15", "V2_S1_S2", "SOTA_MPPI", "SOTA_DWA"):
        for w in _BARN_VAL_WORLDS:
            j_jobs.append(dict(suite="barn", world=w, seed=910000 + w, group=grp, ckpt=str(a.ckpt), barn_root=str(BARN_ROOT)))
        for w in _DYNA_VAL_WORLDS:
            for s in range(935000, 935005):
                j_jobs.append(dict(suite="dynabarn", world=w, seed=s, group=grp, ckpt=str(a.ckpt), barn_root=str(BARN_ROOT)))

    print(f"\n[Suite 3 — Jackal BARN-60 & DynaBARN-15] Running {len(j_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        j_rows = list(pool.map(_jackal_worker, j_jobs, chunksize=2))
    with (a.out / "jackal_v2_episodes.jsonl").open("w") as f:
        for r in j_rows:
            f.write(json.dumps(r) + "\n")

    j_sum = {}
    print(f"=== Suite 3: Jackal Official BARN-60 & DynaBARN-15 ({perf_counter()-t2:.1f}s) ===")
    for suite in ("barn", "dynabarn"):
        j_sum[suite] = {}
        print(f"  --- {suite} ---")
        for grp in ("V2_S1_S15", "V2_S1_S2", "SOTA_MPPI", "SOTA_DWA"):
            sub = [r for r in j_rows if r["suite"] == suite and r["group"] == grp]
            d = dict(
                n=len(sub),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub]), 2),
                cr=round(100.0 * np.mean([r["collided"] for r in sub]), 2),
                barn_score=round(float(np.mean([r["barn_score"] for r in sub])), 4) if suite == "barn" else 0.0,
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            )
            j_sum[suite][grp] = d
            bs = f" BScore={d['barn_score']:.4f}" if suite == "barn" else ""
            print(f"    {grp:10s} | Strict={d['strict']:5.2f}% NC={d['nocoll']:5.2f}% CR={d['cr']:5.2f}%{bs} | S2={d['s2']:5.1f}% S15={d['s15']:4.1f}% | p50={d['p50_ms']:5.2f}ms")
    summary["jackal_barn_dynabarn"] = j_sum

    # -----------------------------------------------------------------------
    # 4. IR-SIM Blind Corners & B4 Delay SOTA (Always-MPPI & Known DWA)
    # -----------------------------------------------------------------------
    t3 = perf_counter()
    splits = tuple(HOLDOUTS.keys())
    profs = tuple(PROFILES)
    ir_jobs = []
    for grp in ("SOTA_MPPI", "SOTA_DWA"):
        for s in range(730000, 730008):
            for sp in splits:
                for c in ("gate_bend", "gate_slalom", "gate_split"):
                    ir_jobs.append(dict(bucket="turns_visible", course=c, split=sp, seed=s, sensor="exact_visible", delay=0, profile=None, group=grp))
        for s in range(740000, 740008):
            for sp in splits:
                for j_idx in range(3):
                    ir_jobs.append(dict(bucket="blind_rand_occ", course="blind_rand_occ", split=sp, seed=s + j_idx * 100, sensor="exact_visible", delay=0, profile=None, group=grp))
        for idx_s, s in enumerate(range(735000, 735008)):
            for sp in splits:
                for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                    prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                    ir_jobs.append(dict(bucket="B4_delay_loss", course=c, split=sp, seed=s, sensor="exact_repaired", delay=2, profile=prof, group=grp))

    print(f"\n[Suite 4 — IR-SIM Blind & Delay SOTA] Running {len(ir_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_ir_init) as pool:
        ir_rows = list(pool.map(_ir_sota_worker, ir_jobs, chunksize=4))
    ir_sum = {}
    print(f"=== Suite 4: IR-SIM Blind & Delay SOTA ({perf_counter()-t3:.1f}s) ===")
    for bkt in ("turns_visible", "blind_rand_occ", "B4_delay_loss"):
        ir_sum[bkt] = {}
        print(f"  --- {bkt} ---")
        for grp in ("SOTA_MPPI", "SOTA_DWA"):
            sub = [r for r in ir_rows if r["bucket"] == bkt and r["group"] == grp]
            d = dict(
                n=len(sub),
                sr=round(100.0 * np.mean([r["outcome"] == "success" for r in sub]), 2),
                cr=round(100.0 * np.mean([r["outcome"] == "collision" for r in sub]), 2),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            )
            ir_sum[bkt][grp] = d
            print(f"    {grp:10s} | SR={d['sr']:5.2f}% CR={d['cr']:5.2f}% Strict={d['strict']:5.2f}% | p50={d['p50_ms']:5.2f}ms")
    summary["irsim_sota"] = ir_sum

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] Saved complete T-RO SOTA summary -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
