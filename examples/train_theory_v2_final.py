"""Full Native Theory v2 Unified Training Pipeline (4 Balanced Domains + Residual DR + Stage-2 GRU VoR).

Trains a 100% native Theory v2 checkpoint (`v2_final_gru_s{31,47,83}.pt`) where EVERY
training frame is rendered with C++17 `backup_model="projected_cbf"` (F2^proj), supervised
by dimensionless BR-Projected System-2 (P4) + Step-4 occlusion peeking guard, and fortified
with Residual Domain Randomization (actuator slip, steering bias, traction drop, 1-step delay,
and residual Pi-mismatch) so System-1 naturally maintains safe margins off the F2=0 boundary.

Strict Zero-Leakage Guarantee:
  - 0% MagRobotNavGym code or environments
  - 0% FleetWorld / Limo / Scout code or environments
  - 0% BARN-60 or DynaBARN-15 validation worlds (`split="train"` only)
  - 0% IR-SIM test seeds (disjoint training seeds 636000-639999 + disjoint P3 pool)

Stages:
  1. --stage collect  : Collect 4 balanced native v2 domains (~200k frames)
  2. --stage backbone : Train 3-seed Stage-1 backbone (`backbone_v2_s{31,47,83}.pt`) on GPU
  3. --stage vor      : Collect native F2^proj counterfactual sequences & train 3-seed
                        64-unit GRU Frontier+VoR head (`v2_final_gru_s{31,47,83}.pt`)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.collect_sr_data import _SyntheticMovingWorld
from examples.study_representation import build as build_backbone
from examples.study_theory_v2_p3_unified import (
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from scale_free_nav import (
    DCSVFFlowPolicy,
    DimensionlessDrive,
    Observation,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    apply_occlusion_peeking_guard,
    detect_occlusion_frontiers,
    native,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.representation import far_polar_map
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.field_policy import accepts
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.vor_network import (
    TemporalTracker,
    TemporalVoRHead,
    UnifiedDCSVFPolicy,
    _bilinear_backup,
)

BARN_ROOT = REPO_ROOT.parent / "EXACT-mppi" / "third_party" / "barn_official"
OUT_ROOT = REPO_ROOT / "runs" / "theory_v2" / "final_v2"
P3_POOL = REPO_ROOT / "runs" / "theory_v2" / "p3_unified" / "dataset_v2.npz"
SEEDS = (31, 47, 83)
PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")


def _worker_init() -> None:
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")


def _sample_residual_dr(rng: np.random.Generator, prob: float = 0.40) -> dict:
    """Sample hidden plant perturbations (slip, steering bias, traction drop, 1-step delay)."""
    if rng.random() >= prob:
        return dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0, pi_jit=1.0)
    return dict(
        active=True,
        yaw_slip=float(rng.uniform(0.05, 0.25)),
        yaw_bias=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.045)),
        accel_scale=float(rng.uniform(0.70, 0.95)),
        delay=int(1 if rng.random() < 0.50 else 0),
        pi_jit=float(rng.uniform(0.90, 1.10)),
    )


def _apply_residual_dr_cmd(u: np.ndarray, dr: dict, queue: deque, min_v: float) -> np.ndarray:
    """Apply hidden residual plant mismatch (delay + slip + yaw bias) to normalized command."""
    u_c = np.array([np.clip(float(u[0]), min_v, 1.0), np.clip(float(u[1]), -1.0, 1.0)], dtype=float)
    if not dr["active"]:
        return u_c
    if dr["delay"] > 0:
        queue.append(u_c.copy())
        u_eff = queue.popleft()
    else:
        u_eff = u_c
    vfrac = abs(float(u_eff[0]))
    w_eff = float(u_eff[1]) * (1.0 - dr["yaw_slip"] * vfrac) + dr["yaw_bias"] * vfrac
    return np.array([float(u_eff[0]), float(np.clip(w_eff, -1.0, 1.0))], dtype=float)


def _perturb_drive(drive: DimensionlessDrive, scale: float) -> DimensionlessDrive:
    if abs(scale - 1.0) < 1e-9:
        return drive
    return DimensionlessDrive(
        turn=drive.turn,
        acceleration=float(np.clip(drive.acceleration * scale, 0.25, 3.0)),
        braking=float(np.clip(drive.braking * scale, 0.25, 3.0)),
        angular_acceleration=float(np.clip(drive.angular_acceleration * scale, 0.25, 4.0)),
        linear_lag=drive.linear_lag,
        angular_lag=drive.angular_lag,
    )


def _pack_episode(obs_list: list[dict], act_list: list[np.ndarray], seed: int):
    if len(obs_list) < 8:
        return None
    n = len(obs_list) - 7
    acts = np.asarray(act_list, dtype=np.float32)
    return (
        np.asarray([o["field"] for o in obs_list[:n]], dtype=np.float32),
        np.asarray([o["aux"] for o in obs_list[:n]], dtype=np.float32),
        np.asarray([o["polar"] for o in obs_list[:n]], dtype=np.float32),
        np.asarray([acts[i : i + 8] for i in range(n)], dtype=np.float32),
        np.full(n, int(seed), dtype=np.int64),
        1,
    )


# ---------------------------------------------------------------------------
# DOMAIN 1: Official BARN-240 + DynaBARN-45 + Hard-DR (Native F2^proj + Residual DR)
# ---------------------------------------------------------------------------
def _d1_barn_worker(args):
    worker_id, n_episodes, seed_base = args
    rng = np.random.default_rng(seed_base + worker_id * 97)
    env = OfficialBarnDynaEnv(
        BARN_ROOT,
        encoding="v2",
        split="train",
        barn_prob=0.45,
        crossing_prob=0.15,
        shape_dr=True,
        forward_only_prob=0.50,
        delay_prob=0.25,
        obs_vel_noise_std=0.06,
        obs_vel_dropout=0.15,
        backup_model="projected_cbf",
        dt_star_range=(0.10, 0.24),
        hard_dr=True,
        include_polar=True,
        polar_bins=64,
        polar_max_range=12.0,
        terminal_hold=0.5,
        seed=seed_base + worker_id * 1000,
    )
    mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed_base + worker_id * 37)

    sps, auxs, pols, acts, sds = [], [], [], [], []
    kept = 0
    for ep in range(n_episodes):
        ep_seed = seed_base + worker_id * 10000 + ep
        obs, _ = env.reset(seed=ep_seed)
        dr = _sample_residual_dr(rng, prob=0.40)
        q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
        # Inject true traction drop on the simulator drive while keeping reported obs nominal!
        true_drive = _perturb_drive(env._drive, dr["accel_scale"]) if dr["active"] else env._drive
        nom_drive = env._drive
        guide = LocalGeodesicGuidance(enable_goal_lead=True)
        prev_seq = None
        ep_obs, ep_acts = [], []

        for _ in range(int(env._max_steps)):
            nav_d = env._last_nav_dense
            if nav_d is None:
                break
            eff_goal = guide.observe(nav_d, turn_rate=nom_drive.turn, aspect=env._aspect, dt_star=env._dt_star)
            g_goal = eff_goal if not np.allclose(eff_goal, nav_d.goal) else None
            # Teacher plans with mild robustness margin when DR active
            nav_plan = replace(nav_d, safety_clearance=nav_d.safety_clearance + (0.015 if dr["active"] else 0.0))
            plan = mppi.solve(
                nom_drive, env._fp, nav_plan,
                min_linear_command=env._min_v, prev_u=env._previous,
                warm_start=prev_seq, dt_sim_star=env._dt_star, guide_goal=g_goal,
            )
            u, _, _ = mppi.certify_action_with_brake(
                nom_drive, env._fp, nav_plan, plan["action"],
                dt_sim_star=env._dt_star, min_linear_command=env._min_v,
                extra_candidates=plan["candidate_actions"],
            )
            prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
            ep_obs.append({
                "field": obs["field"].astype(np.float32),
                "aux": obs["aux"].astype(np.float32),
                "polar": obs["polar"].astype(np.float32),
            })
            ep_acts.append(np.asarray(u, dtype=np.float32))

            # Step simulator under hidden residual DR plant
            u_phys = _apply_residual_dr_cmd(u, dr, q, env._min_v)
            env._drive = true_drive
            obs, _, term, trunc, info = env.step(u_phys)
            env._drive = nom_drive
            if term or trunc:
                if info.get("is_success") and not info.get("collision"):
                    pk = _pack_episode(ep_obs, ep_acts, ep_seed)
                    if pk is not None:
                        sps.append(pk[0]); auxs.append(pk[1]); pols.append(pk[2])
                        acts.append(pk[3]); sds.append(pk[4]); kept += pk[5]
                break

    if not sps:
        return None
    return (
        np.concatenate(sps), np.concatenate(auxs), np.concatenate(pols),
        np.concatenate(acts), np.concatenate(sds), kept,
    )


# ---------------------------------------------------------------------------
# DOMAIN 2: Strict Coupled IR-SIM Turns (Native F2^proj + Step4 + Residual DR)
# ---------------------------------------------------------------------------
def _d2_turns_worker(job):
    course, split, seed = job
    rng = np.random.default_rng(seed + 511)
    env = CapabilityEnv()
    env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    nom_drive = inner.drive.model
    fp = inner.footprint
    dr = _sample_residual_dr(rng, prob=0.35)
    q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
    sensor = TrackSensor("exact_tracked", 0, seed)
    guide = LocalGeodesicGuidance(enable_goal_lead=False)
    min_clr = float("inf")
    fkw = v2_field_kwargs(0.0, inner.dt, conformal=False, projected=True)
    mcfg = v2_mppi_cfg(0.0, inner.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 41291)
    prev_seq = None
    ep_obs, ep_acts = [], []

    for _ in range(int(inner.max_steps)):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav_pad = replace(nav, safety_clearance=nav.safety_clearance + (0.060 if dr["active"] else 0.050))
        eff_goal = guide.observe(nav_pad, turn_rate=nom_drive.turn, aspect=inner.footprint_width, dt_star=inner.dt)
        obs = network_input(nav_pad, nom_drive, fp, inner.footprint_width, inner.dt, inner.previous, 0.0, include_backup_raw=True, **fkw)
        obs["polar"] = far_polar_map(nav_pad, n_bins=64, max_range=12.0).astype(np.float32)

        g_goal = eff_goal if not np.allclose(eff_goal, nav_pad.goal) else None
        plan = mppi.solve(
            nom_drive, fp, nav_pad, min_linear_command=0.0, prev_u=inner.previous,
            warm_start=prev_seq, dt_sim_star=inner.dt, guide_goal=g_goal,
        )
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, plan["action"],
            dt_sim_star=inner.dt, min_linear_command=0.0, extra_candidates=plan["candidate_actions"],
        )
        # Apply Step-4 blind-corner guard supervision on turns so Student learns natural peeking!
        occ = detect_occlusion_frontiers(
            nom_drive, fp, nav_pad, dt_hold=inner.dt,
            v_peek=OCC_V_PEEK, peek_buffer_L=OCC_PEEK_BUF, hocbf_scale=0.85,
        )
        u_occ, _ = apply_occlusion_peeking_guard(u, occ, v_cur=float(nav_pad.velocity[0]), min_linear_command=0.0)
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, u_occ,
            dt_sim_star=inner.dt, min_linear_command=0.0, extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        ep_obs.append({
            "field": obs["field"].astype(np.float32),
            "aux": obs["aux"].astype(np.float32),
            "polar": obs["polar"].astype(np.float32),
        })
        ep_acts.append(np.asarray(u, dtype=np.float32))

        u_phys = _apply_residual_dr_cmd(u, dr, q, 0.0)
        if dr["active"] and dr["accel_scale"] < 0.99:
            # Blend command toward previous velocity to emulate reduced traction
            u_phys = dr["accel_scale"] * u_phys + (1.0 - dr["accel_scale"]) * np.clip(nav.velocity, [0.0, -1.0], [1.0, 1.0])
        _, _, term, trunc, info = env.step(u_phys)
        min_clr = min(min_clr, float(info.get("clearance", 1.0)))
        if term or trunc:
            thresh = 0.015 if dr["active"] else 0.020
            if info.get("is_success") and not info.get("collision") and min_clr >= thresh:
                return _pack_episode(ep_obs, ep_acts, seed)
            return None
    return None


# ---------------------------------------------------------------------------
# DOMAIN 3 SUPPLEMENT: Residual DR + Delay IR-SIM Crossings & Blind Corners
# ---------------------------------------------------------------------------
def _d3_cross_dr_worker(job):
    course, split, seed, delay_obs = job
    rng = np.random.default_rng(seed + 733)
    env = CapabilityEnv()
    env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    nom_drive = inner.drive.model
    fp = inner.footprint
    dr = _sample_residual_dr(rng, prob=0.45)
    q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
    sensor = TrackSensor("exact_tracked", delay_obs, seed)
    guide = LocalGeodesicGuidance(enable_goal_lead=False)
    min_clr = float("inf")
    use_conf = bool(delay_obs > 0)
    fkw = v2_field_kwargs(float(delay_obs) * inner.dt, inner.dt, conformal=use_conf, projected=True)
    mcfg = v2_mppi_cfg(float(delay_obs) * inner.dt, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 5119)
    prev_seq = None
    ep_obs, ep_acts = [], []

    for _ in range(int(inner.max_steps)):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav_pad = replace(nav, safety_clearance=nav.safety_clearance + (0.055 if dr["active"] else 0.045))
        eff_goal = guide.observe(nav_pad, turn_rate=nom_drive.turn, aspect=inner.footprint_width, dt_star=inner.dt)
        obs = network_input(nav_pad, nom_drive, fp, inner.footprint_width, inner.dt, inner.previous, 0.0, include_backup_raw=True, **fkw)
        obs["polar"] = far_polar_map(nav_pad, n_bins=64, max_range=12.0).astype(np.float32)

        g_goal = eff_goal if not np.allclose(eff_goal, nav_pad.goal) else None
        plan = mppi.solve(
            nom_drive, fp, nav_pad, min_linear_command=0.0, prev_u=inner.previous,
            warm_start=prev_seq, dt_sim_star=inner.dt, guide_goal=g_goal,
        )
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, plan["action"],
            dt_sim_star=inner.dt, min_linear_command=0.0, extra_candidates=plan["candidate_actions"],
        )
        occ = detect_occlusion_frontiers(
            nom_drive, fp, nav_pad, dt_hold=inner.dt,
            v_peek=OCC_V_PEEK, peek_buffer_L=OCC_PEEK_BUF, hocbf_scale=0.85,
        )
        u_occ, _ = apply_occlusion_peeking_guard(u, occ, v_cur=float(nav_pad.velocity[0]), min_linear_command=0.0)
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, u_occ,
            dt_sim_star=inner.dt, min_linear_command=0.0, extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        ep_obs.append({
            "field": obs["field"].astype(np.float32),
            "aux": obs["aux"].astype(np.float32),
            "polar": obs["polar"].astype(np.float32),
        })
        ep_acts.append(np.asarray(u, dtype=np.float32))

        u_phys = _apply_residual_dr_cmd(u, dr, q, 0.0)
        if dr["active"] and dr["accel_scale"] < 0.99:
            u_phys = dr["accel_scale"] * u_phys + (1.0 - dr["accel_scale"]) * np.clip(nav.velocity, [0.0, -1.0], [1.0, 1.0])
        _, _, term, trunc, info = env.step(u_phys)
        min_clr = min(min_clr, float(info.get("clearance", 1.0)))
        if term or trunc:
            thresh = 0.015 if (dr["active"] or delay_obs > 0) else 0.020
            if info.get("is_success") and not info.get("collision") and min_clr >= thresh:
                return _pack_episode(ep_obs, ep_acts, seed)
            return None
    return None


# ---------------------------------------------------------------------------
# DOMAIN 4: Pure-NumPy Moving-Target Dynamic Crowd (Native F2^proj + Residual DR)
# ---------------------------------------------------------------------------
def _obs_dict_proj(world: _SyntheticMovingWorld, nav32: Observation, nav_dense: Observation) -> dict[str, np.ndarray]:
    fld = viability_field(
        world.drive, world.fp, nav32, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=world.min_v, backup_model="projected_cbf",
    )
    pi_vals = [float(np.clip(getattr(world.drive, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(math.hypot(nav32.goal[0], nav32.goal[1]))
    heading = float(math.atan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, math.sin(heading), math.cos(heading),
        pi_vals, float(np.clip(world.aspect, *UNIVERSAL_RANGES["aspect"])),
        world.dt, world.previous,
    ].astype(np.float32)
    pol = far_polar_map(nav_dense, n_bins=64, max_range=12.0).astype(np.float32)
    return {"field": fld.channels.astype(np.float32), "aux": aux, "polar": pol}


def _d4_moving_worker(seed: int):
    rng = np.random.default_rng(seed + 809)
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.70)
    dr = _sample_residual_dr(rng, prob=0.40)
    q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
    nom_drive = world.drive
    true_drive = _perturb_drive(nom_drive, dr["accel_scale"]) if dr["active"] else nom_drive
    mcfg = v2_mppi_cfg(0.0, world.dt, n_samples=80, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.032)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 17)
    guide = LocalGeodesicGuidance(enable_goal_lead=True)
    prev_seq = None
    ep_obs, ep_acts = [], []
    min_ep_clr = float("inf")

    for _ in range(world.max_steps):
        nav32 = world.scan(32)
        nav96 = world.scan(96)
        eff_goal = guide.observe(nav96, turn_rate=nom_drive.turn, aspect=world.aspect, dt_star=world.dt)
        obs = _obs_dict_proj(world, nav32, nav96)
        g_goal = eff_goal if not np.allclose(eff_goal, nav96.goal) else None
        nav_plan = replace(nav96, safety_clearance=nav96.safety_clearance + (0.015 if dr["active"] else 0.0))
        plan = mppi.solve(
            nom_drive, world.fp, nav_plan, min_linear_command=world.min_v,
            prev_u=world.previous, warm_start=prev_seq, dt_sim_star=world.dt, guide_goal=g_goal,
        )
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, world.fp, nav_plan, plan["action"],
            dt_sim_star=world.dt, min_linear_command=world.min_v, extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        ep_obs.append(obs)
        ep_acts.append(np.asarray(u, dtype=np.float32))

        u_phys = _apply_residual_dr_cmd(u, dr, q, world.min_v)
        world.drive = true_drive
        arr, col, c_step = world.step(u_phys)
        world.drive = nom_drive
        min_ep_clr = min(min_ep_clr, c_step)
        if col:
            return None
        if arr:
            thresh = 0.018 if dr["active"] else 0.025
            if min_ep_clr >= thresh:
                return _pack_episode(ep_obs, ep_acts, seed)
            return None
    return None


def stage_collect(args) -> None:
    dom_dir = args.out / "domains"
    dom_dir.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()

    # --- Domain 1: Official BARN-240 + DynaBARN-45 + Hard-DR (F2^proj + Residual DR) ---
    d1_path = dom_dir / "d1_barn_dyna_dr.npz"
    if not d1_path.exists() or args.force:
        t0 = perf_counter()
        n_w = args.workers
        ep_per_w = max(1, args.d1_eps // n_w)
        jobs = [(w, ep_per_w, 710000) for w in range(n_w)]
        sps, auxs, pols, acts, sds = [], [], [], [], []
        kept = 0
        with ProcessPoolExecutor(max_workers=n_w, initializer=_worker_init) as ex:
            for r in ex.map(_d1_barn_worker, jobs):
                if r is not None:
                    sps.append(r[0]); auxs.append(r[1]); pols.append(r[2])
                    acts.append(r[3]); sds.append(r[4]); kept += r[5]
        sp, aux, pol, act, sd = map(np.concatenate, (sps, auxs, pols, acts, sds))
        np.savez_compressed(d1_path, sp=sp, aux=aux, polar=pol, act=act, seed=sd)
        print(f"[D1 barn_dyna_dr] {len(sp)} frames ({kept}/{ep_per_w*n_w} eps) in {perf_counter()-t0:.1f}s -> {d1_path}", flush=True)
    else:
        print(f"[D1 barn_dyna_dr] exists -> {d1_path}", flush=True)

    # --- Domain 2: Strict Coupled IR-SIM Turns (F2^proj + Step4 + Residual DR) ---
    d2_path = dom_dir / "d2_irsim_turns_dr.npz"
    if not d2_path.exists() or args.force:
        t0 = perf_counter()
        courses = ("gate_bend", "gate_slalom", "gate_split")
        jobs = []
        for idx in range(args.d2_eps):
            c = courses[idx % len(courses)]
            sp_name = "train"
            jobs.append((c, sp_name, 636000 + idx))
        sps, auxs, pols, acts, sds = [], [], [], [], []
        kept = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            for i, r in enumerate(ex.map(_d2_turns_worker, jobs), 1):
                if r is not None:
                    sps.append(r[0]); auxs.append(r[1]); pols.append(r[2])
                    acts.append(r[3]); sds.append(r[4]); kept += r[5]
                if i % 100 == 0 or i == len(jobs):
                    print(f"  [D2 irsim_turns] {i}/{len(jobs)} kept={kept} ({perf_counter()-t0:.1f}s)", flush=True)
        sp, aux, pol, act, sd = map(np.concatenate, (sps, auxs, pols, acts, sds))
        np.savez_compressed(d2_path, sp=sp, aux=aux, polar=pol, act=act, seed=sd)
        print(f"[D2 irsim_turns_dr] {len(sp)} frames ({kept}/{len(jobs)} eps) in {perf_counter()-t0:.1f}s -> {d2_path}", flush=True)
    else:
        print(f"[D2 irsim_turns_dr] exists -> {d2_path}", flush=True)

    # --- Domain 3: Existing P3 Native v2 Pool (53k) + Residual DR Crossings/Delay ---
    d3_path = dom_dir / "d3_cross_delay_blind.npz"
    if not d3_path.exists() or args.force:
        t0 = perf_counter()
        sps, auxs, pols, acts, sds = [], [], [], [], []
        if P3_POOL.exists():
            with np.load(P3_POOL) as f:
                sps.append(f["sp"].astype(np.float32))
                auxs.append(f["aux"].astype(np.float32))
                pols.append(f["polar"].astype(np.float32))
                acts.append(f["act"].astype(np.float32))
                sds.append(f["seed"].astype(np.int64))
            print(f"  [D3] loaded {len(sps[0])} verified native v2 frames from {P3_POOL.name}", flush=True)
        courses = ("gate_sync", "fast_cut_in", "dyna_barn")
        jobs = []
        for idx in range(args.d3_extra_eps):
            c = courses[idx % len(courses)]
            d_obs = 2 if (idx % 3 == 0) else (1 if idx % 3 == 1 else 0)
            jobs.append((c, "train", 638000 + idx, d_obs))
        kept = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            for i, r in enumerate(ex.map(_d3_cross_dr_worker, jobs), 1):
                if r is not None:
                    sps.append(r[0]); auxs.append(r[1]); pols.append(r[2])
                    acts.append(r[3]); sds.append(r[4]); kept += r[5]
                if i % 80 == 0 or i == len(jobs):
                    print(f"  [D3 cross_dr] {i}/{len(jobs)} kept={kept} ({perf_counter()-t0:.1f}s)", flush=True)
        sp, aux, pol, act, sd = map(np.concatenate, (sps, auxs, pols, acts, sds))
        np.savez_compressed(d3_path, sp=sp, aux=aux, polar=pol, act=act, seed=sd)
        print(f"[D3 cross_delay_blind] {len(sp)} frames (+{kept} DR eps) in {perf_counter()-t0:.1f}s -> {d3_path}", flush=True)
    else:
        print(f"[D3 cross_delay_blind] exists -> {d3_path}", flush=True)

    # --- Domain 4: Pure-NumPy Moving-Target Crowd (F2^proj + Residual DR) ---
    d4_path = dom_dir / "d4_moving_dr.npz"
    if not d4_path.exists() or args.force:
        t0 = perf_counter()
        seeds_in = [637000 + i for i in range(args.d4_eps)]
        sps, auxs, pols, acts, sds = [], [], [], [], []
        kept = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            for i, r in enumerate(ex.map(_d4_moving_worker, seeds_in), 1):
                if r is not None:
                    sps.append(r[0]); auxs.append(r[1]); pols.append(r[2])
                    acts.append(r[3]); sds.append(r[4]); kept += r[5]
                if i % 100 == 0 or i == len(seeds_in):
                    print(f"  [D4 moving_dr] {i}/{len(seeds_in)} kept={kept} ({perf_counter()-t0:.1f}s)", flush=True)
        sp, aux, pol, act, sd = map(np.concatenate, (sps, auxs, pols, acts, sds))
        np.savez_compressed(d4_path, sp=sp, aux=aux, polar=pol, act=act, seed=sd)
        print(f"[D4 moving_dr] {len(sp)} frames ({kept}/{len(seeds_in)} eps) in {perf_counter()-t0:.1f}s -> {d4_path}", flush=True)
    else:
        print(f"[D4 moving_dr] exists -> {d4_path}", flush=True)

    print(f"[COLLECT DONE] total elapsed {perf_counter()-t_all:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# STAGE 2: Train 3-Seed Native v2 Backbone on GPU
# ---------------------------------------------------------------------------
def stage_backbone(args) -> None:
    device = args.device
    dom_dir = args.out / "domains"
    paths = [
        dom_dir / "d1_barn_dyna_dr.npz",
        dom_dir / "d2_irsim_turns_dr.npz",
        dom_dir / "d3_cross_delay_blind.npz",
        dom_dir / "d4_moving_dr.npz",
    ]
    weights = [0.30, 0.25, 0.25, 0.20]
    b_sizes = [154, 128, 128, 102]
    assert sum(b_sizes) == 512

    domains = []
    hashes = {}
    for p in paths:
        with np.load(p) as f:
            sp_np = f["sp"].astype(np.float32)
            aux_np = f["aux"].astype(np.float32)
            act_np = f["act"].astype(np.float32)
            pol_np = f["polar"].astype(np.float32)
        # Filter inertial freeze/dead-stop poison frames (far from goal, zero forward & zero yaw)
        keep = ~((np.abs(act_np[:, 0, 0]) < 0.10) & (np.abs(act_np[:, 0, 1]) < 0.14) & (aux_np[:, 2] > 0.60))
        sp_np, aux_np, act_np, pol_np = sp_np[keep], aux_np[keep], act_np[keep], pol_np[keep]
        arrs = tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (sp_np, aux_np, act_np, pol_np))
        domains.append(arrs)
        hashes[p.stem] = sha256(p.read_bytes()).hexdigest()[:16]
        print(f"[backbone] loaded {p.name}: {len(arrs[0]):,} active frames (filtered {(~keep).sum():,} freeze frames, sha256={hashes[p.stem]})", flush=True)

    total_frames = sum(len(d[0]) for d in domains)
    print(f"[backbone] TOTAL native Theory v2 frames = {total_frames:,}", flush=True)

    mean = sum(w * d[1].double().mean(0) for w, d in zip(weights, domains))
    var = sum(w * ((d[1].double() - mean) ** 2).mean(0) for w, d in zip(weights, domains))
    std = var.sqrt().clamp_min(1e-3)
    mean_np, std_np = mean.float().cpu().numpy(), std.float().cpu().numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        t0 = perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_backbone("none").to(device).train()
        model.context_route = "field"
        model.set_aux_stats(mean_np, std_np)
        ema = deepcopy(model).eval().requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.05 * args.lr)
        gen = torch.Generator(device=device).manual_seed(seed + 777)

        losses = []
        for step in range(1, args.steps + 1):
            parts = [[] for _ in range(4)]
            for dom, bs in zip(domains, b_sizes):
                idx = torch.randint(0, len(dom[0]), (bs,), generator=gen, device=device)
                for k in range(4):
                    parts[k].append(dom[k][idx])
            sp_b, aux_b, act_b, pol_b = (torch.cat(p, dim=0) for p in parts)
            # Mild on-the-fly residual Pi jitter (slots 5..11) + causal-confusion prev_u dropout (slots 13..15)
            aux_b = aux_b.clone()
            aux_b[:, 5:12] += 0.015 * torch.randn((len(aux_b), 7), generator=gen, device=device)
            drop_pu = torch.rand((len(aux_b), 1), generator=gen, device=device) < 0.35
            aux_b[:, 13:15] = torch.where(drop_pu, torch.zeros_like(aux_b[:, 13:15]), aux_b[:, 13:15] + 0.08 * torch.randn((len(aux_b), 2), generator=gen, device=device))

            opt.zero_grad(set_to_none=True)
            loss = model.flow_loss(sp_b, aux_b, act_b, pol_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
            if step % 1000 == 0 or step == args.steps:
                lv = float(loss.detach().item())
                losses.append(lv)
                print(f"[backbone v2 s{seed}] step {step}/{args.steps} loss={lv:.5f} ({perf_counter()-t0:.1f}s)", flush=True)

        path = args.out / f"backbone_v2_s{seed}.pt"
        ema.save(path)
        meta = dict(
            stage="backbone_v2",
            seed=seed,
            steps=args.steps,
            batch=512,
            lr=args.lr,
            total_frames=total_frames,
            domain_frames=[len(d[0]) for d in domains],
            domain_weights=weights,
            hashes=hashes,
            losses=losses,
            elapsed_s=round(perf_counter() - t0, 2),
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"Saved {path} ({meta['elapsed_s']}s)", flush=True)


# ---------------------------------------------------------------------------
# STAGE 3: Native F2^proj Counterfactual Collection & 64-Unit GRU VoR Training
# ---------------------------------------------------------------------------
_CF_POL = None


def _cf_init(bb_path: str) -> None:
    global _CF_POL
    _worker_init()
    bb = DCSVFFlowPolicy.load(bb_path, device="cpu").eval()
    _CF_POL = UnifiedDCSVFPolicy(bb, None)


def _cf_moving_v2_worker(seed: int):
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.75)
    mcfg = v2_mppi_cfg(0.0, world.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.032)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 99)
    guide = LocalGeodesicGuidance(enable_goal_lead=True)
    tracker = TemporalTracker()
    prev_seq = None

    seq_sp, seq_aux, seq_hist, seq_u, seq_bclr = [], [], [], [], []
    seq_cfeats, seq_cmask = [], []
    seq_vor_mask, seq_risk_y, seq_prog_y, seq_cost_y = [], [], [], []
    seq_fr_mask, seq_fr_y = [], []

    H_CF = 7
    for step in range(min(world.max_steps, 140)):
        nav32 = world.scan(32)
        nav96 = world.scan(96)
        eff_goal = guide.observe(nav96, turn_rate=world.drive.turn, aspect=world.aspect, dt_star=world.dt)
        hist = tracker.step_features(nav96, world.dt)
        obs = _obs_dict_proj(world, nav32, nav96)
        chunk, _ = _CF_POL.propose_chunk(obs["field"], obs["aux"], obs_polar=obs["polar"], min_linear_command=world.min_v)
        u_s1 = chunk[0]
        b_clr = _bilinear_backup(obs["field"], u_s1)
        gres = guide.query()

        g_dist0 = float(math.hypot(*(world.goal - world.state[:2])))
        phys_ok = accepts(obs["field"], u_s1, nav96)
        do_cf = (step % 4 == 0) or (not phys_ok) or gres.occluded or (tracker._stall_ticks >= 3)

        vor_m = 0.0; risk_y = 0.0; prog_y = 0.0; cost_y = 0.25
        fr_m = 0.0; fr_y = 0

        if do_cf:
            snap = world.clone_state()

            def eval_branch(first_u, use_mppi_guide=None):
                world.restore_state(snap)
                m_c = float("inf")
                arr_b = col_b = False
                p_seq = None
                for k in range(H_CF):
                    if k == 0:
                        uk = first_u
                    else:
                        n32 = world.scan(32); n96 = world.scan(96)
                        if use_mppi_guide is not None and k <= 2:
                            pl = mppi.solve(
                                world.drive, world.fp, n96, min_linear_command=world.min_v,
                                prev_u=world.previous, warm_start=p_seq, dt_sim_star=world.dt,
                                guide_goal=use_mppi_guide,
                            )
                            uk, _, _ = mppi.certify_action_with_brake(
                                world.drive, world.fp, n96, pl["action"], dt_sim_star=world.dt,
                                min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"],
                            )
                            p_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
                        else:
                            ob = _obs_dict_proj(world, n32, n96)
                            ck, _ = _CF_POL.propose_chunk(ob["field"], ob["aux"], obs_polar=ob["polar"], min_linear_command=world.min_v)
                            uk = ck[0]
                    ar, co, cs = world.step(uk)
                    m_c = min(m_c, cs)
                    if co:
                        col_b = True; break
                    if ar:
                        arr_b = True; break
                g_end = 0.0 if arr_b else float(math.hypot(*(world.goal - world.state[:2])))
                prog = (g_dist0 - g_end) / max(1.0, H_CF * world.dt)
                return (not col_b), m_c, prog, arr_b

            safe_s1, clr_s1, prog_s1, _ = eval_branch(u_s1, None)
            valid_ks = np.flatnonzero(gres.valid_mask)
            if len(valid_ks) == 0:
                valid_ks = np.array([0])
            best_score = -1e9
            best_k = 0
            best_s2 = (False, -1.0, -1.0, False)
            for k in valid_ks:
                g_cand = gres.candidates[k] if gres.occluded else (eff_goal if not np.allclose(eff_goal, nav96.goal) else None)
                world.restore_state(snap)
                pl = mppi.solve(
                    world.drive, world.fp, nav96, min_linear_command=world.min_v,
                    prev_u=world.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                    dt_sim_star=world.dt, guide_goal=g_cand,
                )
                u_s2, _, _ = mppi.certify_action_with_brake(
                    world.drive, world.fp, nav96, pl["action"], dt_sim_star=world.dt,
                    min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"],
                )
                res_k = eval_branch(u_s2, g_cand)
                sc_k = 10.0 * float(res_k[0]) + 2.5 * res_k[2] + 1.5 * min(res_k[1], 0.35) + 4.0 * float(res_k[3])
                if sc_k > best_score:
                    best_score = sc_k; best_k = int(k); best_s2 = res_k
            world.restore_state(snap)

            vor_m = 1.0
            risk_y = 1.0 if ((not safe_s1 and best_s2[0]) or (clr_s1 < 0.04 and best_s2[1] > clr_s1 + 0.06)) else 0.0
            prog_y = float(np.clip(best_s2[2] - prog_s1, -1.0, 1.0))
            cost_y = 0.0 if (risk_y > 0.5 or prog_y > 0.25) else 1.0
            if gres.occluded and len(valid_ks) >= 2:
                fr_m = 1.0; fr_y = best_k

        seq_sp.append(obs["field"].astype(np.float32))
        seq_aux.append(obs["aux"].astype(np.float32))
        seq_hist.append(hist)
        seq_u.append(u_s1.astype(np.float32))
        seq_bclr.append(np.float32(b_clr))
        seq_cfeats.append(gres.features.astype(np.float32))
        seq_cmask.append(gres.valid_mask.astype(bool))
        seq_vor_mask.append(np.float32(vor_m))
        seq_risk_y.append(np.float32(risk_y))
        seq_prog_y.append(np.float32(prog_y))
        seq_cost_y.append(np.float32(cost_y))
        seq_fr_mask.append(np.float32(fr_m))
        seq_fr_y.append(np.int64(fr_y))

        if phys_ok and (tracker._stall_ticks < 4):
            u_exec = u_s1; used = False
            prev_seq = np.vstack([chunk[1:], chunk[-1:]])
        else:
            g_use = gres.guide_goal if (gres.occluded or not np.allclose(eff_goal, nav96.goal)) else None
            pl = mppi.solve(
                world.drive, world.fp, nav96, min_linear_command=world.min_v,
                prev_u=world.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                dt_sim_star=world.dt, guide_goal=g_use,
            )
            u_exec, _, _ = mppi.certify_action_with_brake(
                world.drive, world.fp, nav96, pl["action"], dt_sim_star=world.dt,
                min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"],
            )
            prev_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
            used = True
        next_st = world.drive.step(np.r_[0.0, 0.0, 0.0, nav96.velocity], u_exec, world.dt)
        tracker.record_execution(used, next_st[3:])
        arr, col, _ = world.step(u_exec)
        if arr or col:
            break

    if len(seq_sp) < 8:
        return None
    return dict(
        sp=np.asarray(seq_sp), aux=np.asarray(seq_aux), hist=np.asarray(seq_hist), u=np.asarray(seq_u),
        bclr=np.asarray(seq_bclr), cfeats=np.asarray(seq_cfeats), cmask=np.asarray(seq_cmask),
        vor_mask=np.asarray(seq_vor_mask), risk_y=np.asarray(seq_risk_y),
        prog_y=np.asarray(seq_prog_y), cost_y=np.asarray(seq_cost_y),
        fr_mask=np.asarray(seq_fr_mask), fr_y=np.asarray(seq_fr_y),
    )


def _cf_irsim_v2_worker(job):
    course, split, seed = job
    env = CapabilityEnv()
    env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    sensor = TrackSensor("exact_tracked", 0, seed)
    model = inner.drive.model
    fkw = v2_field_kwargs(0.0, inner.dt, conformal=False, projected=True)
    mcfg = v2_mppi_cfg(0.0, inner.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.032)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 77)
    guide = LocalGeodesicGuidance(enable_goal_lead=False)
    tracker = TemporalTracker()
    prev_seq = None

    seq_sp, seq_aux, seq_hist, seq_u, seq_bclr = [], [], [], [], []
    seq_cfeats, seq_cmask = [], []
    seq_vor_mask, seq_risk_y, seq_prog_y, seq_cost_y = [], [], [], []
    seq_fr_mask, seq_fr_y = [], []

    for step in range(160):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav = replace(nav, safety_clearance=nav.safety_clearance + 0.05)
        guide.observe(nav, turn_rate=model.turn, aspect=inner.footprint_width, dt_star=inner.dt)
        hist = tracker.step_features(nav, inner.dt)
        obs = network_input(nav, model, inner.footprint, inner.footprint_width, inner.dt, inner.previous, 0.0, include_backup_raw=True, **fkw)
        chunk, _ = _CF_POL.propose_chunk(obs["field"], obs["aux"], min_linear_command=0.0)
        u_s1 = chunk[0]
        b_clr = _bilinear_backup(obs["field"], u_s1)
        gres = guide.query()
        phys_ok = accepts(obs["field"], u_s1, nav)
        do_cf = (step % 4 == 0) or (not phys_ok) or gres.occluded or (tracker._stall_ticks >= 3)

        vor_m = 0.0; risk_y = 0.0; prog_y = 0.0; cost_y = 0.25
        fr_m = 0.0; fr_y = 0

        if do_cf:
            ok_s1, clr_s1 = mppi.certify_sequence(model, inner.footprint, nav, chunk[:4], prev_u=inner.previous, min_linear_command=0.0, dt_sim_star=inner.dt)
            g0 = float(np.linalg.norm(nav.goal))
            st_s1 = np.r_[0.0, 0.0, 0.0, nav.velocity]
            for uk in chunk[:4]:
                st_s1 = model.step(st_s1, uk, inner.dt)
            prog_s1 = (g0 - float(np.hypot(*(nav.goal - st_s1[:2])))) / max(1.0, 4.0 * inner.dt)

            valid_ks = np.flatnonzero(gres.valid_mask)
            if len(valid_ks) == 0:
                valid_ks = np.array([0])
            best_sc = -1e9
            best_k = 0
            best_ok = False; best_clr = -1.0; best_prog = -1.0
            for k in valid_ks:
                g_cand = gres.candidates[k] if gres.occluded else None
                pl = mppi.solve(
                    model, inner.footprint, nav, min_linear_command=0.0,
                    prev_u=inner.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                    dt_sim_star=inner.dt, guide_goal=g_cand,
                )
                seq_k = pl["sequence"][:4]
                ok_k, clr_k = mppi.certify_sequence(model, inner.footprint, nav, seq_k, prev_u=inner.previous, min_linear_command=0.0, dt_sim_star=inner.dt)
                st_k = np.r_[0.0, 0.0, 0.0, nav.velocity]
                for uk in seq_k:
                    st_k = model.step(st_k, uk, inner.dt)
                prog_k = (g0 - float(np.hypot(*(nav.goal - st_k[:2])))) / max(1.0, 4.0 * inner.dt)
                sc_k = 8.0 * float(ok_k) + 2.5 * prog_k + 1.5 * min(clr_k, 0.35)
                if sc_k > best_sc:
                    best_sc = sc_k; best_k = int(k); best_ok = ok_k; best_clr = clr_k; best_prog = prog_k

            vor_m = 1.0
            risk_y = 1.0 if ((not ok_s1 and best_ok) or (clr_s1 < 0.04 and best_clr > clr_s1 + 0.06)) else 0.0
            prog_y = float(np.clip(best_prog - prog_s1, -1.0, 1.0))
            cost_y = 0.0 if (risk_y > 0.5 or prog_y > 0.22) else 1.0
            if gres.occluded and len(valid_ks) >= 2:
                fr_m = 1.0; fr_y = best_k

        seq_sp.append(obs["field"].astype(np.float32))
        seq_aux.append(obs["aux"].astype(np.float32))
        seq_hist.append(hist)
        seq_u.append(u_s1.astype(np.float32))
        seq_bclr.append(np.float32(b_clr))
        seq_cfeats.append(gres.features.astype(np.float32))
        seq_cmask.append(gres.valid_mask.astype(bool))
        seq_vor_mask.append(np.float32(vor_m))
        seq_risk_y.append(np.float32(risk_y))
        seq_prog_y.append(np.float32(prog_y))
        seq_cost_y.append(np.float32(cost_y))
        seq_fr_mask.append(np.float32(fr_m))
        seq_fr_y.append(np.int64(fr_y))

        if phys_ok and (tracker._stall_ticks < 4):
            u_exec = u_s1; used = False
            prev_seq = np.vstack([chunk[1:], chunk[-1:]])
        else:
            g_use = gres.guide_goal if gres.occluded else None
            pl = mppi.solve(
                model, inner.footprint, nav, min_linear_command=0.0,
                prev_u=inner.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                dt_sim_star=inner.dt, guide_goal=g_use,
            )
            u_exec, _, _ = mppi.certify_action_with_brake(
                model, inner.footprint, nav, pl["action"], dt_sim_star=inner.dt,
                min_linear_command=0.0, extra_candidates=pl["candidate_actions"],
            )
            prev_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
            used = True
        next_st = model.step(np.r_[0.0, 0.0, 0.0, nav.velocity], u_exec, inner.dt)
        tracker.record_execution(used, next_st[3:])
        _, _, term, trunc, _ = env.step(u_exec)
        if term or trunc:
            break

    if len(seq_sp) < 8:
        return None
    return dict(
        sp=np.asarray(seq_sp), aux=np.asarray(seq_aux), hist=np.asarray(seq_hist), u=np.asarray(seq_u),
        bclr=np.asarray(seq_bclr), cfeats=np.asarray(seq_cfeats), cmask=np.asarray(seq_cmask),
        vor_mask=np.asarray(seq_vor_mask), risk_y=np.asarray(seq_risk_y),
        prog_y=np.asarray(seq_prog_y), cost_y=np.asarray(seq_cost_y),
        fr_mask=np.asarray(seq_fr_mask), fr_y=np.asarray(seq_fr_y),
    )


def stage_vor(args) -> None:
    cf_path = args.out / "cf_sequences_v2.npz"
    bb_ref = args.out / f"backbone_v2_s{args.seeds[0]}.pt"
    if not cf_path.exists() or args.force:
        t0 = perf_counter()
        seqs = []
        mov_seeds = [639000 + i for i in range(args.cf_moving)]
        courses = ("gate_bend", "gate_slalom", "gate_split", "gate_sync", "fast_cut_in")
        ir_jobs = [(courses[i % len(courses)], "train", 639500 + i) for i in range(args.cf_irsim)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_cf_init, initargs=(str(bb_ref),)) as ex:
            for r in ex.map(_cf_moving_v2_worker, mov_seeds):
                if r is not None:
                    seqs.append(r)
            print(f"[CF v2] moving_target: {len(seqs)}/{len(mov_seeds)} seqs ({perf_counter()-t0:.1f}s)", flush=True)
            n_mov = len(seqs)
            for r in ex.map(_cf_irsim_v2_worker, ir_jobs):
                if r is not None:
                    seqs.append(r)
            print(f"[CF v2] irsim: {len(seqs)-n_mov}/{len(ir_jobs)} seqs ({perf_counter()-t0:.1f}s)", flush=True)

        E = len(seqs)
        T_max = max(len(s["sp"]) for s in seqs)
        lengths = np.asarray([len(s["sp"]) for s in seqs], dtype=np.int64)
        padded = {}
        for k in seqs[0]:
            shp = (E, T_max) + seqs[0][k].shape[1:]
            arr = np.zeros(shp, dtype=seqs[0][k].dtype)
            for i, s in enumerate(seqs):
                arr[i, : len(s[k])] = s[k]
            padded[k] = arr
        padded["lengths"] = lengths
        np.savez_compressed(cf_path, **padded)
        print(f"[CF v2] saved E={E}, T_max={T_max} -> {cf_path} ({perf_counter()-t0:.1f}s)", flush=True)

    # Train 64-unit GRU VoR head on GPU for each seed!
    device = args.device
    with np.load(cf_path) as f:
        lengths = torch.as_tensor(f["lengths"], dtype=torch.long, device=device)
        sp_all = torch.as_tensor(f["sp"], dtype=torch.float32, device=device)
        aux_all = torch.as_tensor(f["aux"], dtype=torch.float32, device=device)
        hist = torch.as_tensor(f["hist"], dtype=torch.float32, device=device)
        u_s1 = torch.as_tensor(f["u"], dtype=torch.float32, device=device)
        bclr = torch.as_tensor(f["bclr"], dtype=torch.float32, device=device)
        cfeats = torch.as_tensor(f["cfeats"], dtype=torch.float32, device=device)
        cmask = torch.as_tensor(f["cmask"], dtype=torch.bool, device=device)
        vor_mask = torch.as_tensor(f["vor_mask"], dtype=torch.float32, device=device)
        risk_y = torch.as_tensor(f["risk_y"], dtype=torch.float32, device=device)
        prog_y = torch.as_tensor(f["prog_y"], dtype=torch.float32, device=device)
        cost_y = torch.as_tensor(f["cost_y"], dtype=torch.float32, device=device)
        fr_mask = torch.as_tensor(f["fr_mask"], dtype=torch.float32, device=device)
        fr_y = torch.as_tensor(f["fr_y"], dtype=torch.long, device=device)

    E, T_max = sp_all.shape[:2]
    n_val = min(max(2, int(0.15 * E)), max(1, E - 1))
    perm = torch.randperm(E, generator=torch.Generator().manual_seed(20261220))
    val_idx = perm[:n_val].to(device)
    trn_idx = perm[n_val:].to(device)
    cf_hash = sha256(cf_path.read_bytes()).hexdigest()[:16]

    for seed in args.seeds:
        t0 = perf_counter()
        bb_path = args.out / f"backbone_v2_s{seed}.pt"
        backbone = DCSVFFlowPolicy.load(bb_path, device=device).eval()
        wrapper_gpu = UnifiedDCSVFPolicy(backbone, None)
        with torch.no_grad():
            flat_sp = sp_all.reshape(-1, 4, 11, 11)
            flat_aux = aux_all.reshape(-1, 15)
            chunks = [wrapper_gpu.fast_encode(flat_sp[i0 : i0 + 4096], flat_aux[i0 : i0 + 4096], None)
                      for i0 in range(0, len(flat_sp), 4096)]
            cond = torch.cat(chunks, dim=0).reshape(E, T_max, -1)
        D_cond = cond.shape[-1]
        backbone_cpu = DCSVFFlowPolicy.load(bb_path, device="cpu").eval()

        torch.manual_seed(seed)
        head = TemporalVoRHead(cond_dim=D_cond, proj_dim=32, hidden_dim=64, memory_mode="gru").to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.vor_steps, eta_min=1e-4)
        gen = torch.Generator(device=device).manual_seed(seed + 919)

        def forward_batch(b_idx):
            B = len(b_idx)
            c_b = cond[b_idx]; h_b = hist[b_idx]; u_b = u_s1[b_idx]; bc_b = bclr[b_idx]
            cf_b = cfeats[b_idx]; cm_b = cmask[b_idx]
            vm_b = vor_mask[b_idx]; ry_b = risk_y[b_idx]; py_b = prog_y[b_idx]; cy_b = cost_y[b_idx]
            fm_b = fr_mask[b_idx]; fy_b = fr_y[b_idx]
            lens = lengths[b_idx]
            t_lim = int(lens.max().item())

            h_state = None
            z_steps = []
            for t in range(t_lim):
                h_state = head.step_memory(c_b[:, t], h_b[:, t], h_state)
                z_steps.append(h_state)
            z_all = torch.stack(z_steps, dim=1)

            t_grid = torch.arange(t_lim, device=device)[None, :] < lens[:, None]
            vm_eff = vm_b[:, :t_lim] * t_grid.float()
            fm_eff = fm_b[:, :t_lim] * t_grid.float()

            pred = head.predict_vor(
                z_all.reshape(-1, 64),
                u_b[:, :t_lim].reshape(-1, 2),
                bc_b[:, :t_lim].reshape(-1, 1),
            ).reshape(B, t_lim, 3)

            vm_sum = vm_eff.sum().clamp_min(1.0)
            l_risk = (F.binary_cross_entropy_with_logits(pred[..., 0], ry_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum
            l_prog = (F.smooth_l1_loss(pred[..., 1], py_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum
            l_cost = (F.binary_cross_entropy_with_logits(pred[..., 2], cy_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum

            fm_sum = fm_eff.sum().clamp_min(1.0)
            fr_logits = head.score_frontiers(
                z_all.reshape(-1, 64),
                cf_b[:, :t_lim].reshape(-1, cf_b.shape[2], cf_b.shape[3]),
                cm_b[:, :t_lim].reshape(-1, cm_b.shape[2]),
            ).reshape(B, t_lim, -1)
            l_fr = (F.cross_entropy(fr_logits.reshape(-1, fr_logits.shape[-1]), fy_b[:, :t_lim].reshape(-1), reduction="none").reshape(B, t_lim) * fm_eff).sum() / fm_sum

            total = 1.2 * l_risk + 1.0 * l_prog + 0.4 * l_cost + 1.0 * l_fr
            with torch.no_grad():
                fr_acc = (((fr_logits.argmax(-1) == fy_b[:, :t_lim]).float() * fm_eff).sum() / fm_sum).item()
                risk_pred = (torch.sigmoid(pred[..., 0]) > 0.5).float()
                risk_acc = (((risk_pred == ry_b[:, :t_lim]).float() * vm_eff).sum() / vm_sum).item()
                prog_mae = ((pred[..., 1] - py_b[:, :t_lim]).abs() * vm_eff).sum().item() / vm_sum.item()
            return total, dict(l_risk=l_risk.item(), l_prog=l_prog.item(), l_fr=l_fr.item(),
                               fr_acc=fr_acc, risk_acc=risk_acc, prog_mae=prog_mae)

        vm = {}
        for step in range(1, args.vor_steps + 1):
            head.train()
            pick = trn_idx[torch.randint(0, len(trn_idx), (min(48, len(trn_idx)),), generator=gen, device=device)]
            opt.zero_grad(set_to_none=True)
            loss, _ = forward_batch(pick)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0 or step == args.vor_steps:
                head.eval()
                with torch.no_grad():
                    vl, vm = forward_batch(val_idx)
                print(f"[vor gru s{seed}] step {step}/{args.vor_steps} val_loss={vl.item():.4f} "
                      f"fr_acc={vm['fr_acc']*100:.1f}% risk_acc={vm['risk_acc']*100:.1f}% prog_mae={vm['prog_mae']:.3f}", flush=True)

        head.eval().cpu()
        unified = UnifiedDCSVFPolicy(
            deepcopy(backbone_cpu).cpu().eval(),
            head,
            vor_weights=(1.1, 1.0, 0.25),
            vor_threshold=0.72,
        )
        save_path = args.out / f"v2_final_gru_s{seed}.pt"
        unified.save(save_path)
        meta = dict(
            stage="vor_v2_gru",
            seed=seed,
            backbone_ckpt=str(bb_path),
            cf_sha256=cf_hash,
            val_metrics=vm,
            elapsed_s=round(perf_counter() - t0, 2),
        )
        save_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"Saved {save_path} ({meta['elapsed_s']}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "backbone", "vor", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--d1-eps", type=int, default=900)
    p.add_argument("--d2-eps", type=int, default=540)
    p.add_argument("--d3-extra-eps", type=int, default=240)
    p.add_argument("--d4-eps", type=int, default=560)
    p.add_argument("--cf-moving", type=int, default=120)
    p.add_argument("--cf-irsim", type=int, default=100)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--vor-steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)

    if a.stage in ("collect", "all"):
        stage_collect(a)
    if a.stage in ("backbone", "all"):
        stage_backbone(a)
    if a.stage in ("vor", "all"):
        stage_vor(a)


if __name__ == "__main__":
    main()
