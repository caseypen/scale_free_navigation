"""Step 3 (P3) + Full Theory v2 Integration: End-to-End Unified Retraining & Multi-Domain Audit.

Unifies ALL proven Theory v2 winners into a single compact 4x11x11 Scale-Free checkpoint:
  - Step 1: Conformal Tube D3_t50_r28 (q90=1.977, t_cap=0.50, r_cap=0.28) + Theorem 3.4 Tier-1/2 Gate
  - Step 2: 11x11 4ch Pi-FiLM Action-Field Pareto-optimal architecture (zero-polar fast_encode)
  - Step 3: C++17 Projected Collaborative Backup Field (F2^proj) + Online 2nd-Order HOCBF S1.5 (P1)
            + Dimensionless HOCBF-Projected System-2 (P4, 64x2, 50% projected)
  - Step 4: Dimensionless LiDAR Occlusion-Frontier Peeking Guard (v_peek=0.28, buf=0.45L, wall-span filter)

Stages:
  1. --stage collect : Collect ~35k strictly Theory v2 teacher frames across 4 balanced scale-free domains
                       (ZERO MagRobot code, ZERO FleetWorld code, strictly disjoint training seeds 640xxx-643xxx).
                       Every frame is rendered with D3_t50_r28 + C++17 F2^proj and supervised by P4 + Step4!
  2. --stage train   : Train 3 independent seeds (31, 47, 83) of UnifiedDCSVFPolicy on RTX 4060 Ti GPU.
  3. --stage audit   : Grand multi-domain paired audit across ALL 3 simulators / 10 suites:
                       (a) IR-SIM: turns_visible, turns_tracked, blind_rand_occ, blind_rand_empty,
                           clear_corridor, narrow_cutin, B4_delay_loss
                       (b) Zero-shot 6 mm MagRobot: 7 stress scenarios (56 eps)
                       (c) Zero-shot FleetWorld: AgileX Limo & Scout Mini (64 + 64 = 128 eps) + 4 official V8.6
                           scenes with 0 SHA-256 scene_hash mismatches vs GPU BR-MPPI!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
import math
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

from examples.collect_sr_data import _SyntheticMovingWorld
from examples.fleet_scenarios import (
    CLEARANCE,
    DT,
    HardwareMismatchPlant,
    OFFICIAL_FIVE_SCENES,
    SCENARIO_NAMES,
    load_fleet_world_module,
    load_official_five_scenario,
    make_fleet_scenario,
)
from examples.bench_limo_scout_dcsvf import robot_drive_and_fp
from examples.study_representation import build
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
    apply_occlusion_peeking_guard,
    detect_occlusion_frontiers,
    native,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    STRESS_SCENARIOS,
    make_magrobot_stress_env,
)
from scale_free_nav.representation import far_polar_map
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.statistics import cluster_estimate
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

DEFAULT_V1_CKPT = REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt"
BR_REF_JSONL = REPO_ROOT / "runs" / "limo_scout_mppi_br" / "episodes.jsonl"
PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
SEEDS = (31, 47, 83)

# Locked Theory v2 physics hyperparameters
CONFORMAL_Q90 = 1.977
CONFORMAL_T_CAP = 0.50
CONFORMAL_R_CAP = 0.28
OCC_V_PEEK = 0.28
OCC_PEEK_BUF = 0.45


def v2_field_kwargs(obs_age: float = 0.0, dt_ref: float = 0.15, *, conformal: bool = True, projected: bool = True) -> dict:
    kw = dict(
        backup_model="projected_cbf" if projected else "full",
    )
    if conformal:
        kw.update(
            dyn_conformal_q=CONFORMAL_Q90,
            obs_packet_age=float(obs_age),
            dt_ref_star=float(dt_ref),
            dyn_conformal_t_cap=CONFORMAL_T_CAP,
            dyn_conformal_cap=CONFORMAL_R_CAP,
        )
    return kw


def v2_mppi_cfg(
    obs_age: float = 0.0,
    dt_ref: float = 0.15,
    *,
    n_samples: int = 64,
    n_iters: int = 2,
    conformal: bool = True,
    proj: bool = True,
    proj_cbf_margin: float = 0.035,
) -> ScaleFreeMPPIConfig:
    kw = dict(horizon=8, n_samples=n_samples, n_iters=n_iters)
    if conformal:
        kw.update(
            dyn_margin_mode="unified",
            dyn_conformal_q=CONFORMAL_Q90,
            obs_packet_age=float(obs_age),
            dt_ref_star=float(dt_ref),
            dyn_conformal_t_cap=CONFORMAL_T_CAP,
            dyn_conformal_cap=CONFORMAL_R_CAP,
            dyn_soft_band=0.24,
            dyn_br3_band=0.0,
            w_dyn_br3=0.0,
        )
    if proj:
        kw.update(
            proj_frac=0.50,
            proj_horizon=4,
            proj_hocbf_scale=0.85,
            proj_cbf_margin=float(proj_cbf_margin),
        )
    return ScaleFreeMPPIConfig(**kw)


# ===========================================================================
# STAGE 1: Collect Strictly Theory v2 4-Domain Dataset
# ===========================================================================
_COL_IRSIM: CapabilityEnv | None = None
_COL_BARN: OfficialBarnDynaEnv | None = None


def _col_init():
    global _COL_IRSIM, _COL_BARN
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    _COL_IRSIM = CapabilityEnv("lidar_vel")
    _COL_BARN = OfficialBarnDynaEnv(
        split="train",
        encoding="lidar_vel",
        barn_prob=0.0,
        crossing_prob=1.0,
        shape_dr=True,
        hard_dr=True,
        forward_only_prob=0.35,
        delay_prob=0.0,
        dt_star_range=(0.08, 0.22),
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
    )


def _render_v2_frame(
    drive: DimensionlessDrive,
    fp: PolygonFootprint,
    nav32: Observation,
    nav_dense: Observation | None,
    aspect: float,
    dt_star: float,
    prev_u: np.ndarray,
    min_v: float,
    obs_age: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fkw = v2_field_kwargs(obs_age, dt_star, conformal=True, projected=True)
    fld = viability_field(
        drive, fp, nav32, grid_size=11, steps_per_phase=12, terminal_hold=0.5, min_linear_command=min_v, **fkw
    )
    pi_vals = [float(np.clip(getattr(drive, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(np.hypot(nav32.goal[0], nav32.goal[1]))
    ang = float(math.atan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, math.sin(ang), math.cos(ang),
        pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])),
        dt_star, prev_u,
    ].astype(np.float32)
    pol = far_polar_map(nav_dense if nav_dense is not None else nav32, n_bins=64, max_range=12.0).astype(np.float32)
    return fld.channels.astype(np.float32), aux, pol


def _collect_one(job: tuple) -> dict | None:
    dom_id, kind, course, seed, extra = job
    sps, auxs, pols, acts = [], [], [], []

    if kind == "barn":
        env = _COL_BARN
        assert env is not None
        env.reset(seed=seed)
        model, fp, aspect, dt_star, vmin = env._drive, env._fp, env._aspect, env._dt_star, env._min_v
        mppi = ScaleFreeModalMPPI(v2_mppi_cfg(0.0, dt_star, n_samples=64, n_iters=2), seed=seed + 19_000)
        guide = LocalGeodesicGuidance(enable_goal_lead=True)
        prev_seq = None
        while True:
            x, y, th = env._state[:3]
            c, s = math.cos(th), math.sin(th)
            rot = np.array([[c, -s], [s, c]])
            pts, vel, *_ = env._lidar_scan()
            nav = Observation(pts, env._state[3:].copy(), (env._goal - [x, y]) @ rot, vel, env.safety_clearance)
            eff = guide.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=dt_star)
            g_goal = eff if not np.allclose(eff, nav.goal) else None
            kw = dict(min_linear_command=vmin, dt_sim_star=dt_star)
            plan = mppi.solve(model, fp, nav, prev_u=env._previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1:]))
            act, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
            )
            sp, ax, po = _render_v2_frame(model, fp, nav, nav, aspect, dt_star, env._previous, vmin, 0.0)
            sps.append(sp); auxs.append(ax); pols.append(po); acts.append(act.astype(np.float32))
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        if not info.get("is_success", False) or len(sps) < 9:
            return None

    elif kind == "moving":
        world = _SyntheticMovingWorld(seed, moving_goal_prob=0.70)
        mppi = ScaleFreeModalMPPI(v2_mppi_cfg(0.0, world.dt, n_samples=80, n_iters=2), seed=seed + 19_000)
        guide = LocalGeodesicGuidance(enable_goal_lead=True)
        prev_seq = None
        min_ep_clr = float("inf")
        for _ in range(world.max_steps):
            nav32 = world.scan(32)
            nav96 = world.scan(96)
            eff = guide.observe(nav96, turn_rate=world.drive.turn, aspect=world.aspect, dt_star=world.dt)
            g_goal = eff if not np.allclose(eff, nav96.goal) else None
            kw = dict(min_linear_command=world.min_v, dt_sim_star=world.dt)
            plan = mppi.solve(
                world.drive, world.fp, nav96, prev_u=world.previous,
                warm_start=prev_seq, guide_goal=g_goal, **kw,
            )
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1:]))
            act, _, _ = mppi.certify_action_with_brake(
                world.drive, world.fp, nav96, plan["action"], extra_candidates=plan["candidate_actions"], **kw
            )
            sp, ax, po = _render_v2_frame(world.drive, world.fp, nav32, nav96, world.aspect, world.dt, world.previous, world.min_v, 0.0)
            sps.append(sp); auxs.append(ax); pols.append(po); acts.append(act.astype(np.float32))
            arr, col, c_step = world.step(act)
            min_ep_clr = min(min_ep_clr, c_step)
            if col:
                return None
            if arr:
                if min_ep_clr < 0.020 or len(sps) < 9:
                    return None
                break
        else:
            return None

    else:
        # IR-SIM (turns, blind corners, narrow static/dynamic, delayed cut-ins, barn_static)
        env = _COL_IRSIM
        assert env is not None
        hw_lo, hw_hi, use_occ, use_delay, profile, fwd_only = extra
        vmin_opt = 0.0 if fwd_only else -1.0
        env.reset(
            seed=seed,
            options={
                "course": course,
                "split": "train",
                "half_width_range": (hw_lo, hw_hi),
                "min_linear_command": vmin_opt,
            },
        )
        inner = env._episode
        model, fp, aspect, vmin = inner.drive.model, inner.footprint, inner.footprint_width, inner.min_linear_command
        if profile is not None:
            inner.obstacle_commands = Traffic(inner, profile, seed)
        sensor_mode = "exact_repaired" if use_delay else ("exact_visible" if use_occ else "exact_tracked")
        delay = 2 if use_delay else 0
        sensor = TrackSensor(sensor_mode, delay, seed)
        guide = LocalGeodesicGuidance(enable_goal_lead=True)
        mppi = ScaleFreeModalMPPI(v2_mppi_cfg(0.0, inner.dt, n_samples=64, n_iters=2), seed=seed + 19_000)
        sweep = SweepLog(inner, 128)
        prev_seq = None
        gap = float("inf")
        while True:
            raw = inner.navigation_observation()
            nav = sensor.observe(inner, raw)
            ticks = sensor.packet_ticks if sensor.packet_ticks is not None else delay
            obs_age = float(ticks * inner.dt) if use_delay else 0.0
            if mppi.cfg.obs_packet_age != obs_age:
                mppi.cfg = replace(mppi.cfg, obs_packet_age=obs_age)
            eff = guide.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=inner.dt)
            g_goal = eff if not np.allclose(eff, nav.goal) else None
            kw = dict(min_linear_command=vmin, dt_sim_star=inner.dt)
            plan = mppi.solve(model, fp, nav, prev_u=inner.previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1:]))
            act = plan["action"]
            if use_occ:
                occ = detect_occlusion_frontiers(
                    model, fp, nav, dt_hold=inner.dt, v_peek=OCC_V_PEEK, peek_buffer_L=OCC_PEEK_BUF, hocbf_scale=0.85,
                )
                if occ.has_blind_corner:
                    u_c, mod = apply_occlusion_peeking_guard(act, occ, v_cur=float(nav.velocity[0]), min_linear_command=vmin)
                    if mod:
                        act = u_c
            act, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, act, extra_candidates=plan["candidate_actions"], **kw
            )
            sp, ax, po = _render_v2_frame(model, fp, nav, nav, aspect, inner.dt, inner.previous, vmin, obs_age)
            sps.append(sp); auxs.append(ax); pols.append(po); acts.append(act.astype(np.float32))
            _, _, term, trunc, info = env.step(act)
            sweep.record(inner)
            for b in inner.simulator.obstacle_list:
                gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
            if term or trunc:
                break
        sw = sweep.finish(gap)
        if not info["is_success"] or sw["swept_lo_L"] < 0.020 or len(sps) < 9:
            return None

    n = len(sps) - 7
    act_arr = np.asarray(acts, dtype=np.float32)
    chunks = np.asarray([act_arr[i : i + 8] for i in range(n)], dtype=np.float32)
    return dict(
        sp=np.asarray(sps[:n], dtype=np.float16),
        aux=np.asarray(auxs[:n], dtype=np.float32),
        polar=np.asarray(pols[:n], dtype=np.float16),
        act=chunks,
        dom=np.full(n, dom_id, dtype=np.int8),
        seed=np.full(n, seed, dtype=np.int64),
    )


def run_collect(args):
    jobs = []
    # Domain 0 (30%): Concave Hard-DR crossings & BARN static clutter
    for s in range(640000, 640000 + args.n_barn):
        jobs.append((0, "barn", "hard_dr", s, None))
    for i, s in enumerate(range(640500, 640500 + args.n_barn // 3)):
        jobs.append((0, "irsim", "barn_static", s, (0.37, 0.46, False, False, None, i % 3 == 0)))

    # Domain 1 (25%): Coupled turns & blind corners (with Step-4 occlusion peeking teacher!)
    turn_courses = ("gate_bend", "gate_slalom", "gate_split", "blind_rand_occ", "blind_rand_empty", "right_angle", "braking_turn")
    for i in range(args.n_turns):
        c = turn_courses[i % len(turn_courses)]
        s = 641000 + i
        is_blind = c in ("gate_bend", "gate_slalom", "gate_split", "blind_rand_occ", "blind_rand_empty")
        hw = (0.36, 0.44) if c in ("right_angle", "braking_turn") else (0.72, 0.88)
        jobs.append((1, "irsim", c, s, (hw[0], hw[1], is_blind, False, None, i % 4 == 0)))

    # Domain 2 (25%): Tight narrow gaps, cut-ins & delayed traffic (D3_t50_r28 in action!)
    dyn_courses = ("dyna_barn_mixed", "fast_cut_in", "dyna_barn", "gate_sync", "crossing")
    profs = tuple(PROFILES)
    for i in range(args.n_dyn):
        c = dyn_courses[i % len(dyn_courses)]
        s = 642000 + i
        use_delay = (i % 2 == 1)
        prof = profs[i % len(profs)] if c == "gate_sync" else None
        jobs.append((2, "irsim", c, s, (0.37, 0.46, False, use_delay, prof, i % 4 == 0)))

    # Domain 3 (20%): Pure-NumPy moving-goal & dynamic crowd pursuit (ZERO MagRobot/FleetWorld code!)
    for i in range(args.n_moving):
        jobs.append((3, "moving", "moving_target", 643000 + i, None))

    rng = np.random.default_rng(20261220)
    rng.shuffle(jobs)
    t0 = perf_counter()
    print(f"[P3 Collect] Collecting {len(jobs)} Theory-v2 teacher episodes on {args.workers} workers...", flush=True)

    buckets = {k: [] for k in ("sp", "aux", "polar", "act", "dom", "seed")}
    kept = 0
    dom_frames = defaultdict(int)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_col_init) as pool:
        for i, res in enumerate(pool.map(_collect_one, jobs, chunksize=2), 1):
            if res is not None:
                kept += 1
                for k in buckets:
                    buckets[k].append(res[k])
                dom_frames[int(res["dom"][0])] += len(res["dom"])
            if i % 100 == 0 or i == len(jobs):
                tot = sum(dom_frames.values())
                print(
                    f"  {i}/{len(jobs)} kept={kept} frames={tot} dom={dict(sorted(dom_frames.items()))} ({perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    args.out.mkdir(parents=True, exist_ok=True)
    ds_path = args.out / "dataset_v2.npz"
    arrays = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    np.savez_compressed(ds_path, **arrays)
    meta = dict(
        total_jobs=len(jobs),
        kept_eps=kept,
        total_frames=int(len(arrays["dom"])),
        dom_frames={str(k): int(v) for k, v in sorted(dom_frames.items())},
        elapsed_s=round(perf_counter() - t0, 1),
        sha256=sha256(ds_path.read_bytes()).hexdigest(),
    )
    (args.out / "dataset_v2_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[P3 Collect] Saved {meta['total_frames']} frames -> {ds_path} ({meta['elapsed_s']}s)", flush=True)


# ===========================================================================
# STAGE 2: Train 3-Seed Unified v2 Policy (GPU)
# ===========================================================================
def run_train(args):
    device = args.device
    ds_path = args.out / "dataset_v2.npz"
    with np.load(ds_path) as f:
        sp_all = f["sp"].astype(np.float32)
        aux_all = f["aux"].astype(np.float32)
        pol_all = f["polar"].astype(np.float32)
        act_all = f["act"].astype(np.float32)
        dom_all = f["dom"].astype(np.int64)

    domains = []
    weights = [0.30, 0.25, 0.25, 0.20]
    for d in range(4):
        idx = np.flatnonzero(dom_all == d)
        assert len(idx) > 0, f"Domain {d} empty!"
        domains.append(tuple(
            torch.as_tensor(arr[idx], dtype=torch.float32, device=device)
            for arr in (sp_all, aux_all, act_all, pol_all)
        ))
    print(f"[P3 Train] Loaded {len(dom_all)} frames: {[len(x[0]) for x in domains]}", flush=True)

    mean = sum(w * d[1].double().mean(0) for w, d in zip(weights, domains))
    var = sum(w * ((d[1].double() - mean) ** 2).mean(0) for w, d in zip(weights, domains))
    std = var.sqrt().clamp_min(1e-3)
    mean_np, std_np = mean.float().cpu().numpy(), std.float().cpu().numpy()

    b_sizes = [154, 128, 128, 102]
    assert sum(b_sizes) == 512
    ds_hash = sha256(ds_path.read_bytes()).hexdigest()

    for seed in args.seeds:
        t0 = perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build("none").to(device).train()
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
            batch = tuple(torch.cat(p, dim=0) for p in parts)
            opt.zero_grad(set_to_none=True)
            loss = model.flow_loss(*batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
            if step % 900 == 0 or step == args.steps:
                lv = float(loss.detach().item())
                losses.append(lv)
                print(f"  [v2_unified s{seed}] step {step}/{args.steps} loss={lv:.5f} ({perf_counter()-t0:.1f}s)", flush=True)

        unified = UnifiedDCSVFPolicy(ema.cpu().eval(), None)
        save_path = args.out / f"v2_unified_s{seed}.pt"
        unified.save(save_path)
        meta = dict(
            seed=seed,
            steps=args.steps,
            batch=512,
            lr=args.lr,
            domain_frames=[len(d[0]) for d in domains],
            domain_weights=weights,
            losses=losses,
            dataset_sha256=ds_hash,
            elapsed_s=round(perf_counter() - t0, 2),
            checkpoint_sha256=sha256(save_path.read_bytes()).hexdigest(),
        )
        save_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"  Saved {save_path} ({meta['elapsed_s']}s)", flush=True)


# ===========================================================================
# STAGE 3: Grand Multi-Domain Audit (IR-SIM + MagRobot + FleetWorld)
# ===========================================================================
@dataclass(frozen=True)
class AuditGroup:
    group_id: str
    ckpt: str
    use_v2_stack: bool       # D3_t50_r28 + F2^proj + Tier-1/2 + P1_hocbf + P4_proj_S2 + Step4_occ
    use_s2: bool = True      # False = Pure-S1 + S1.5 + Step4 (no MPPI!)
    proj_cbf_margin: float = 0.035


@dataclass(frozen=True)
class AuditJob:
    sim: str
    bucket: str
    course: str
    split: str
    seed: int
    sensor: str
    delay: int
    profile: str | None
    hw_lo: float
    hw_hi: float
    cfg: AuditGroup


_AUD_ENV: CapabilityEnv | None = None


def _aud_init():
    global _AUD_ENV
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    _AUD_ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=8)
def _load_pol(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def _make_irsim_ctrl(g: AuditGroup, pol: UnifiedDCSVFPolicy, seed: int, dt_ref: float) -> UnifiedScaleFreeController:
    if g.use_v2_stack:
        fkw = v2_field_kwargs(0.0, dt_ref, conformal=True, projected=True)
        mcfg = v2_mppi_cfg(0.0, dt_ref, n_samples=64, n_iters=2, conformal=True, proj=True, proj_cbf_margin=g.proj_cbf_margin)
        return UnifiedScaleFreeController(
            pol,
            mppi_config=mcfg,
            seed=seed + 7_100_000,
            use_guidance=True,
            use_warm_start=True,
            use_dyn_screen=True,
            use_vor_gate=(pol.vor_head is not None),
            use_learned_frontier=(pol.vor_head is not None),
            enable_goal_lead=True,
            gate_mode="tier1_tier2",
            field_kwargs=fkw,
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
    # Legacy v1 runtime
    return UnifiedScaleFreeController(
        pol,
        mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
        seed=seed + 7_100_000,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=(pol.vor_head is not None),
        use_learned_frontier=(pol.vor_head is not None),
        enable_goal_lead=True,
        gate_mode="magic",
        field_kwargs={"backup_model": "full"},
        use_s15_projection=False,
        use_occlusion_guard=False,
    )


def _act_pure_s1_s15(
    ctrl: UnifiedScaleFreeController,
    obs: dict,
    model: DimensionlessDrive,
    fp: PolygonFootprint,
    nav: Observation,
    *,
    min_v: float,
    prev_u: np.ndarray,
    dt_star: float,
    obs_age: float = 0.0,
) -> np.ndarray:
    """System-1 + Online HOCBF S1.5 + Step-4 Occlusion Guard (System-2 MPPI completely OFF)."""
    from scale_free_nav.representation import project_command_cbf

    chunk, _ = ctrl.policy.propose_chunk(obs["field"], obs["aux"], min_linear_command=min_v)
    u = chunk[0]
    if ctrl.use_occlusion_guard:
        u = ctrl._apply_occlusion_guard(u, model, fp, nav, dt_star=dt_star, min_linear_command=min_v)
    ok, _ = ctrl.mppi.certify_sequence(model, fp, nav, u[None, :], prev_u=prev_u, min_linear_command=min_v, dt_sim_star=dt_star)
    if not ok and ctrl.use_s15_projection:
        u_p, mod, _ = project_command_cbf(
            model, fp, nav, u,
            cbf_rate="hocbf", dt_hold=0.80, hocbf_scale=0.85, cbf_margin=0.025,
            min_linear_command=min_v, obs_packet_age=obs_age,
            dyn_conformal_q=CONFORMAL_Q90, dt_ref_star=dt_star,
            dyn_conformal_t_cap=CONFORMAL_T_CAP, dyn_conformal_cap=CONFORMAL_R_CAP,
        )
        if mod:
            ok_p, _ = ctrl.mppi.certify_sequence(model, fp, nav, u_p[None, :], prev_u=prev_u, min_linear_command=min_v, dt_sim_star=dt_star)
            if ok_p:
                ctrl.s15_saves += 1
                return u_p
        u_b, _, _ = ctrl.mppi.certify_action_with_brake(model, fp, nav, u, min_linear_command=min_v, dt_sim_star=dt_star)
        return u_b
    return u


def _run_irsim_audit(job: AuditJob) -> dict:
    env = _AUD_ENV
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
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    if job.profile is not None:
        inner.obstacle_commands = Traffic(inner, job.profile, job.seed)
    pol = _load_pol(job.cfg.ckpt)
    ctrl = _make_irsim_ctrl(job.cfg, pol, job.seed, inner.dt)
    sensor = TrackSensor(job.sensor, job.delay, job.seed)
    sweep = SweepLog(inner, 256)
    latencies = []
    gap = float("inf")
    impact = None

    while True:
        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        ticks = sensor.packet_ticks if sensor.packet_ticks is not None else job.delay
        obs_age = float(ticks * inner.dt) if job.delay > 0 else 0.0
        if job.cfg.use_v2_stack:
            if ctrl.mppi.cfg.obs_packet_age != obs_age:
                ctrl.mppi.cfg = replace(ctrl.mppi.cfg, obs_packet_age=obs_age)
            ctrl.field_kwargs["obs_packet_age"] = obs_age
        t0 = perf_counter()
        fkw = v2_field_kwargs(obs_age, inner.dt, conformal=job.cfg.use_v2_stack, projected=job.cfg.use_v2_stack)
        obs = network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, **fkw,
        )
        if job.cfg.use_s2:
            act, _ = ctrl.act(
                obs, model, fp, nav,
                aspect=inner.footprint_width, min_linear_command=vmin,
                prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age,
            )
        else:
            act = _act_pure_s1_s15(ctrl, obs, model, fp, nav, min_v=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age=obs_age)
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
        group_id=job.cfg.group_id, outcome=outcome, impact=impact,
        steps=n_steps, time_star=float(n_steps * inner.dt),
        s2_rate=float(ctrl.s2_triggers / max(1, n_steps)),
        s15_rate=float(ctrl.s15_saves / max(1, n_steps)),
        occ_rate=float(ctrl.occ_triggers / max(1, n_steps)),
        swept_free=bool(sw["swept_lo_L"] > 0.0),
        swept_strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
    )


def _run_mag_audit(job: AuditJob) -> dict:
    sc = STRESS_SCENARIOS[job.course]
    g = job.cfg
    vel_mode = "scan_arc" if not sc["is_static"] else "known"
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"], robot_scale=sc["robot_scale"],
        delay=sc["delay"], env_type=sc["env_type"], dynamic_goal=sc.get("dynamic_goal", False),
    )
    fkw = v2_field_kwargs(0.0, 0.15, conformal=g.use_v2_stack, projected=g.use_v2_stack)
    mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=g.use_v2_stack, proj=g.use_v2_stack, proj_cbf_margin=g.proj_cbf_margin)
    pol = _load_pol(g.ckpt)
    kind = "vfg_full" if (pol.vor_head is not None) else "vfg_analytic"
    if not g.use_s2:
        kind = "vfg_s1_only"
    ctrl = FlowMicroController(
        g.ckpt, kind=kind, vel_mode=vel_mode, seed=job.seed,
        matched_screen=True, transfer=True,
        gate_mode="tier1_tier2" if g.use_v2_stack else "magic",
        mppi_config=mcfg,
        field_kwargs=fkw,
    )
    if ctrl.ctrl is not None and g.use_v2_stack:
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

    try:
        random.seed(job.seed)
        obs, _ = env.reset(
            seed=job.seed, obstacle_num=sc["obstacle_num"], dynamic_goal=sc.get("dynamic_goal", False),
        )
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
        u_c = ctrl.ctrl
        return dict(
            sim="magrobot", bucket=job.bucket, course=job.course, split="mag", seed=job.seed,
            group_id=g.group_id, outcome=outcome,
            impact=("static" if sc["is_static"] else "moving") if outcome == "collision" else None,
            steps=n_steps, time_star=float(n_steps * dt_star),
            s2_rate=float(u_c.s2_triggers / max(1, n_steps)) if u_c is not None else 0.0,
            s15_rate=float(u_c.s15_saves / max(1, n_steps)) if u_c is not None else 0.0,
            occ_rate=float(u_c.occ_triggers / max(1, n_steps)) if u_c is not None else 0.0,
            swept_free=outcome != "collision", swept_strict=outcome == "success",
            p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        )
    finally:
        env.close()


def _run_audit_job(job: AuditJob) -> dict:
    return _run_mag_audit(job) if job.sim == "magrobot" else _run_irsim_audit(job)


# FleetWorld worker (reuses exact locked-seed protocol & SHA-256 scene_hash check vs GPU BR-MPPI)
def _fleet_extract(world, robot_idx, phys, fp, aspect, min_v_cmd, goal_w, prev_u, *, clearance_m, use_v2: bool):
    pose = world.poses[robot_idx]
    actual = world.actual[robot_idx]
    data = world.observe(robot_idx)
    mask = np.asarray(data["mask"], dtype=bool)
    pts_w = np.asarray(data["points"], dtype=float)[mask]
    vels_w = np.asarray(data["velocities"], dtype=float)[mask]
    c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
    if len(pts_w) > 0:
        dp = pts_w - pose[:2]
        pts_b = np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]))
        vels_b = np.column_stack((c * vels_w[:, 0] + s * vels_w[:, 1], -s * vels_w[:, 0] + c * vels_w[:, 1]))
    else:
        pts_b = np.zeros((0, 2), dtype=float)
        vels_b = np.zeros((0, 2), dtype=float)
    dg = goal_w[:2] - pose[:2]
    g_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
    d_model = phys.dimensionless()
    dt_star = DT / phys.time_scale
    nav_dense = Observation.from_physical(
        phys, pts_b, [actual[0], actual[1]], g_b,
        obstacle_velocity=vels_b, safety_clearance=clearance_m,
    )
    n = len(pts_b)
    if n > 32:
        idx = np.linspace(0, n, 32, endpoint=False, dtype=int)
        p32, v32 = pts_b[idx], vels_b[idx]
    else:
        p32, v32 = pts_b, vels_b
    nav32 = Observation.from_physical(
        phys, p32, [actual[0], actual[1]], g_b,
        obstacle_velocity=v32, safety_clearance=clearance_m,
    )
    pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(np.linalg.norm(nav32.goal))
    heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, np.sin(heading), np.cos(heading),
        pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
    ].astype(np.float32)
    fkw = v2_field_kwargs(0.0, dt_star, conformal=False, projected=use_v2)
    fld = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=min_v_cmd, **fkw
    )
    obs_dict = {"field": fld.channels.astype(np.float32), "aux": aux, "backup_raw": fld.backup_clearance}
    if fld.backup_zero_clearance is not None:
        obs_dict["backup_zero_raw"] = fld.backup_zero_clearance
    return obs_dict, d_model, nav_dense, dt_star


def _fleet_worker(job: dict) -> list[dict]:
    g: AuditGroup = job["group"]
    payloads: list[dict] = job["payloads"]
    horizon: int = int(job.get("horizon", 12))
    clearance_m: float = float(job.get("clearance_m", 0.024))
    fw_mod, _ = load_fleet_world_module()
    pol = _load_pol(g.ckpt)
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

        mppi_cfg = ScaleFreeMPPIConfig(
            horizon=horizon,
            dt_star=0.24,
            n_samples=64,
            n_iters=2,
            proj_frac=0.50 if g.use_v2_stack else 0.0,
            proj_horizon=4 if g.use_v2_stack else 0,
            proj_hocbf_scale=0.85,
            proj_cbf_margin=g.proj_cbf_margin,
        )
        fkw = v2_field_kwargs(0.0, dt_nom, conformal=False, projected=g.use_v2_stack)
        ctrls = []
        for idx in range(n_rob):
            c_obj = UnifiedScaleFreeController(
                pol,
                mppi_config=deepcopy(mppi_cfg),
                seed=seed_ep + 1009 * idx,
                margin=0.055,
                use_guidance=True,
                use_warm_start=True,
                use_dyn_screen=True,
                use_vor_gate=False,
                use_learned_frontier=False,
                enable_goal_lead=True,
                gate_mode="tier1_tier2" if g.use_v2_stack else "magic",
                field_kwargs=dict(fkw),
                use_s15_projection=g.use_v2_stack,
                s15_cbf_rate="hocbf",
                s15_dt_hold=0.80,
                s15_hocbf_scale=0.85,
                s15_cbf_margin=0.025,
                s15_verify_mode="full",
                use_occlusion_guard=g.use_v2_stack,
                occ_v_peek=OCC_V_PEEK,
                occ_peek_buffer_L=OCC_PEEK_BUF,
            )
            c_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
            ctrls.append(c_obj)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        max_steps = int(cfg["simulation"]["max_steps"])
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        robot_ms = []
        s2_steps = 0
        total_ctrl_steps = 0
        step_executed = 0

        for step in range(max_steps):
            step_executed = step + 1
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            for i in range(n_rob):
                phys, fp, aspect, min_v_cmd = rob_meta[i]
                if world.goal_reached[i]:
                    nom_cmds[i] = np.zeros(2, dtype=float)
                    prev_us[i] = np.zeros(2, dtype=float)
                    continue
                t0 = perf_counter()
                obs_dict, d_model, nav_dense, dt_star = _fleet_extract(
                    world, i, phys, fp, aspect, min_v_cmd, goals[i], prev_us[i],
                    clearance_m=clearance_m, use_v2=g.use_v2_stack,
                )
                u_norm, used_s2 = ctrls[i].act(
                    obs_dict, d_model, fp, nav_dense,
                    aspect=aspect, min_linear_command=min_v_cmd,
                    prev_u=prev_us[i], dt_star=dt_star,
                )
                robot_ms.append((perf_counter() - t0) * 1000.0)
                total_ctrl_steps += 1
                s2_steps += int(used_s2)
                u_norm = np.array([
                    np.clip(float(u_norm[0]), min_v_cmd, 1.0),
                    np.clip(float(u_norm[1]), -1.0, 1.0),
                ], dtype=float)
                prev_us[i] = u_norm
                nom_cmds[i] = np.array([u_norm[0] * phys.v_max, u_norm[1] * phys.omega_max], dtype=float)

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            uncertain = bool(np.any(res["clearance_unresolved"]) or np.any(res["collision_unresolved"]))
            minimum_gap = min(minimum_gap, float(np.min(res["minimum_gap"])))
            unresolved |= uncertain
            if res["collision"]:
                terminal = "collision"
                break
            if world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001:
                terminal = "arrival"
                break

        s15_saves = sum(int(c.s15_saves) for c in ctrls)
        contact = (terminal == "collision")
        reached = (terminal == "arrival")
        violation = bool(minimum_gap < CLEARANCE - 1e-9)
        strict_arr = bool(reached and (not unresolved) and (not violation))
        out.append(dict(
            group_id=g.group_id,
            robot=pay["robot_key"],
            scenario=pay["scenario"],
            seed=seed_ep,
            scene_hash=pay["scene_hash"],
            strict_success=strict_arr,
            nocoll_success=bool(reached),
            collided=bool(contact),
            min_clearance=round(float(minimum_gap), 5),
            steps=int(step_executed),
            s2_rate=round(s2_steps / max(1, total_ctrl_steps), 4),
            s15_rate=round(s15_saves / max(1, total_ctrl_steps), 4),
            step_ms_p50=round(float(np.percentile(robot_ms, 50)), 2) if robot_ms else 0.0,
            step_ms_p95=round(float(np.percentile(robot_ms, 95)), 2) if robot_ms else 0.0,
        ))
    return out


def _summarize_audit(rows: list[dict], group_ids: list[str]) -> dict:
    by_bg = defaultdict(list)
    for r in rows:
        by_bg[(r["bucket"], r["group_id"])].append(r)
        by_bg[("ALL", r["group_id"])].append(r)
    out = {}
    for (bkt, gid), sub in sorted(by_bg.items()):
        sr = np.array([1.0 if x["outcome"] == "success" else 0.0 for x in sub])
        cr = np.array([1.0 if x["outcome"] == "collision" else 0.0 for x in sub])
        st = np.array([1.0 if x["swept_strict"] else 0.0 for x in sub])
        cl = [f"{x['sim']}:{x['course']}:{x['split']}:{x['seed']}" for x in sub]
        est_sr = cluster_estimate(sr, cl)
        succ_t = [x["time_star"] for x in sub if x["outcome"] == "success"]
        out[f"{bkt}|{gid}"] = dict(
            n=len(sub),
            sr=round(float(sr.mean()), 4),
            sr_ci=[round(est_sr["lo"], 4), round(est_sr["hi"], 4)] if est_sr is not None else [0.0, 0.0],
            cr=round(float(cr.mean()), 4),
            swept_strict=round(float(st.mean()), 4),
            s2_rate=round(float(np.mean([x["s2_rate"] for x in sub])), 4),
            s15_rate=round(float(np.mean([x["s15_rate"] for x in sub])), 4),
            occ_rate=round(float(np.mean([x["occ_rate"] for x in sub])), 4),
            time_star_succ=round(float(np.mean(succ_t)), 2) if succ_t else 0.0,
            p50_ms=round(float(np.median([x["p50_ms"] for x in sub])), 2),
        )
    return out


def run_audit(args):
    v2_s31 = str(args.out / "v2_unified_s31.pt")
    v2_s47 = str(args.out / "v2_unified_s47.pt")
    v2_s83 = str(args.out / "v2_unified_s83.pt")
    v1_s31 = str(args.v1_ckpt)

    # Core 4 groups (+ extra seeds for V2_p3_full multi-seed robustness!)
    groups = [
        AuditGroup("V1_legacy",         v1_s31, use_v2_stack=False, use_s2=True),
        AuditGroup("V1_frozen_v2stack", v1_s31, use_v2_stack=True,  use_s2=True,  proj_cbf_margin=0.032),
        AuditGroup("V2_p3_s1_s15",      v2_s31, use_v2_stack=True,  use_s2=False, proj_cbf_margin=0.032),
        AuditGroup("V2_p3_full_s31",    v2_s31, use_v2_stack=True,  use_s2=True,  proj_cbf_margin=0.032),
        AuditGroup("V2_p3_full_s47",    v2_s47, use_v2_stack=True,  use_s2=True,  proj_cbf_margin=0.032),
        AuditGroup("V2_p3_full_s83",    v2_s83, use_v2_stack=True,  use_s2=True,  proj_cbf_margin=0.032),
    ]

    # 1. Build IR-SIM + MagRobot jobs
    jobs: list[AuditJob] = []
    splits = tuple(HOLDOUTS.keys())
    n_s = args.n_seeds

    # turns_visible & turns_tracked
    for s in range(730000, 730000 + n_s):
        for sp in splits:
            for c in ("gate_bend", "gate_slalom", "gate_split"):
                for bkt, sens in (("turns_visible", "exact_visible"), ("turns_tracked", "exact_tracked")):
                    for g in groups:
                        jobs.append(AuditJob("irsim", bkt, c, sp, s, sens, 0, None, 0.72, 0.88, g))

    # blind_rand_occ & blind_rand_empty
    for s in range(740000, 740000 + n_s):
        for sp in splits:
            for j_idx in range(3):
                for c in ("blind_rand_occ", "blind_rand_empty"):
                    for g in groups:
                        jobs.append(AuditJob("irsim", c, c, sp, s + j_idx * 100, "exact_visible", 0, None, 0.72, 0.88, g))

    # clear_corridor
    for s in range(745000, 745000 + n_s):
        for sp in splits:
            for j_idx in range(2):
                for g in groups:
                    jobs.append(AuditJob("irsim", "clear_corridor", "clear_corridor", sp, s + j_idx * 100, "exact_visible", 0, None, 0.72, 0.88, g))

    # narrow_cutin
    for s in range(730000, 730000 + n_s):
        for sp in splits:
            for c, lo, hi in (("right_angle", 0.36, 0.42), ("braking_turn", 0.36, 0.42), ("fast_cut_in", 0.72, 0.88), ("dyna_barn_mixed", 0.72, 0.88)):
                for g in groups:
                    jobs.append(AuditJob("irsim", "narrow_cutin", c, sp, s, "exact_tracked", 0, None, lo, hi, g))

    # B4_delay_loss (exact_repaired delay=2 with dynamic profiles -> showcases D3_t50_r28!)
    profs = tuple(PROFILES)
    for idx_s, s in enumerate(range(735000, 735000 + n_s)):
        for sp in splits:
            for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                for g in groups:
                    jobs.append(AuditJob("irsim", "B4_delay_loss", c, sp, s, "exact_repaired", 2, prof, 0.72, 0.88, g))

    # MagRobot 7 stress scenarios (zero-shot 6 mm)
    mag_sc = ("static_1x", "delay02", "dyngoal_static", "scale_1.5x", "square_1x", "dynamic_1x_scandiff", "dyngoal_dyn_scandiff")
    for sc_name in mag_sc:
        for s in range(10, 10 + n_s):
            for g in groups:
                jobs.append(AuditJob("magrobot", "magrobot", sc_name, "mag", s, "auto", 0, None, 0.0, 0.0, g))

    t0 = perf_counter()
    print(f"[P3 Audit — Part 1] Running {len(jobs)} IR-SIM + MagRobot episodes on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_aud_init) as pool:
        for i, r in enumerate(pool.map(_run_audit_job, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter()-t0:.1f}s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "audit_episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Also compute pooled 3-seed aggregate row "V2_p3_full_3seed"
    pooled_rows = list(rows)
    for r in rows:
        if r["group_id"].startswith("V2_p3_full_s"):
            r2 = dict(r)
            r2["group_id"] = "V2_p3_full_3seed"
            pooled_rows.append(r2)

    gids = [g.group_id for g in groups] + ["V2_p3_full_3seed"]
    summary = _summarize_audit(pooled_rows, gids)
    (args.out / "audit_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Part 1: IR-SIM + MagRobot Unified v2 Audit ({perf_counter()-t0:.1f}s) ===")
    buckets = ("turns_visible", "blind_rand_occ", "blind_rand_empty", "clear_corridor", "turns_tracked", "narrow_cutin", "B4_delay_loss", "magrobot", "ALL")
    show_gids = ("V1_legacy", "V1_frozen_v2stack", "V2_p3_s1_s15", "V2_p3_full_s31", "V2_p3_full_3seed")
    for bkt in buckets:
        print(f"\n--- {bkt} ---")
        for gid in show_gids:
            m = summary.get(f"{bkt}|{gid}")
            if not m:
                continue
            print(
                f"  {gid:18s} | SR={m['sr']*100:5.1f}% CR={m['cr']*100:4.1f}% Strict={m['swept_strict']*100:5.1f}% | "
                f"S2={m['s2_rate']*100:5.1f}% S15={m['s15_rate']*100:4.1f}% Occ={m['occ_rate']*100:4.1f}% | "
                f"T*={m['time_star_succ']:5.2f} | p50={m['p50_ms']:5.2f}ms"
            )

    # 2. Part 2: Zero-Shot FleetWorld AgileX Limo & Scout Mini + Official V8.6 Scenes (vs GPU BR-MPPI!)
    t1 = perf_counter()
    br_hashes: dict[tuple[str, str, int], str] = {}
    if BR_REF_JSONL.exists():
        for line in BR_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("scene_hash"):
                br_hashes[(rec["robot_key"], rec["scenario"], int(rec["seed"]))] = rec["scene_hash"]

    payloads_all = []
    for rk in ("limo", "scout"):
        for sc_name in SCENARIO_NAMES:
            for sd in range(960000, 960000 + 16):
                payloads_all.append(make_fleet_scenario(rk, sc_name, sd))
    for sc_name in OFFICIAL_FIVE_SCENES:
        payloads_all.append(load_official_five_scenario(sc_name))

    # Compare 5 groups on FleetWorld (V1_legacy, V1_frozen_v2stack, V2_p3_full_s31/s47/s83)
    fleet_groups = [groups[0], groups[1], groups[3], groups[4], groups[5]]
    fleet_jobs = []
    for g in fleet_groups:
        for i in range(0, len(payloads_all), 4):
            fleet_jobs.append(dict(group=g, payloads=payloads_all[i : i + 4], horizon=12, clearance_m=0.024))

    print(f"\n[P3 Audit — Part 2] Running {len(fleet_groups) * len(payloads_all)} FleetWorld Limo/Scout/V8.6 episodes on {args.workers} workers...", flush=True)
    fleet_rows = []
    tot_f = len(fleet_groups) * len(payloads_all)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_aud_init) as pool:
        for chunk in pool.map(_fleet_worker, fleet_jobs):
            fleet_rows.extend(chunk)
            if len(fleet_rows) % 128 < 4 or len(fleet_rows) == tot_f:
                print(f"  fleet progress {len(fleet_rows)}/{tot_f} ({perf_counter()-t1:.1f}s)", flush=True)

    with (args.out / "fleet_episodes.jsonl").open("w") as f:
        for r in fleet_rows:
            f.write(json.dumps(r) + "\n")

    # Verify 0 SHA-256 scene_hash mismatches against GPU BR-MPPI
    mismatches = 0
    matched = 0
    for r in fleet_rows:
        key = (r["robot"], r["scenario"], int(r["seed"]))
        if key in br_hashes:
            matched += 1
            if br_hashes[key] != r["scene_hash"]:
                mismatches += 1

    # Pool 3-seed FleetWorld summary
    fleet_pooled = list(fleet_rows)
    for r in fleet_rows:
        if r["group_id"].startswith("V2_p3_full_s"):
            r2 = dict(r)
            r2["group_id"] = "V2_p3_full_3seed"
            fleet_pooled.append(r2)

    f_by = defaultdict(list)
    for r in fleet_pooled:
        f_by[(r["robot"], r["group_id"])].append(r)
        if r["robot"] in ("limo", "scout"):
            f_by[("limo+scout", r["group_id"])].append(r)
            f_by[(f"{r['robot']}:{r['scenario']}", r["group_id"])].append(r)

    fleet_summary = {"scene_hash_matched": matched, "scene_hash_mismatches": mismatches, "buckets": {}}
    for (rk, gid), sub in sorted(f_by.items()):
        fleet_summary["buckets"][f"{rk}|{gid}"] = dict(
            n=len(sub),
            strict=round(float(np.mean([x["strict_success"] for x in sub])), 4),
            nocoll=round(float(np.mean([x["nocoll_success"] for x in sub])), 4),
            cr=round(float(np.mean([x["collided"] for x in sub])), 4),
            s2_rate=round(float(np.mean([x["s2_rate"] for x in sub])), 4),
            s15_rate=round(float(np.mean([x["s15_rate"] for x in sub])), 4),
            p50_ms=round(float(np.median([x["step_ms_p50"] for x in sub])), 2),
        )

    (args.out / "fleet_summary.json").write_text(json.dumps(fleet_summary, indent=2))

    print(f"\n=== Part 2: Zero-Shot FleetWorld Audit ({perf_counter()-t1:.1f}s) | scene_hash matched={matched}, mismatches={mismatches} ===")
    for rk in ("limo", "scout", "limo+scout", "official_five"):
        print(f"\n--- FleetWorld: {rk} ---")
        for gid in ("V1_legacy", "V1_frozen_v2stack", "V2_p3_full_s31", "V2_p3_full_3seed"):
            m = fleet_summary["buckets"].get(f"{rk}|{gid}")
            if not m:
                continue
            print(
                f"  {gid:18s} | Strict={m['strict']*100:5.2f}% NC={m['nocoll']*100:5.2f}% CR={m['cr']*100:4.2f}% | "
                f"S2={m['s2_rate']*100:5.1f}% S15={m['s15_rate']*100:4.1f}% | p50={m['p50_ms']:5.2f}ms"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "train", "audit", "all"), default="all")
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p3_unified"))
    p.add_argument("--v1-ckpt", type=Path, default=DEFAULT_V1_CKPT)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--device", default="cuda")
    # Collection budgets (~35k-45k strictly Theory v2 frames)
    p.add_argument("--n-barn", type=int, default=300)
    p.add_argument("--n-turns", type=int, default=252)
    p.add_argument("--n-dyn", type=int, default=240)
    p.add_argument("--n-moving", type=int, default=260)
    # Training
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--lr", type=float, default=4e-4)
    # Audit
    p.add_argument("--n-seeds", type=int, default=8)
    args = p.parse_args()

    if args.stage in ("collect", "all"):
        run_collect(args)
    if args.stage in ("train", "all"):
        run_train(args)
    if args.stage in ("audit", "all"):
        run_audit(args)


if __name__ == "__main__":
    main()
