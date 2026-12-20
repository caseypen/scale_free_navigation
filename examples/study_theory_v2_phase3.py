"""Phase 3: End-to-End Matched-Capacity Retraining Ablations for Theory v2.

Covers BOTH retraining plans from reports/theory_v2/code_modification_and_ablation_plan.md
using 100% identical, shared teacher frames (rendered simultaneously at N in {7,11,15,21},
5 channels, and gridless continuous V1 point_features):

  Plan 2 Stage B (Resolution Ablation, matched parameter count via AdaptiveAvgPool2d):
    - R-V1   : gridless continuous V1 point_features (PointNet, ~190K spatial params)
    - R7     : 4 x 7  x 7  action field
    - R11_D3 : 4 x 11 x 11 action field (also serves as Plan 1 D3 4ch)
    - R15    : 4 x 15 x 15 action field
    - R21    : 4 x 21 x 21 action field

  Plan 1 D3 vs D4 (4ch vs 5ch Static/Dynamic Decoupling under locked D3_t50_r28 conformal tube):
    - R11_D3 (4ch) vs D4_11 (5ch) at 11 x 11
    - R15    (4ch) vs D4_15 (5ch) at 15 x 15

Evaluates BOTH Pure-S1 (System-2 OFF) and Dual-System (Tier-1 + Tier-2 Lipschitz Gate + MPPI)
on 5 unseen stress suites:
  - S1_narrow_gap   : tight static corridors half_width=(0.35, 0.39) across HOLDOUTS
  - S2_high_turn    : high Pi_turn in [2.5, 3.6] + narrow corridors
  - S3_nonconvex_TF : zero-shot held-out non-convex T-shape & F-shape footprints + high Pi_turn
  - S4_mixed_narrow : dyna_barn_mixed, gate_bend, gate_slalom, gate_split + zero-shot MagRobot dynamic_1x_scandiff
  - S5_delay_cutin  : fast_cut_in, dyna_barn, gate_sync (5 traffic profiles) under exact_repaired delay=2 (a* > 0)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
from shapely.geometry import box
import torch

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
    native,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import (
    MAX_ANGULAR_VELOCITY,
    MAX_VELOCITY,
    STRESS_SCENARIOS,
    extract_scan,
    local_estimator,
    make_magrobot_stress_env,
    normalize_action,
)
from scale_free_nav.dynamics import DriveParameters
from scale_free_nav.representation import far_polar_map, point_features
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.field_policy import accepts_certified
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.statistics import cluster_estimate
from scale_free_nav.study.traffic import PROFILES, Traffic


# Locked conformal tube from Phase 2 sweep (best all-around B1-B4 Pareto point)
CONFORMAL_Q90 = 1.977
CONFORMAL_T_CAP = 0.50
CONFORMAL_R_CAP = 0.28
GRIDS = (7, 11, 15, 21)
MAX_V1_PTS = 64
SEEDS = (31, 47, 83)

MODEL_SPECS = {
    "R-V1":   dict(encoding="v1_points", field_channels=4, grid_size=11, adaptive_pool=False),
    "R7":     dict(encoding="v2",        field_channels=4, grid_size=7,  adaptive_pool=True),
    "R11_D3": dict(encoding="v2",        field_channels=4, grid_size=11, adaptive_pool=True),
    "R15":    dict(encoding="v2",        field_channels=4, grid_size=15, adaptive_pool=True),
    "R21":    dict(encoding="v2",        field_channels=4, grid_size=21, adaptive_pool=True),
    "D4_11":  dict(encoding="v2",        field_channels=5, grid_size=11, adaptive_pool=True),
    "D4_15":  dict(encoding="v2",        field_channels=5, grid_size=15, adaptive_pool=True),
}


def make_nonconvex_tf(kind: str) -> tuple[PolygonFootprint, float, str]:
    """Strictly held-out non-convex T-shape and F-shape footprints (length = 1.0)."""
    if kind == "t_shape":
        stem = box(-0.50, -0.14, 0.24, 0.14)
        bar = box(0.20, -0.36, 0.50, 0.36)
        return PolygonFootprint(stem, bar), 0.72, "t_shape"
    if kind == "f_shape":
        spine = box(-0.50, -0.32, 0.50, -0.06)
        top_arm = box(0.20, -0.08, 0.50, 0.36)
        mid_arm = box(-0.14, -0.08, 0.10, 0.26)
        return PolygonFootprint(spine, top_arm, mid_arm), 0.68, "f_shape"
    raise ValueError(kind)


def make_v1_tensor(drive: DimensionlessDrive, fp: PolygonFootprint, nav: Observation) -> np.ndarray:
    """Fixed-shape (64, 10) continuous V1 point_features + validity mask (nearest 64 points)."""
    out = np.zeros((MAX_V1_PTS, 10), dtype=np.float32)
    if len(nav.points) == 0:
        return out
    feats = point_features(drive, fp, nav)
    m = len(feats)
    if m > MAX_V1_PTS:
        order = np.argsort(np.sum(nav.points ** 2, axis=-1))[:MAX_V1_PTS]
        feats = feats[order]
        m = MAX_V1_PTS
    out[:m, :9] = np.clip(feats, -10.0, 10.0).astype(np.float32)
    out[:m, 9] = 1.0
    return out


def make_mppi_cfg(obs_age: float, dt_ref: float, *, n_samples: int = 64, n_iters: int = 2) -> ScaleFreeMPPIConfig:
    return ScaleFreeMPPIConfig(
        horizon=8,
        n_samples=n_samples,
        n_iters=n_iters,
        dyn_margin_mode="unified",
        dyn_conformal_q=CONFORMAL_Q90,
        obs_packet_age=obs_age,
        dt_ref_star=dt_ref,
        dyn_conformal_t_cap=CONFORMAL_T_CAP,
        dyn_conformal_cap=CONFORMAL_R_CAP,
        dyn_soft_band=0.24,
        dyn_br3_band=0.0,
        w_dyn_br3=0.0,
    )


def _conformal_fkw(obs_age: float, dt_ref: float, *, split: bool = True) -> dict:
    return dict(
        steps_per_phase=12,
        terminal_hold=0.5,
        dyn_conformal_q=CONFORMAL_Q90,
        obs_packet_age=obs_age,
        dt_ref_star=dt_ref,
        dyn_conformal_t_cap=CONFORMAL_T_CAP,
        dyn_conformal_cap=CONFORMAL_R_CAP,
        split_static_dynamic=split,
    )


# ---------------------------------------------------------------------------
# Stage 1: Single-Pass Shared Collection (IR-SIM + BARN/Concave)
# ---------------------------------------------------------------------------
_IRSIM_ENV: CapabilityEnv | None = None
_BARN_ENV: OfficialBarnDynaEnv | None = None


def _collect_worker_init():
    global _IRSIM_ENV, _BARN_ENV
    torch.set_num_threads(1)
    native.configure("compiled")
    _IRSIM_ENV = CapabilityEnv("lidar_vel")
    _BARN_ENV = OfficialBarnDynaEnv(
        split="train",
        encoding="lidar_vel",
        barn_prob=0.0,
        crossing_prob=1.0,
        shape_dr=True,
        hard_dr=True,
        forward_only_prob=0.20,
        delay_prob=0.0,
        dt_star_range=(0.08, 0.22),
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
    )


def _sample_train_cap(seed: int, high_turn: bool = False) -> Capability:
    rng = np.random.default_rng(seed + 44_000_000)
    vals = {k: float(rng.uniform(*v)) for k, v in UNIVERSAL_RANGES.items()}
    if high_turn:
        vals["turn"] = float(rng.uniform(2.0, 3.6))
    vals["aspect"] = float(rng.uniform(0.30, 0.60))
    return Capability(**vals)


def _render_frame(
    drive: DimensionlessDrive,
    fp: PolygonFootprint,
    nav: Observation,
    aspect: float,
    dt_star: float,
    prev_u: np.ndarray,
    min_v: float,
    obs_age: float,
) -> dict:
    fkw = _conformal_fkw(obs_age, dt_star, split=True)
    sps = {}
    for n in GRIDS:
        fld = viability_field(drive, fp, nav, grid_size=n, min_linear_command=min_v, **fkw)
        sps[n] = fld.channels.astype(np.float16)
    dist = float(np.linalg.norm(nav.goal))
    ang = float(np.arctan2(nav.goal[1], nav.goal[0]))
    aux = np.r_[
        nav.velocity, dist, np.sin(ang), np.cos(ang),
        drive.turn, drive.acceleration, drive.braking, drive.angular_acceleration,
        drive.linear_lag, drive.angular_lag, aspect, dt_star, prev_u,
    ].astype(np.float32)
    return dict(
        sp7=sps[7],
        sp11=sps[11],
        sp15=sps[15],
        sp21=sps[21],
        v1=make_v1_tensor(drive, fp, nav).astype(np.float16),
        aux=aux,
        polar=far_polar_map(nav).astype(np.float16),
    )


def _collect_one_episode(job: tuple) -> dict | None:
    dom_id, kind, course, seed, extra = job
    if kind == "irsim":
        env = _IRSIM_ENV
        assert env is not None
        hw_lo, hw_hi, high_turn, profile, use_delay = extra
        cap = _sample_train_cap(seed, high_turn=high_turn) if high_turn else None
        env.reset(
            seed=seed,
            options={
                "course": course,
                "split": "train",
                "capability": cap,
                "half_width_range": (hw_lo, hw_hi),
                "min_linear_command": -1.0,
            },
        )
        inner = env._episode
        model = inner.drive.model
        fp = inner.footprint
        aspect = inner.footprint_width
        vmin = inner.min_linear_command
        traffic = None
        if profile is not None:
            traffic = Traffic(inner, profile, seed)
            inner.obstacle_commands = traffic
        sensor_mode = "exact_repaired" if use_delay else "exact_tracked"
        delay = 2 if use_delay else 0
        sensor = TrackSensor(sensor_mode, delay, seed)
        guidance = LocalGeodesicGuidance(enable_goal_lead=True)
        mppi = ScaleFreeModalMPPI(make_mppi_cfg(0.0, inner.dt, n_samples=80, n_iters=2), seed=seed + 19_000)
        sweep = SweepLog(inner, 128)
        prev_seq = None
        frames = []
        acts = []
        gap = float("inf")
        while True:
            raw = inner.navigation_observation()
            nav = sensor.observe(inner, raw)
            ticks = sensor.packet_ticks if sensor.packet_ticks is not None else delay
            obs_age = float(ticks * inner.dt) if use_delay else 0.0
            if mppi.cfg.obs_packet_age != obs_age:
                mppi.cfg = replace(mppi.cfg, obs_packet_age=obs_age)
            guidance.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=inner.dt)
            gres = guidance.query()
            g_goal = gres.guide_goal if gres.occluded else None

            kw = dict(min_linear_command=vmin, dt_sim_star=inner.dt)
            plan = mppi.solve(model, fp, nav, prev_u=inner.previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
            act, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
            )
            frames.append(_render_frame(model, fp, nav, aspect, inner.dt, inner.previous, vmin, obs_age))
            acts.append(act.astype(np.float32))
            _, _, term, trunc, info = env.step(act)
            sweep.record(inner)
            for b in inner.simulator.obstacle_list:
                gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
            if term or trunc:
                break
        sw = sweep.finish(gap)
        if not info["is_success"] or sw["swept_lo_L"] < 0.020 or len(frames) < 9:
            return None
    else:
        # BARN / DynaBARN / Crossing with concave shape_dr=True
        env = _BARN_ENV
        assert env is not None
        env.reset(seed=seed)
        model = env._drive
        fp = env._fp
        aspect = env._aspect
        dt_star = env._dt_star
        vmin = env._min_v
        mppi = ScaleFreeModalMPPI(make_mppi_cfg(0.0, dt_star, n_samples=80, n_iters=2), seed=seed + 19_000)
        guidance = LocalGeodesicGuidance(enable_goal_lead=True)
        prev_seq = None
        frames = []
        acts = []
        while True:
            x, y, theta = env._state[:3]
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s], [s, c]])
            pts, vel, *_ = env._lidar_scan()
            nav = Observation(pts, env._state[3:].copy(), (env._goal - [x, y]) @ rot, vel, env.safety_clearance)
            guidance.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=dt_star)
            gres = guidance.query()
            g_goal = gres.guide_goal if gres.occluded else None
            kw = dict(min_linear_command=vmin, dt_sim_star=dt_star)
            plan = mppi.solve(model, fp, nav, prev_u=env._previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
            prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
            act, _, _ = mppi.certify_action_with_brake(
                model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
            )
            frames.append(_render_frame(model, fp, nav, aspect, dt_star, env._previous, vmin, 0.0))
            acts.append(act.astype(np.float32))
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        if not info.get("is_success", False) or len(frames) < 9:
            return None

    n = len(frames) - 7
    act_arr = np.asarray(acts, dtype=np.float32)
    chunks = np.asarray([act_arr[i : i + 8] for i in range(n)], dtype=np.float32)
    return dict(
        sp7=np.asarray([f["sp7"] for f in frames[:n]], dtype=np.float16),
        sp11=np.asarray([f["sp11"] for f in frames[:n]], dtype=np.float16),
        sp15=np.asarray([f["sp15"] for f in frames[:n]], dtype=np.float16),
        sp21=np.asarray([f["sp21"] for f in frames[:n]], dtype=np.float16),
        v1=np.asarray([f["v1"] for f in frames[:n]], dtype=np.float16),
        aux=np.asarray([f["aux"] for f in frames[:n]], dtype=np.float32),
        polar=np.asarray([f["polar"] for f in frames[:n]], dtype=np.float16),
        act=chunks,
        dom=np.full(n, dom_id, dtype=np.int8),
        seed=np.full(n, seed, dtype=np.int64),
    )


def run_collect(args):
    jobs = []
    # Domain 0: Narrow static & high-turn (180 episodes)
    for i in range(args.n_per_domain):
        s = 640000 + i
        c = ("right_angle", "braking_turn", "barn_static")[i % 3]
        ht = (i % 2 == 1) and c != "barn_static"
        hw = (0.35, 0.42) if c != "barn_static" else (0.39, 0.46)
        jobs.append((0, "irsim", c, s, (hw[0], hw[1], ht, None, False)))
    # Domain 1: Dynamic cut-ins + 5 traffic profiles + delay (180 episodes)
    for i in range(args.n_per_domain):
        s = 642000 + i
        if i % 3 == 0:
            c = ("fast_cut_in", "dyna_barn", "crossing")[(i // 3) % 3]
            jobs.append((1, "irsim", c, s, (0.39, 0.46, False, None, i % 6 == 0)))
        else:
            prof = PROFILES[i % len(PROFILES)]
            jobs.append((1, "irsim", "gate_sync", s, (0.39, 0.46, False, prof, i % 2 == 0)))
    # Domain 2: Mixed static+dynamic narrow corridors (180 episodes)
    for i in range(args.n_per_domain):
        s = 644000 + i
        c = ("dyna_barn_mixed", "gate_bend", "gate_slalom", "gate_split")[i % 4]
        jobs.append((2, "irsim", c, s, (0.39, 0.46, False, None, i % 4 == 0)))
    # Domain 3: BARN / DynaBARN / Crossing with concave shape_dr (180 episodes)
    for i in range(args.n_per_domain):
        s = 646000 + i
        jobs.append((3, "barn", "barn_dr", s, None))

    t0 = perf_counter()
    print(f"=== [Collect] Running {len(jobs)} guided D3_t50_r28 expert episodes on {args.workers} workers ===", flush=True)
    buckets = defaultdict(list)
    kept_per_dom = defaultdict(int)
    with ProcessPoolExecutor(args.workers, initializer=_collect_worker_init) as pool:
        for i, res in enumerate(pool.map(_collect_one_episode, jobs, chunksize=4), 1):
            if res is not None:
                d_id = int(res["dom"][0])
                kept_per_dom[d_id] += 1
                for k, v in res.items():
                    buckets[k].append(v)
            if i % 60 == 0 or i == len(jobs):
                tot_f = sum(len(x) for x in buckets["act"])
                print(
                    f"  {i}/{len(jobs)} kept={dict(sorted(kept_per_dom.items()))} "
                    f"frames={tot_f} ({perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    args.data_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.data_dir / "shared_multires_5ch.npz"
    arrays = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    np.savez(out_npz, **arrays)
    dom_counts = {int(d): int(np.sum(arrays["dom"] == d)) for d in range(4)}
    meta = dict(
        total_attempted=len(jobs),
        kept_per_domain=dict(sorted(kept_per_dom.items())),
        frames_per_domain=dom_counts,
        total_frames=int(len(arrays["act"])),
        conformal=dict(q90=CONFORMAL_Q90, t_cap=CONFORMAL_T_CAP, r_cap=CONFORMAL_R_CAP),
        elapsed_s=round(perf_counter() - t0, 1),
    )
    (args.data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {out_npz} ({meta['total_frames']} frames, {meta['elapsed_s']}s)")
    print(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------
# Stage 2: Matched-Capacity GPU Training (All 7 Models x 3 Seeds)
# ---------------------------------------------------------------------------
def build_model(name: str) -> DCSVFFlowPolicy:
    spec = MODEL_SPECS[name]
    return DCSVFFlowPolicy(
        encoding=spec["encoding"],
        horizon=8,
        cond_dim=192,
        hidden_dim=256,
        n_blocks=4,
        field_channels=spec["field_channels"],
        grid_size=spec["grid_size"],
        adaptive_pool=spec["adaptive_pool"],
        use_film=True,
        policy_type="unimodal_bc",
        use_far_polar=True,
    )


def run_train(args):
    device = args.device
    npz_path = args.data_dir / "shared_multires_5ch.npz"
    print(f"=== [Train] Loading shared dataset {npz_path} onto {device} ===", flush=True)
    with np.load(npz_path) as f:
        aux_np = f["aux"].astype(np.float32)
        act_np = f["act"].astype(np.float32)
        pol_np = f["polar"].astype(np.float32)
        dom_np = f["dom"]
        sp_map = {
            7: f["sp7"],
            11: f["sp11"],
            15: f["sp15"],
            21: f["sp21"],
        }
        v1_np = f["v1"]

    dom_indices = [np.flatnonzero(dom_np == d) for d in range(4)]
    # Equal 25% balance across the 4 domains (128 * 4 = 512)
    b_per_dom = args.batch // 4
    mean = sum(0.25 * aux_np[idx].astype(np.float64).mean(0) for idx in dom_indices)
    var = sum(0.25 * ((aux_np[idx].astype(np.float64) - mean) ** 2).mean(0) for idx in dom_indices)
    std = np.sqrt(var).clip(min=1e-3).astype(np.float32)
    mean = mean.astype(np.float32)

    aux_t = torch.as_tensor(aux_np, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_np, dtype=torch.float32, device=device)
    pol_t = torch.as_tensor(pol_np, dtype=torch.float32, device=device)
    dom_idx_t = [torch.as_tensor(idx, dtype=torch.long, device=device) for idx in dom_indices]

    ckpt_dir = args.out / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models_to_train = args.models if args.models else list(MODEL_SPECS.keys())
    train_summary = {}

    for name in models_to_train:
        spec = MODEL_SPECS[name]
        if spec["encoding"] == "v1_points":
            sp_t = torch.as_tensor(v1_np, dtype=torch.float32, device=device)
        else:
            c = spec["field_channels"]
            sp_t = torch.as_tensor(sp_map[spec["grid_size"]][:, :c], dtype=torch.float32, device=device)

        probe = build_model(name)
        n_params = sum(p.numel() for p in probe.parameters())
        sp_params = sum(p.numel() for p in probe.encoder.spatial.parameters()) + (
            sum(p.numel() for p in probe.encoder.point_mlp.parameters()) if hasattr(probe.encoder, "point_mlp") else 0
        )
        print(f"\n--- Training {name} (total={n_params:,} params, spatial={sp_params:,} params) ---", flush=True)
        train_summary[name] = {"total_params": n_params, "spatial_params": sp_params, "seeds": {}}

        for seed in args.seeds:
            t0 = perf_counter()
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = build_model(name).to(device).train()
            model.set_aux_stats(mean, std)
            ema = deepcopy(model).eval().requires_grad_(False)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.05 * args.lr)
            # Identical batch sequence across all model families for a given seed!
            gen = torch.Generator(device=device).manual_seed(seed + 77777)

            losses = []
            for step in range(1, args.steps + 1):
                batch_idx = torch.cat([
                    di[torch.randint(0, len(di), (b_per_dom,), generator=gen, device=device)]
                    for di in dom_idx_t
                ])
                opt.zero_grad(set_to_none=True)
                loss = model.flow_loss(sp_t[batch_idx], aux_t[batch_idx], act_t[batch_idx], pol_t[batch_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
                if step % 1000 == 0 or step == args.steps:
                    lv = float(loss.detach().item())
                    losses.append(round(lv, 5))
                    print(f"  [{name} s{seed}] step {step}/{args.steps} loss={lv:.5f} ({perf_counter()-t0:.1f}s)", flush=True)

            path = ckpt_dir / f"{name}_s{seed}.pt"
            ema.save(path)
            train_summary[name]["seeds"][str(seed)] = {
                "path": str(path),
                "final_loss": losses[-1],
                "elapsed_s": round(perf_counter() - t0, 2),
            }
        del sp_t
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    (args.out / "train_summary.json").write_text(json.dumps(train_summary, indent=2))
    print(f"\nSaved training summary -> {args.out / 'train_summary.json'}")


# ---------------------------------------------------------------------------
# Stage 3: Paired Evaluation (Pure-S1 AND Dual-System across 5 Stress Suites)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalJob:
    sim: str             # "irsim" | "barn_tf" | "magrobot"
    suite: str           # S1_narrow_gap | S2_high_turn | S3_nonconvex_TF | S4_mixed_narrow | S5_delay_cutin
    course: str
    split: str
    seed: int
    profile: str | None
    delay: int
    model_name: str
    model_seed: int
    ckpt: str
    dual_system: bool    # False = Pure-S1; True = Tier-1+Tier-2 Gate + D3_t50_r28 MPPI


_EVAL_IRSIM: CapabilityEnv | None = None
_EVAL_BARN: OfficialBarnDynaEnv | None = None


def _eval_worker_init():
    global _EVAL_IRSIM, _EVAL_BARN
    torch.set_num_threads(1)
    native.configure("compiled")
    _EVAL_IRSIM = CapabilityEnv("lidar_vel")
    _EVAL_BARN = OfficialBarnDynaEnv(
        split="val",
        encoding="lidar_vel",
        barn_prob=0.0,
        crossing_prob=1.0,
        shape_dr=False,
        hard_dr=True,
        forward_only_prob=0.0,
        delay_prob=0.0,
        dt_star_range=(0.10, 0.18),
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
    )


@lru_cache(maxsize=32)
def _load_ckpt(path: str) -> DCSVFFlowPolicy:
    return DCSVFFlowPolicy.load(path, device="cpu")


def _sample_high_turn_test_cap(seed: int) -> Capability:
    rng = np.random.default_rng(seed + 92_000_000)
    vals = {k: float(rng.uniform(*v)) for k, v in UNIVERSAL_RANGES.items()}
    vals["turn"] = float(rng.uniform(2.50, 3.60))
    vals["aspect"] = float(rng.uniform(0.35, 0.56))
    return Capability(**vals)


def _propose_action(
    policy: DCSVFFlowPolicy,
    spec: dict,
    drive: DimensionlessDrive,
    fp: PolygonFootprint,
    nav: Observation,
    aspect: float,
    dt_star: float,
    prev_u: np.ndarray,
    min_v: float,
    obs_age: float,
):
    """Build model-matched input and run fast S1 proposal; returns (u, gate_fld_or_None)."""
    dist = float(np.linalg.norm(nav.goal))
    ang = float(np.arctan2(nav.goal[1], nav.goal[0]))
    aux = np.r_[
        nav.velocity, dist, np.sin(ang), np.cos(ang),
        drive.turn, drive.acceleration, drive.braking, drive.angular_acceleration,
        drive.linear_lag, drive.angular_lag, aspect, dt_star, prev_u,
    ].astype(np.float32)
    polar = far_polar_map(nav)
    fkw = _conformal_fkw(obs_age, dt_star, split=(spec["field_channels"] == 5))

    if spec["encoding"] == "v1_points":
        sp = make_v1_tensor(drive, fp, nav)
        fld = None
    else:
        fld = viability_field(drive, fp, nav, grid_size=spec["grid_size"], min_linear_command=min_v, **fkw)
        sp = fld.channels.astype(np.float32)

    u = policy.sample_chunks(sp, aux, obs_polar=polar, n_samples=1, min_linear_command=min_v, deterministic=True)[0, 0]
    return u, fld, fkw


def _eval_one(job: EvalJob) -> dict:
    policy = _load_ckpt(job.ckpt)
    spec = MODEL_SPECS[job.model_name]

    if job.sim == "irsim":
        env = _EVAL_IRSIM
        assert env is not None
        high_turn = job.suite == "S2_high_turn"
        cap = _sample_high_turn_test_cap(job.seed) if high_turn else None
        hw = (0.35, 0.39) if job.suite == "S1_narrow_gap" else ((0.36, 0.40) if high_turn else (0.39, 0.46))
        env.reset(
            seed=job.seed,
            options={
                "course": job.course,
                "split": job.split,
                "capability": cap,
                "half_width_range": hw,
                "min_linear_command": -1.0,
            },
        )
        inner = env._episode
        model = inner.drive.model
        fp = inner.footprint
        aspect = inner.footprint_width
        vmin = inner.min_linear_command
        traffic = None
        if job.profile is not None:
            traffic = Traffic(inner, job.profile, job.seed)
            inner.obstacle_commands = traffic
        sensor = TrackSensor("exact_repaired" if job.delay > 0 else "exact_tracked", job.delay, job.seed)
        sweep = SweepLog(inner, 256)
        mppi = ScaleFreeModalMPPI(make_mppi_cfg(0.0, inner.dt), seed=job.seed + 5_700_000)
        guidance = LocalGeodesicGuidance(enable_goal_lead=True) if job.dual_system else None
        prev_seq = None
        latencies = []
        s2_steps = 0
        gap = float("inf")
        impact = None

        while True:
            raw = inner.navigation_observation()
            nav = sensor.observe(inner, raw)
            ticks = sensor.packet_ticks if sensor.packet_ticks is not None else job.delay
            obs_age = float(ticks * inner.dt) if job.delay > 0 else 0.0
            if mppi.cfg.obs_packet_age != obs_age:
                mppi.cfg = replace(mppi.cfg, obs_packet_age=obs_age)
            if guidance is not None:
                guidance.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=inner.dt)

            t0 = perf_counter()
            u, fld, fkw = _propose_action(policy, spec, model, fp, nav, aspect, inner.dt, inner.previous, vmin, obs_age)
            used_s2 = False
            if job.dual_system:
                if fld is None:
                    fld = viability_field(
                        model, fp, nav, grid_size=11, min_linear_command=vmin,
                        **_conformal_fkw(obs_age, inner.dt, split=False),
                    )
                cert_kw = {k: v for k, v in fkw.items() if k != "split_static_dynamic"}
                ok, _ = accepts_certified(
                    fld.channels, u, nav, model, fp,
                    backup_raw=fld.backup_clearance, tier2=True, use_exact_offset=True, **cert_kw
                )
                used_s2 = not ok

            if used_s2:
                s2_steps += 1
                g_goal = None
                if guidance is not None:
                    gres = guidance.query()
                    if gres.occluded:
                        g_goal = gres.guide_goal
                kw = dict(min_linear_command=vmin, dt_sim_star=inner.dt)
                plan = mppi.solve(model, fp, nav, prev_u=inner.previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
                prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
                act, _, _ = mppi.certify_action_with_brake(
                    model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
                )
            else:
                prev_seq = None
                act = u
            latencies.append((perf_counter() - t0) * 1000.0)
            _, _, term, trunc, info = env.step(act)
            sweep.record(inner)
            for b in inner.simulator.obstacle_list:
                if info["collision"] and inner.robot.geometry.intersects(b.geometry):
                    impact = "static" if b.static else "moving"
                gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
            if term or trunc:
                break
        sw = sweep.finish(gap)
        n_steps = inner._steps
        outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
        return dict(
            sim=job.sim, suite=job.suite, course=job.course, split=job.split, seed=job.seed,
            profile=job.profile or "none", model_name=job.model_name, model_seed=job.model_seed,
            dual_system=job.dual_system, outcome=outcome, impact=impact, steps=n_steps,
            time_star=float(n_steps * inner.dt), s2_rate=float(s2_steps / max(1, n_steps)),
            swept_free=bool(sw["swept_lo_L"] > 0.0), p50_ms=float(np.median(latencies)),
            p95_ms=float(np.percentile(latencies, 95)),
        )

    if job.sim == "barn_tf":
        env = _EVAL_BARN
        assert env is not None
        cap = _sample_high_turn_test_cap(job.seed)
        tf_fp = make_nonconvex_tf(job.course)
        env.reset(seed=job.seed, options={"capability": cap, "custom_footprint": tf_fp})
        model = env._drive
        fp = env._fp
        aspect = env._aspect
        dt_star = env._dt_star
        vmin = env._min_v
        mppi = ScaleFreeModalMPPI(make_mppi_cfg(0.0, dt_star), seed=job.seed + 5_700_000)
        guidance = LocalGeodesicGuidance(enable_goal_lead=True) if job.dual_system else None
        prev_seq = None
        latencies = []
        s2_steps = 0
        while True:
            x, y, theta = env._state[:3]
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s], [s, c]])
            pts, vel, *_ = env._lidar_scan()
            nav = Observation(pts, env._state[3:].copy(), (env._goal - [x, y]) @ rot, vel, env.safety_clearance)
            if guidance is not None:
                guidance.observe(nav, turn_rate=model.turn, aspect=aspect, dt_star=dt_star)
            t0 = perf_counter()
            u, fld, fkw = _propose_action(policy, spec, model, fp, nav, aspect, dt_star, env._previous, vmin, 0.0)
            used_s2 = False
            if job.dual_system:
                if fld is None:
                    fld = viability_field(
                        model, fp, nav, grid_size=11, min_linear_command=vmin,
                        **_conformal_fkw(0.0, dt_star, split=False),
                    )
                cert_kw = {k: v for k, v in fkw.items() if k != "split_static_dynamic"}
                ok, _ = accepts_certified(
                    fld.channels, u, nav, model, fp,
                    backup_raw=fld.backup_clearance, tier2=True, use_exact_offset=True, **cert_kw
                )
                used_s2 = not ok
            if used_s2:
                s2_steps += 1
                g_goal = None
                if guidance is not None:
                    gres = guidance.query()
                    if gres.occluded:
                        g_goal = gres.guide_goal
                kw = dict(min_linear_command=vmin, dt_sim_star=dt_star)
                plan = mppi.solve(model, fp, nav, prev_u=env._previous, warm_start=prev_seq, guide_goal=g_goal, **kw)
                prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
                act, _, _ = mppi.certify_action_with_brake(
                    model, fp, nav, plan["action"], extra_candidates=plan["candidate_actions"], **kw
                )
            else:
                prev_seq = None
                act = u
            latencies.append((perf_counter() - t0) * 1000.0)
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        n_steps = env._steps
        coll = bool(info.get("collision", False))
        succ = bool(info.get("is_success", False))
        outcome = "success" if succ else ("collision" if coll else "timeout")
        return dict(
            sim=job.sim, suite=job.suite, course=job.course, split="tf_ood", seed=job.seed,
            profile="none", model_name=job.model_name, model_seed=job.model_seed,
            dual_system=job.dual_system, outcome=outcome, impact="static" if coll else None,
            steps=n_steps, time_star=float(n_steps * dt_star),
            s2_rate=float(s2_steps / max(1, n_steps)), swept_free=not coll,
            p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
        )

    # Zero-shot MagRobot dynamic_1x_scandiff
    sc = STRESS_SCENARIOS[job.course]
    np.random.seed(job.seed)
    env = make_magrobot_stress_env(
        is_static=sc["is_static"], robot_scale=sc["robot_scale"],
        delay=sc["delay"], env_type=sc["env_type"], dynamic_goal=sc.get("dynamic_goal", False),
    )
    vel_est32 = local_estimator(sc.get("vel_mode", "scan_diff"))
    vel_est96 = local_estimator(sc.get("vel_mode", "scan_diff"))
    try:
        random.seed(job.seed)
        env.reset(seed=job.seed, obstacle_num=sc["obstacle_num"], dynamic_goal=sc.get("dynamic_goal", False))
        L, W = float(env.robot_length), float(env.robot_width)
        aspect = W / L
        fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
        phys = DriveParameters(L, MAX_VELOCITY, MAX_ANGULAR_VELOCITY, 2.0, 2.0, 2.0, 1.0, 1.0)
        d_model = phys.dimensionless()
        dt_star = float(env.dt / phys.time_scale)
        mppi = ScaleFreeModalMPPI(make_mppi_cfg(0.0, dt_star), seed=job.seed + 5_700_000)
        prev_u = np.zeros(2, dtype=float)
        prev_seq = None
        latencies = []
        s2_steps = 0
        for _ in range(env.max_episode_steps):
            c, s = np.cos(env.robot.yaw), np.sin(env.robot.yaw)
            tgt = getattr(env, "sub_goal", env.goal)
            g_w = np.array([tgt.x - env.robot.x, tgt.y - env.robot.y])
            g_b = np.array([c * g_w[0] + s * g_w[1], -s * g_w[0] + c * g_w[1]])
            pts32, v32, _, _ = extract_scan(env, n_rays=32, vel_mode=sc["vel_mode"], scan_diff_est=vel_est32)
            pts96, v96, _, _ = extract_scan(env, n_rays=96, vel_mode=sc["vel_mode"], scan_diff_est=vel_est96)
            nav32 = Observation.from_physical(phys, pts32, [env.robot.vx, env.robot.vw], g_b, obstacle_velocity=v32, safety_clearance=env.safe_dist)
            nav96 = Observation.from_physical(phys, pts96, [env.robot.vx, env.robot.vw], g_b, obstacle_velocity=v96, safety_clearance=env.safe_dist)
            t0 = perf_counter()
            u, fld, fkw = _propose_action(policy, spec, d_model, fp, nav32, aspect, dt_star, prev_u, 0.0, 0.0)
            used_s2 = False
            if job.dual_system:
                if fld is None:
                    fld = viability_field(
                        d_model, fp, nav32, grid_size=11, min_linear_command=0.0,
                        **_conformal_fkw(0.0, dt_star, split=False),
                    )
                cert_kw = {k: v for k, v in fkw.items() if k != "split_static_dynamic"}
                ok, _ = accepts_certified(
                    fld.channels, u, nav96, d_model, fp,
                    backup_raw=fld.backup_clearance, tier2=True, use_exact_offset=True, **cert_kw
                )
                used_s2 = not ok
            if used_s2:
                s2_steps += 1
                kw = dict(min_linear_command=0.0, dt_sim_star=dt_star)
                plan = mppi.solve(d_model, fp, nav96, prev_u=prev_u, warm_start=prev_seq, **kw)
                prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
                act, _, _ = mppi.certify_action_with_brake(
                    d_model, fp, nav96, plan["action"], extra_candidates=plan["candidate_actions"], **kw
                )
            else:
                prev_seq = None
                act = np.array([np.clip(float(u[0]), 0.0, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
            latencies.append((perf_counter() - t0) * 1000.0)
            prev_u = act.copy()
            _, _, term, trunc, info = env.step(normalize_action(act[0] * MAX_VELOCITY, act[1] * MAX_ANGULAR_VELOCITY))
            if term or trunc:
                break
        outcome = "collision" if trunc else ("success" if info["is_success"] else "timeout")
        return dict(
            sim="magrobot", suite=job.suite, course=job.course, split="mag", seed=job.seed,
            profile="none", model_name=job.model_name, model_seed=job.model_seed,
            dual_system=job.dual_system, outcome=outcome, impact="moving" if outcome == "collision" else None,
            steps=len(latencies), time_star=float(len(latencies) * dt_star),
            s2_rate=float(s2_steps / max(1, len(latencies))), swept_free=outcome != "collision",
            p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
        )
    finally:
        env.close()


def run_eval(args):
    ckpt_dir = args.out / "ckpts"
    models = args.models if args.models else list(MODEL_SPECS.keys())
    splits = tuple(HOLDOUTS.keys())
    n_s = args.eval_seeds

    # Build paired test scenarios (strictly unseen seeds 720000+)
    scenarios = []
    # S1: Tight static narrow gap (0.35-0.39) across 3 HOLDOUTS
    for s in range(720000, 720000 + n_s):
        for sp in splits:
            for c in ("right_angle", "braking_turn"):
                scenarios.append(("irsim", "S1_narrow_gap", c, sp, s, None, 0))
    # S2: High Pi_turn in [2.5, 3.6] + narrow gap
    for s in range(721000, 721000 + 3 * n_s):
        for c in ("right_angle", "braking_turn"):
            scenarios.append(("irsim", "S2_high_turn", c, "train", s, None, 0))
    # S3: Non-convex T-shape & F-shape OOD footprints + high Pi_turn
    for s in range(722000, 722000 + 3 * n_s):
        for shape_k in ("t_shape", "f_shape"):
            scenarios.append(("barn_tf", "S3_nonconvex_TF", shape_k, "tf_ood", s, None, 0))
    # S4: Mixed static+dynamic narrow corridors + zero-shot MagRobot dynamic_1x_scandiff
    for s in range(723000, 723000 + n_s):
        for sp in splits:
            for c in ("dyna_barn_mixed", "gate_bend", "gate_slalom", "gate_split"):
                scenarios.append(("irsim", "S4_mixed_narrow", c, sp, s, None, 0))
    for s in range(724000, 724000 + 2 * n_s):
        scenarios.append(("magrobot", "S4_mixed_narrow", "dynamic_1x_scandiff", "mag", s, None, 0))
    # S5: Delayed & lossy dynamic cut-ins (exact_repaired delay=2)
    for s in range(725000, 725000 + n_s):
        for sp in splits:
            for prof in PROFILES:
                scenarios.append(("irsim", "S5_delay_cutin", "gate_sync", sp, s, prof, 2))
            scenarios.append(("irsim", "S5_delay_cutin", "fast_cut_in", sp, s, None, 2))

    jobs = []
    for m_name in models:
        for m_seed in args.seeds:
            ckpt = str(ckpt_dir / f"{m_name}_s{m_seed}.pt")
            for dual in (False, True):
                for sim, suite, c, sp, s, prof, delay in scenarios:
                    jobs.append(EvalJob(sim, suite, c, sp, s, prof, delay, m_name, m_seed, ckpt, dual))

    t0 = perf_counter()
    print(
        f"=== [Eval] Running {len(jobs)} paired Phase-3 episodes "
        f"({len(scenarios)} scenes x {len(models)} models x {len(args.seeds)} seeds x 2 modes) ===",
        flush=True,
    )
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_eval_worker_init) as pool:
        for i, res in enumerate(pool.map(_eval_one, jobs, chunksize=8), 1):
            rows.append(res)
            if i % 1000 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({perf_counter()-t0:.1f}s)", flush=True)

    with (args.out / "eval_episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Summarize with cluster bootstrap CIs (clustering by scene seed)
    groups = defaultdict(list)
    for r in rows:
        mode = "Dual" if r["dual_system"] else "PureS1"
        groups[(mode, r["suite"], r["model_name"])].append(r)
        groups[(mode, "ALL", r["model_name"])].append(r)

    summary = {}
    for key, rs in sorted(groups.items()):
        clusters = np.array([r["seed"] for r in rs])
        sr = cluster_estimate([float(r["outcome"] == "success") for r in rs], clusters, n_boot=2000)
        cr = cluster_estimate([float(r["outcome"] == "collision") for r in rs], clusters, n_boot=2000)
        sw = cluster_estimate([float(r["swept_free"]) for r in rs], clusters, n_boot=2000)
        s2 = cluster_estimate([float(r["s2_rate"]) for r in rs], clusters, n_boot=2000)
        ts = cluster_estimate([float(r["time_star"]) if r["outcome"] == "success" else np.nan for r in rs], clusters, n_boot=2000)
        summary["|".join(key)] = dict(
            n=len(rs),
            sr=round(sr["point"], 4), sr_ci=[round(sr["lo"], 4), round(sr["hi"], 4)],
            cr=round(cr["point"], 4), cr_ci=[round(cr["lo"], 4), round(cr["hi"], 4)],
            swept_free=round(sw["point"], 4),
            s2_rate=round(s2["point"], 4),
            time_star_succ=None if ts is None else round(ts["point"], 3),
            p50_ms=round(float(np.median([r["p50_ms"] for r in rs])), 3),
            p95_ms=round(float(np.percentile([r["p95_ms"] for r in rs], 95)), 3),
        )
    (args.out / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Phase-3 Evaluation Summary ({perf_counter()-t0:.1f}s) ===")
    for mode in ("PureS1", "Dual"):
        print(f"\n==================== {mode} ====================")
        for suite in ("S1_narrow_gap", "S2_high_turn", "S3_nonconvex_TF", "S4_mixed_narrow", "S5_delay_cutin", "ALL"):
            print(f"\n--- {suite} ---")
            for m_name in models:
                v = summary[f"{mode}|{suite}|{m_name}"]
                print(
                    f"  {m_name:8s} | SR={v['sr']*100:5.1f}% [{v['sr_ci'][0]*100:4.1f},{v['sr_ci'][1]*100:4.1f}] "
                    f"| CR={v['cr']*100:4.1f}% | SwF={v['swept_free']*100:5.1f}% "
                    f"| S2={v['s2_rate']*100:5.1f}% | t*={v['time_star_succ']} | p50={v['p50_ms']:5.2f} p95={v['p95_ms']:5.2f}"
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "train", "eval", "all"), required=True)
    p.add_argument("--data-dir", type=Path, default=Path("runs/theory_v2/phase3_data"))
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/phase3"))
    p.add_argument("--n-per-domain", type=int, default=160)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--eval-seeds", type=int, default=6)
    p.add_argument("--models", nargs="+", choices=list(MODEL_SPECS.keys()), default=None)
    a = p.parse_args()

    if a.stage in ("collect", "all"):
        run_collect(a)
    if a.stage in ("train", "all"):
        run_train(a)
    if a.stage in ("eval", "all"):
        run_eval(a)


if __name__ == "__main__":
    main()
