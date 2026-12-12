"""Meta-Foundation v4 Long-Horizon Few-Shot Real-Scale Fine-Tuning Suite (0 -> 50 -> 150 -> 300 eps).

Upgrades over v3:
  1. Dual-Horizon Polar Map (`far_polar_map` [4, 64] up to 12 L) collected & replayed cleanly alongside DCSVF.
  2. Long-Horizon Teacher Distillation:
     - Jackal (45 DynaBARN train worlds + non-test BARN, zero holdout leakage): H_teacher=14 (~1.4 s = 6.7 L), N=160
     - IR-SIM (split="train", seed>=50000, zero HOLDOUT leakage): H_teacher=12, N=160
     - 6.0 mm MagRobot (seed>=50000, zero orig100/stress leakage): H_teacher=12, N=160
     All slice the long-horizon teacher trajectory to `[:8]` for fast H=8 Flow chunks!
  3. Matched-Architecture From-Scratch control (`use_far_polar=True, use_film=True, cond_dim=192, hidden_dim=256, n_blocks=4`)
     and No-Replay ablation (0% anchor vs 20% Meta Anchor Replay).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
from shapely.geometry import box
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(ROOT / "examples"))

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    DCSVFFlowPolicy,
    DriveParameters,
    MAG_CONFIG_BASE,
    MAG_CONFIG_ORIG,
    Observation,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    ensure_simulators_on_path,
    far_polar_map,
    resolve_barn_root,
    viability_field,
)
from scale_free_nav.envs.barn_env import _DYNA_TRAIN_WORLDS

ensure_simulators_on_path()


def _collect_jackal_worker(args):
    worker_id, n_eps, barn_root, ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base = args
    torch.set_num_threads(1)
    from barn_loader import _barn_world as bw, _dyna_world as dw
    import run_case_barn as eb

    root = Path(barn_root)
    rng = np.random.default_rng(seed_base + worker_id * 1009)
    barn_train_pool = [i for i in range(300) if i not in set(bw.TEN_WORLDS)]
    dyna_train_pool = list(_DYNA_TRAIN_WORLDS)

    mppi_cfg = ScaleFreeMPPIConfig(horizon=teacher_horizon, dt_star=0.24, substeps=3, n_samples=teacher_samples, n_iters=2)
    expert = ScaleFreeModalMPPI(mppi_cfg, seed=seed_base + worker_id * 37)
    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu") if ckpt_path is not None else None
    dt_star = bw.DT / eb._JACKAL_DRIVE_PHYS.time_scale
    pol_h = policy.horizon if policy is not None else 8

    episodes_data = []
    succ = coll = to = 0
    for ep in range(n_eps):
        is_dyna = bool(rng.random() < 0.85)
        if is_dyna:
            w_idx = int(rng.choice(dyna_train_pool))
            world = dw.load_world(root, w_idx)
            pose = dw.START.copy()
            if ep >= 2:
                pose[1] += float(rng.uniform(-1.5, 1.5))
                pose[2] += float(rng.uniform(-0.35, 0.35))
            start_k = int(rng.integers(0, 60)) if ep >= 2 else 0
            goal_w = dw.GOAL[:2].copy()
            max_steps = int(round(dw.TIME_LIMIT / bw.DT)) - start_k
        else:
            w_idx = int(rng.choice(barn_train_pool))
            world = bw.load_world(root / "worlds" / "BARN", w_idx)
            pose = bw.START.copy()
            start_k = 0
            goal_w = bw.GOAL[:2].copy()
            max_steps = int(round(bw.TIME_LIMIT / bw.DT))

        actual_vel = np.zeros(2, dtype=float)
        prev_u = np.zeros(2, dtype=float)
        ws = None
        ep_sp, ep_aux, ep_act, ep_pol = [], [], [], []
        arrived = crashed = False
        for step_i in range(max_steps):
            k = start_k + step_i
            if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
                arrived = True
                break
            if is_dyna:
                pts_all, mask, entities = world.scan(pose, k, eb._FULL_CIRCLE_HALF)
                vels_all = np.zeros_like(pts_all)
                acc_all = np.zeros(len(pts_all), dtype=float)
                tube_all = np.zeros(len(pts_all), dtype=float)
                dyn_mask = mask & (entities >= len(world.wall_names))
                if np.any(dyn_mask):
                    idx_obs = entities[dyn_mask] - len(world.wall_names)
                    vels_all[dyn_mask] = world.velocities[k * dw.HOLD_TICKS, idx_obs]
                    acc_all[dyn_mask] = world.accel_bound[k, idx_obs]
                    tube_all[dyn_mask] = world.tube_radius[k, idx_obs]
                pts_w, vels_w = pts_all[mask], vels_all[mask]
                acc_w, tube_w = acc_all[mask], tube_all[mask]
                wps_b = None
            else:
                pts_w, _ = world.scan(pose)
                vels_w = np.zeros_like(pts_w)
                acc_w = tube_w = None
                wps_b = eb._local_waypoints_body("barn", world, pose)

            pts_b, vels_b = (
                eb._world_to_body_pts_vels(pose, pts_w, vels_w)
                if len(pts_w) else (np.zeros((0, 2)), np.zeros((0, 2)))
            )
            sub_g = eb._subgoal_world(world, pose)
            c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
            dg = sub_g - pose[:2]
            g_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
            nav_dense = Observation.from_physical(
                eb._JACKAL_DRIVE_PHYS, pts_b, actual_vel, g_b,
                obstacle_velocity=vels_b, safety_clearance=bw.CLEARANCE,
                obstacle_accel=acc_w, obstacle_tube=tube_w,
            )
            obs_dict = eb._build_flow_obs(nav_dense, pts_b, vels_b, prev_u, "v2", include_polar=True)

            out = expert.solve(
                eb._JACKAL_DRIVE_DIMLESS, eb._JACKAL_FP_NORM, nav_dense,
                min_linear_command=eb._JACKAL_MIN_V, prev_u=prev_u,
                warm_start=ws, waypoints=wps_b, return_distinct_modes=True,
                dt_sim_star=dt_star,
            )
            u_cert, interv, mb_clr = expert.certify_action_with_brake(
                eb._JACKAL_DRIVE_DIMLESS, eb._JACKAL_FP_NORM, nav_dense, out["action"],
                dt_sim_star=dt_star, min_linear_command=eb._JACKAL_MIN_V,
                extra_candidates=out.get("candidate_actions"),
            )
            seq_star = out["sequence"].copy()
            if interv:
                seq_star[0] = u_cert
            ws = np.vstack([seq_star[1:], seq_star[-1:]])

            if out["clear"] or mb_clr >= 0.0:
                modes = out["modes"] if (not interv and len(out["modes"]) > 0) else [seq_star]
                for m_seq in modes:
                    ep_sp.append(obs_dict["field"])
                    ep_aux.append(obs_dict["aux"])
                    ep_act.append(m_seq[:pol_h].astype(np.float32))
                    ep_pol.append(obs_dict["polar"])

            if policy is not None and rng.random() >= beta_exp:
                u_exec = policy.sample_chunks(
                    obs_dict["field"], obs_dict["aux"], obs_polar=obs_dict["polar"],
                    n_samples=1, n_ode_steps=4, min_linear_command=eb._JACKAL_MIN_V, deterministic=False,
                )[0, 0]
            else:
                u_exec = u_cert

            cmd_raw = np.array([
                np.clip(u_exec[0] * bw.FORWARD_SPEED, bw.REVERSE_SPEED, bw.FORWARD_SPEED),
                np.clip(u_exec[1] * bw.MAX_YAW_SPEED, -bw.MAX_YAW_SPEED, bw.MAX_YAW_SPEED),
            ], dtype=float)
            lo = np.maximum([bw.REVERSE_SPEED, -bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
            hi = np.minimum([bw.FORWARD_SPEED, bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
            wire = np.clip(cmd_raw, lo, hi)
            prev_u = np.array([wire[0] / bw.FORWARD_SPEED, wire[1] / bw.MAX_YAW_SPEED], dtype=float)
            actual_vel = wire.copy()

            if is_dyna:
                hres = dw.hold_result(world, k, pose, wire)
                if hres["entity"] is not None:
                    crashed = True
                    break
                pose = hres["pose_end"].copy()
            else:
                _, is_coll, _, _ = bw.hold_check(world, pose, wire)
                if is_coll:
                    crashed = True
                    break
                pose = bw.transform_pose(pose, wire, bw.DT)

        if arrived:
            succ += 1
        elif crashed:
            coll += 1
            ep_sp, ep_aux, ep_act, ep_pol = ep_sp[:-2], ep_aux[:-2], ep_act[:-2], ep_pol[:-2]
        else:
            to += 1
        if len(ep_sp) > 0:
            episodes_data.append((
                np.asarray(ep_sp, dtype=np.float32),
                np.asarray(ep_aux, dtype=np.float32),
                np.asarray(ep_act, dtype=np.float32),
                np.asarray(ep_pol, dtype=np.float32),
            ))
    return episodes_data, succ, coll, to


def _collect_irsim_worker(args):
    worker_id, n_eps, ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base = args
    torch.set_num_threads(1)
    from scale_free_nav.envs.irsim_env import CapabilityEnv

    courses = (
        "right_angle", "braking_turn", "crossing", "fast_cut_in", "diagonal_pass",
        "barn_static", "dyna_barn", "dyna_barn_mixed",
    )
    rng = np.random.default_rng(seed_base + worker_id * 1009)
    env = CapabilityEnv("v2", seed=seed_base + worker_id * 73, course="open", backup_model="full", terminal_hold=0.5)
    expert = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=teacher_horizon, n_samples=teacher_samples, n_iters=2), seed=seed_base + worker_id * 37)
    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu") if ckpt_path is not None else None
    pol_h = policy.horizon if policy is not None else 8

    episodes_data = []
    succ = coll = to = 0
    try:
        for ep in range(n_eps):
            course = str(courses[ep % len(courses)])
            obs, _ = env.reset(seed=seed_base + worker_id * 10000 + ep, options={"split": "train", "course": course})
            ws = None
            ep_sp, ep_aux, ep_act, ep_pol = [], [], [], []
            while True:
                inner = env._episode
                nav = inner.navigation_observation()
                polar = far_polar_map(nav, n_bins=64, max_range=12.0)
                out = expert.solve(
                    inner.perceived_model, inner.footprint, nav,
                    min_linear_command=-1.0, prev_u=inner.previous,
                    warm_start=ws, return_distinct_modes=True, dt_sim_star=inner.dt,
                )
                u_cert, interv, mb_clr = expert.certify_action_with_brake(
                    inner.perceived_model, inner.footprint, nav, out["action"],
                    dt_sim_star=inner.dt, min_linear_command=-1.0,
                    extra_candidates=out.get("candidate_actions"),
                )
                seq_star = out["sequence"].copy()
                if interv:
                    seq_star[0] = u_cert
                ws = np.vstack([seq_star[1:], seq_star[-1:]])

                if out["clear"] or mb_clr >= 0.0:
                    modes = out["modes"] if (not interv and len(out["modes"]) > 0) else [seq_star]
                    for m_seq in modes:
                        ep_sp.append(obs["field"].astype(np.float32))
                        ep_aux.append(obs["aux"].astype(np.float32))
                        ep_act.append(m_seq[:pol_h].astype(np.float32))
                        ep_pol.append(polar)

                if policy is not None and rng.random() >= beta_exp:
                    u_exec = policy.sample_chunks(
                        obs["field"], obs["aux"], obs_polar=polar, n_samples=1, n_ode_steps=4,
                        min_linear_command=-1.0, deterministic=False,
                    )[0, 0]
                else:
                    u_exec = u_cert

                obs, _, term, trunc, info = env.step(u_exec)
                if term or trunc:
                    if info.get("is_success"):
                        succ += 1
                    elif info.get("collision"):
                        coll += 1
                        ep_sp, ep_aux, ep_act, ep_pol = ep_sp[:-2], ep_aux[:-2], ep_act[:-2], ep_pol[:-2]
                    else:
                        to += 1
                    break
            if len(ep_sp) > 0:
                episodes_data.append((
                    np.asarray(ep_sp, dtype=np.float32),
                    np.asarray(ep_aux, dtype=np.float32),
                    np.asarray(ep_act, dtype=np.float32),
                    np.asarray(ep_pol, dtype=np.float32),
                ))
    finally:
        env.close()
    return episodes_data, succ, coll, to


def _collect_magrobot_worker(args):
    worker_id, n_eps, ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base = args
    torch.set_num_threads(1)
    from mag_robot_nav.envs.config import (
        MAX_ACCELERATION, MAX_ANGULAR_ACCELERATION, MAX_ANGULAR_VELOCITY, MAX_VELOCITY,
        EnvType, ObstacleShape,
    )
    from mag_robot_nav.envs.mag_robot_nav_env import MagRobotNavigationSimEnv
    from mag_robot_nav.envs.utils import load_config
    from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv
    from scale_free_nav.envs.magrobot_env import (
        LocalScanDiffVelocityEstimator,
        extract_scan as _extract_scan,
        normalize_action,
    )
    CFG_BASE = MAG_CONFIG_BASE
    CFG_ORIG = MAG_CONFIG_ORIG

    rng = np.random.default_rng(seed_base + worker_id * 1009)
    expert = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=teacher_horizon, n_samples=teacher_samples, n_iters=2), seed=seed_base + worker_id * 37)
    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu") if ckpt_path is not None else None
    pol_h = policy.horizon if policy is not None else 8
    keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")

    episodes_data = []
    succ = coll = to = 0
    for ep in range(n_eps):
        ep_seed = seed_base + worker_id * 10000 + ep
        u_sc = float(rng.random())
        if u_sc < 0.50:
            cfg = load_config(CFG_ORIG)
            cfg["env"]["cv_show"] = False
            cfg["env"]["verbose"] = False
            base = OriginalComparisonEnv(cfg, disable_shield=True)
            vmode = "none"
        else:
            cfg = load_config(CFG_BASE)
            cfg["env"]["cv_show"] = False
            cfg["env"]["verbose"] = False
            delay_val = 0.2 if (0.50 <= u_sc < 0.62) else 0.0
            scale_val = float(rng.choice([0.75, 1.0, 1.25, 1.5])) if (0.62 <= u_sc < 0.76) else 1.0
            cfg["env"]["delay"] = delay_val
            cfg["env"]["robot_scale"] = scale_val
            if 0.76 <= u_sc < 0.88:
                etype = EnvType.square
                is_stat = True
                vmode = "none"
            elif u_sc >= 0.88:
                etype = EnvType.circle
                is_stat = False
                vmode = "scan_diff"
            else:
                etype = EnvType.circle
                is_stat = True
                vmode = "none"
            base = MagRobotNavigationSimEnv(
                config=cfg, evaluation=False, env_type=etype,
                obstacle_shape=ObstacleShape.circle, verbose=False,
            )
            base.is_static = is_stat
            base.delay = delay_val
            base.robot_scale = scale_val
        env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
        vel_pol = LocalScanDiffVelocityEstimator()
        vel_flt = LocalScanDiffVelocityEstimator()
        prev_u = np.zeros(2, dtype=float)
        ws = None
        ep_sp, ep_aux, ep_act, ep_pol = [], [], [], []
        try:
            env.reset(seed=ep_seed)
            while True:
                L, W = float(base.robot_length), float(base.robot_width)
                aspect = W / L
                fp = PolygonFootprint(box(-0.5, -aspect / 2, 0.5, aspect / 2))
                phys = DriveParameters(
                    L, MAX_VELOCITY, MAX_ANGULAR_VELOCITY, MAX_ACCELERATION, MAX_ACCELERATION,
                    MAX_ANGULAR_ACCELERATION, 1.0, 1.0,
                )
                d_model = phys.dimensionless()
                dt_star = base.dt / phys.time_scale
                c, s = np.cos(base.robot.yaw), np.sin(base.robot.yaw)
                tgt = getattr(base, "sub_goal", base.goal)
                g_w = np.array([tgt.x - base.robot.x, tgt.y - base.robot.y])
                g_b = np.array([c * g_w[0] + s * g_w[1], -s * g_w[0] + c * g_w[1]])

                pts_d, vels_d, _, _ = _extract_scan(base, n_rays=96, vel_mode=vmode, scan_diff_est=vel_flt)
                nav_dense = Observation.from_physical(
                    phys, pts_d, [base.robot.vx, base.robot.vw], g_b,
                    obstacle_velocity=vels_d, safety_clearance=base.safe_dist,
                )
                polar = far_polar_map(nav_dense, n_bins=64, max_range=12.0)
                pts32, v32, _, _ = _extract_scan(base, n_rays=32, vel_mode=vmode, scan_diff_est=vel_pol)
                nav32 = Observation.from_physical(
                    phys, pts32, [base.robot.vx, base.robot.vw], g_b,
                    obstacle_velocity=v32, safety_clearance=base.safe_dist,
                )
                pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in keys]
                dist = float(np.linalg.norm(nav32.goal))
                heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
                aux = np.r_[
                    nav32.velocity, dist, np.sin(heading), np.cos(heading),
                    pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
                ].astype(np.float32)
                field = viability_field(
                    d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=0.0,
                ).channels.astype(np.float32)

                out = expert.solve(
                    d_model, fp, nav_dense, min_linear_command=0.0,
                    prev_u=prev_u, warm_start=ws, return_distinct_modes=True, dt_sim_star=dt_star,
                )
                u_cert, interv, mb_clr = expert.certify_action_with_brake(
                    d_model, fp, nav_dense, out["action"], dt_sim_star=dt_star, min_linear_command=0.0,
                    extra_candidates=out.get("candidate_actions"),
                )
                seq_star = out["sequence"].copy()
                if interv:
                    seq_star[0] = u_cert
                ws = np.vstack([seq_star[1:], seq_star[-1:]])

                if out["clear"] or mb_clr >= 0.0:
                    modes = out["modes"] if (not interv and len(out["modes"]) > 0) else [seq_star]
                    for m_seq in modes:
                        ep_sp.append(field)
                        ep_aux.append(aux)
                        ep_act.append(m_seq[:pol_h].astype(np.float32))
                        ep_pol.append(polar)

                if policy is not None and rng.random() >= beta_exp:
                    u_exec = policy.sample_chunks(
                        field, aux, obs_polar=polar, n_samples=1, n_ode_steps=4,
                        min_linear_command=0.0, deterministic=False,
                    )[0, 0]
                else:
                    u_exec = u_cert
                u_fwd = np.array([np.clip(float(u_exec[0]), 0.0, 1.0), np.clip(float(u_exec[1]), -1.0, 1.0)])
                prev_u = u_fwd.copy()
                act = normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)
                _, _, term, trunc, info = env.step(act)
                if term or trunc:
                    if info.get("is_success"):
                        succ += 1
                    elif info.get("collision") or info.get("is_collision"):
                        coll += 1
                        ep_sp, ep_aux, ep_act, ep_pol = ep_sp[:-2], ep_aux[:-2], ep_act[:-2], ep_pol[:-2]
                    else:
                        to += 1
                    break
        finally:
            env.close()
        if len(ep_sp) > 0:
            episodes_data.append((
                np.asarray(ep_sp, dtype=np.float32),
                np.asarray(ep_aux, dtype=np.float32),
                np.asarray(ep_act, dtype=np.float32),
                np.asarray(ep_pol, dtype=np.float32),
            ))
    return episodes_data, succ, coll, to


def collect_target_episodes(
    platform: str, n_episodes: int, workers: int, barn_root: str,
    ckpt_path: str | None, beta_exp: float, teacher_horizon: int, teacher_samples: int, seed_base: int,
):
    per_w = [n_episodes // workers + (1 if i < n_episodes % workers else 0) for i in range(workers)]
    if platform == "jackal":
        fn = _collect_jackal_worker
        jobs = [(i, per_w[i], barn_root, ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base) for i in range(workers) if per_w[i] > 0]
    elif platform == "irsim":
        fn = _collect_irsim_worker
        jobs = [(i, per_w[i], ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base) for i in range(workers) if per_w[i] > 0]
    elif platform == "magrobot":
        fn = _collect_magrobot_worker
        jobs = [(i, per_w[i], ckpt_path, beta_exp, teacher_horizon, teacher_samples, seed_base) for i in range(workers) if per_w[i] > 0]
    else:
        raise ValueError(platform)

    t0 = perf_counter()
    ep_list = []
    succ = coll = to = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for eps_w, s, c, t in pool.map(fn, jobs):
            ep_list.extend(eps_w)
            succ += s
            coll += c
            to += t
    tot = max(1, succ + coll + to)
    sp = np.concatenate([e[0] for e in ep_list], axis=0)
    aux = np.concatenate([e[1] for e in ep_list], axis=0)
    act = np.concatenate([e[2] for e in ep_list], axis=0)
    pol = np.concatenate([e[3] for e in ep_list], axis=0)
    ep_ends = np.cumsum([len(e[0]) for e in ep_list], dtype=np.int64)
    print(
        f"[COLLECT-V4-{platform.upper()}] H_t={teacher_horizon} N_t={teacher_samples} -> {len(sp)} samples across {len(ep_list)}/{tot} eps "
        f"(SR={100*succ/tot:.1f}% CR={100*coll/tot:.1f}%) in {perf_counter()-t0:.1f}s",
        flush=True,
    )
    return sp, aux, act, pol, ep_ends


def train_finetune_or_scratch(
    *,
    init_ckpt: Path | None,
    sp_tgt: np.ndarray,
    aux_tgt: np.ndarray,
    act_tgt: np.ndarray,
    pol_tgt: np.ndarray,
    anchor_npz: dict | None,
    anchor_frac: float,
    epochs: int,
    batch_size: int,
    lr: float,
    ema_decay: float,
    seed: int,
    device: str,
) -> tuple[DCSVFFlowPolicy, float, float]:
    t0 = perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if init_ckpt is not None:
        model = DCSVFFlowPolicy.load(init_ckpt, device=device)
    else:
        model = DCSVFFlowPolicy(
            encoding="v2", horizon=act_tgt.shape[1], cond_dim=192, hidden_dim=256, n_blocks=4,
            policy_type="flow", use_far_polar=True, polar_bins=64, polar_max_range=12.0, use_film=True,
        ).to(device)
        model.set_aux_stats(aux_tgt.mean(axis=0), aux_tgt.std(axis=0))

    if anchor_npz is not None and anchor_frac > 0.0:
        n_tgt = len(sp_tgt)
        n_anc = max(256, int(round(n_tgt * anchor_frac / max(1e-6, 1.0 - anchor_frac))))
        rng = np.random.default_rng(seed + 313)
        idx_a = rng.choice(len(anchor_npz["sp"]), size=n_anc, replace=(n_anc > len(anchor_npz["sp"])))
        sp_mix = np.concatenate([sp_tgt, anchor_npz["sp"][idx_a]], axis=0)
        aux_mix = np.concatenate([aux_tgt, anchor_npz["aux"][idx_a]], axis=0)
        act_mix = np.concatenate([act_tgt, anchor_npz["act"][idx_a]], axis=0)
        pol_mix = np.concatenate([pol_tgt, anchor_npz["polar"][idx_a]], axis=0)
    else:
        sp_mix, aux_mix, act_mix, pol_mix = sp_tgt, aux_tgt, act_tgt, pol_tgt

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    model.train()

    bs = min(batch_size, max(32, len(sp_mix) // 4))
    ds = TensorDataset(
        torch.from_numpy(sp_mix), torch.from_numpy(aux_mix),
        torch.from_numpy(act_mix), torch.from_numpy(pol_mix),
    )
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=(len(sp_mix) > bs), pin_memory=(device != "cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)), eta_min=lr * 0.05)

    last_loss = 0.0
    for _ in range(epochs):
        tot = 0.0
        nb = 0
        for sp_b, aux_b, act_b, pol_b in loader:
            sp_b = sp_b.to(device, non_blocking=True)
            aux_b = aux_b.to(device, non_blocking=True)
            act_b = act_b.to(device, non_blocking=True)
            pol_b = pol_b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = model.flow_loss(sp_b, aux_b, act_b, obs_polar=pol_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
            tot += float(loss.item())
            nb += 1
        last_loss = tot / max(1, nb)
    ema_model.aux_mean.copy_(model.aux_mean)
    ema_model.aux_std.copy_(model.aux_std)
    return ema_model, last_loss, perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("jackal", "irsim", "magrobot"), required=True)
    parser.add_argument("--meta-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--anchor-buffer", type=Path, default=None, help="Optional Meta Anchor Replay .npz (omit for pure Meta-FT)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-cache", type=Path, default=None)
    parser.add_argument("--barn-root", type=str, default=None, help="Required only for --platform jackal")
    parser.add_argument("--budgets", type=int, nargs="+", default=[50, 150, 300])
    parser.add_argument("--teacher-horizon", type=int, default=None)
    parser.add_argument("--teacher-samples", type=int, default=160)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run-scratch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-noreplay", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.platform == "jackal":
        resolved_barn = resolve_barn_root(args.barn_root)
        if resolved_barn is None or not (resolved_barn / "jackal_helper" / "worlds" / "DynaBARN").is_dir():
            raise FileNotFoundError(
                "Jackal fine-tuning requires external BARN/DynaBARN assets. "
                "Pass --barn-root /path/to/barn_official (see simulators/barn_loader/README.md)."
            )
        args.barn_root = str(resolved_barn)

    t_h = args.teacher_horizon if args.teacher_horizon is not None else (14 if args.platform == "jackal" else 12)
    max_eps = max(args.budgets)
    cache_path = args.dataset_cache or (args.output_dir / f"target_v4_{args.platform}_{max_eps}ep.npz")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if cache_path.is_file():
        print(f"Loading cached target dataset: {cache_path}", flush=True)
        npz = np.load(cache_path)
        sp_all, aux_all, act_all, pol_all, ep_ends = npz["sp"], npz["aux"], npz["act"], npz["polar"], npz["ep_ends"]
    else:
        n_exp = int(round(0.60 * max_eps))
        n_dag = max_eps - n_exp
        sp1, aux1, act1, pol1, ends1 = collect_target_episodes(
            args.platform, n_exp, args.workers, args.barn_root, None, 1.0, t_h, args.teacher_samples, seed_base=50000 + args.seed * 100,
        )
        sp2, aux2, act2, pol2, ends2 = collect_target_episodes(
            args.platform, n_dag, args.workers, args.barn_root, str(args.meta_ckpt), 0.50, t_h, args.teacher_samples, seed_base=60000 + args.seed * 100,
        )
        eps1, eps2 = [], []
        prev = 0
        for e in ends1:
            eps1.append((sp1[prev:e], aux1[prev:e], act1[prev:e], pol1[prev:e]))
            prev = int(e)
        prev = 0
        for e in ends2:
            eps2.append((sp2[prev:e], aux2[prev:e], act2[prev:e], pol2[prev:e]))
            prev = int(e)
        mixed = []
        i1 = i2 = 0
        while i1 < len(eps1) or i2 < len(eps2):
            for _ in range(3):
                if i1 < len(eps1):
                    mixed.append(eps1[i1]); i1 += 1
            for _ in range(2):
                if i2 < len(eps2):
                    mixed.append(eps2[i2]); i2 += 1
        sp_all = np.concatenate([m[0] for m in mixed], axis=0)
        aux_all = np.concatenate([m[1] for m in mixed], axis=0)
        act_all = np.concatenate([m[2] for m in mixed], axis=0)
        pol_all = np.concatenate([m[3] for m in mixed], axis=0)
        ep_ends = np.cumsum([len(m[0]) for m in mixed], dtype=np.int64)
        np.savez(cache_path, sp=sp_all, aux=aux_all, act=act_all, polar=pol_all, ep_ends=ep_ends)
        print(f"Saved cached target dataset ({len(sp_all)} samples, {len(ep_ends)} eps) -> {cache_path}", flush=True)

    if args.anchor_buffer is not None and args.anchor_buffer.is_file():
        anc_raw = np.load(args.anchor_buffer)
        anchor_npz = {"sp": anc_raw["sp"], "aux": anc_raw["aux"], "act": anc_raw["act"], "polar": anc_raw["polar"]}
        anchor_frac = 0.20
    else:
        anchor_npz = None
        anchor_frac = 0.0
        print("Note: No --anchor-buffer supplied; running pure Meta-FT (anchor_frac=0.0).", flush=True)
    manifest = {"platform": args.platform, "meta_ckpt": str(args.meta_ckpt), "teacher_horizon": t_h, "seed": args.seed, "runs": {}}

    for b in args.budgets:
        n_use = min(b, len(ep_ends))
        cut = int(ep_ends[n_use - 1])
        sp_b, aux_b, act_b, pol_b = sp_all[:cut], aux_all[:cut], act_all[:cut], pol_all[:cut]

        ft_epochs = 24 if b <= 50 else (22 if b <= 150 else 20)
        m_ft, loss_ft, sec_ft = train_finetune_or_scratch(
            init_ckpt=args.meta_ckpt, sp_tgt=sp_b, aux_tgt=aux_b, act_tgt=act_b, pol_tgt=pol_b,
            anchor_npz=anchor_npz, anchor_frac=anchor_frac,
            epochs=ft_epochs, batch_size=256, lr=3e-4, ema_decay=0.985,
            seed=args.seed * 100 + b, device=args.device,
        )
        p_ft = args.output_dir / f"meta_ft_{args.platform}_s{args.seed}_{b}ep.pt"
        m_ft.save(p_ft)
        manifest["runs"][f"meta_ft_{b}ep"] = {"ckpt": str(p_ft), "episodes": n_use, "samples": cut, "loss": loss_ft, "train_sec": round(sec_ft, 2)}
        print(f"[META-FT-V4 {args.platform:8s} {b:3d}ep] samples={cut:6d} loss={loss_ft:.5f} time={sec_ft:.1f}s -> {p_ft.name}", flush=True)

        if args.run_scratch:
            sc_epochs = 65 if b <= 50 else (55 if b <= 150 else 45)
            m_sc, loss_sc, sec_sc = train_finetune_or_scratch(
                init_ckpt=None, sp_tgt=sp_b, aux_tgt=aux_b, act_tgt=act_b, pol_tgt=pol_b,
                anchor_npz=None, anchor_frac=0.0,
                epochs=sc_epochs, batch_size=256, lr=1e-3, ema_decay=0.99,
                seed=args.seed * 100 + b, device=args.device,
            )
            p_sc = args.output_dir / f"scratch_{args.platform}_s{args.seed}_{b}ep.pt"
            m_sc.save(p_sc)
            manifest["runs"][f"scratch_{b}ep"] = {"ckpt": str(p_sc), "episodes": n_use, "samples": cut, "loss": loss_sc, "train_sec": round(sec_sc, 2)}
            print(f"[SCRATCH-V4 {args.platform:8s} {b:3d}ep] samples={cut:6d} loss={loss_sc:.5f} time={sec_sc:.1f}s -> {p_sc.name}", flush=True)

    if args.run_noreplay:
        b = max_eps
        n_use = min(b, len(ep_ends))
        cut = int(ep_ends[n_use - 1])
        m_nr, loss_nr, sec_nr = train_finetune_or_scratch(
            init_ckpt=args.meta_ckpt, sp_tgt=sp_all[:cut], aux_tgt=aux_all[:cut], act_tgt=act_all[:cut], pol_tgt=pol_all[:cut],
            anchor_npz=None, anchor_frac=0.0,
            epochs=20, batch_size=256, lr=3e-4, ema_decay=0.985,
            seed=args.seed * 100 + b + 9, device=args.device,
        )
        p_nr = args.output_dir / f"meta_ft_noreplay_{args.platform}_s{args.seed}_{b}ep.pt"
        m_nr.save(p_nr)
        manifest["runs"][f"meta_ft_noreplay_{b}ep"] = {"ckpt": str(p_nr), "episodes": n_use, "samples": cut, "loss": loss_nr, "train_sec": round(sec_nr, 2)}
        print(f"[NOREPL-V4  {args.platform:8s} {b:3d}ep] samples={cut:6d} loss={loss_nr:.5f} time={sec_nr:.1f}s -> {p_nr.name}", flush=True)

    m_path = args.output_dir / f"manifest_{args.platform}_s{args.seed}.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE -> {m_path}", flush=True)


if __name__ == "__main__":
    main()
