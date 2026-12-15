"""Ultra-Fast Safe Meta-Fine-Tuning on Zhou's 6.0 mm MagRobotNavGym.

Supports three clean, apples-to-apples adaptation modes starting from our frozen
Scale-Free DCSVF Meta-Prior (`runs/study/sr_unified/vfg_gru_s{31,47,83}.pt`,
trained with ZERO MagRobotNavGym episodes):

  1. `distill`   : Autonomous S2->S1 Safe Self-Distillation (no external expert!).
                   Deploys frozen DCSVF-VFG for N={5, 10, 20, 50} episodes, logs
                   real executed safe chunks (up-weighting S2 rescues), and updates
                   either Full backbone or Pi-FiLM+Head only (optional 20% anchor replay).
  2. `safe_ppo`  : Safe-Gated Fast PPO Fine-Tuning directly on Zhou's environment reward
                   with KL anchor to the meta-prior and optional physics braking safety
                   filter during exploration. Saves UnifiedDCSVFPolicy checkpoints at
                   ultra-low step budgets (e.g. 5k, 15k, 30k, 60k steps = 0.17%-2.0% of
                   STTRL-DVO's 3,000,000 steps!).
  3. `scratch_ppo`: Exact same DCSVF-PPO architecture initialized from random weights
                   (decouples DCSVF physics representation from meta-pretrained weights).

Every run writes a transparent `cost_log.json` tracking:
  - env_steps, env_episodes, fraction_of_sttrl_3M
  - adapt_collisions, adapt_successes, safety_interventions (safety during adaptation!)
  - collect_wall_s, train_wall_s, total_wall_s, trainable_params
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

import gymnasium as gym
import numpy as np
from shapely.geometry import box
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import (
    DriveParameters,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav._paths import MAG_CONFIG_BASE, MAG_CONFIG_ORIG, ensure_simulators_on_path
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    extract_scan,
    local_estimator,
    make_magrobot_stress_env,
    normalize_action,
)
from scale_free_nav.flow_policy import DCSVFFlowPolicy
from scale_free_nav.study.field_policy import accepts
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

ensure_simulators_on_path()

from mag_robot_nav.envs.config import (  # noqa: E402
    MAX_ACCELERATION,
    MAX_ANGULAR_ACCELERATION,
    MAX_ANGULAR_VELOCITY,
    MAX_VELOCITY,
)
from mag_robot_nav.envs.utils import load_config  # noqa: E402
from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv  # noqa: E402


PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
STTRL_BUDGET_STEPS = 3_014_656

REGIME_SPECS: dict[str, list[dict]] = {
    "schema3_static": [dict(suite="schema3", name="orig100", vel_mode="none", transfer=False)],
    "dynamic_suite": [
        dict(suite="stress", name="static", is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="dynamic", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="dynamic_goal", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="delay02_dyn", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="large_dyn", is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
    ],
    "all_9_stress": [
        dict(suite="stress", name="static", is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="dynamic", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="dynamic_goal", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="delay02_dyn", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="large_dyn", is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
        dict(suite="stress", name="scale_9.75mm", is_static=True, obstacle_num=10, robot_scale=1.625, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="square", is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="square", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="vessel", is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="maze", is_static=True, obstacle_num=0, robot_scale=1.0, delay=0.0, env_type="maze", dynamic_goal=False, vel_mode="none", transfer=False),
    ],
    "large_dyn": [
        dict(suite="stress", name="large_dyn", is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc", transfer=True),
    ],
    "scale_9.75mm": [
        dict(suite="stress", name="scale_9.75mm", is_static=True, obstacle_num=10, robot_scale=1.625, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none", transfer=False),
    ],
    "dynamic_goal": [
        dict(suite="stress", name="dynamic_goal", is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True, vel_mode="scan_arc", transfer=True),
    ],
    "vessel_maze": [
        dict(suite="stress", name="vessel", is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel", dynamic_goal=False, vel_mode="none", transfer=False),
        dict(suite="stress", name="maze", is_static=True, obstacle_num=0, robot_scale=1.0, delay=0.0, env_type="maze", dynamic_goal=False, vel_mode="none", transfer=False),
    ],
}


def _make_env_from_spec(spec: dict):
    if spec["suite"] == "schema3":
        cfg = load_config(MAG_CONFIG_ORIG)
        cfg["env"]["cv_show"] = False
        cfg["env"]["verbose"] = False
        base = OriginalComparisonEnv(cfg, disable_shield=True)
        env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
        return env, base
    base = make_magrobot_stress_env(
        is_static=spec["is_static"],
        obstacle_num=spec["obstacle_num"],
        robot_scale=spec["robot_scale"],
        delay=spec["delay"],
        env_type=spec["env_type"],
        dynamic_goal=spec["dynamic_goal"],
    )
    return base, base


def _extract_dcsvf_obs(base, prev_u: np.ndarray, vel_mode: str, est_pol, est_flt, transfer: bool):
    L, W = float(base.robot_length), float(base.robot_width)
    aspect = W / L
    fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
    phys = DriveParameters(
        L, MAX_VELOCITY, MAX_ANGULAR_VELOCITY, MAX_ACCELERATION, MAX_ACCELERATION,
        MAX_ANGULAR_ACCELERATION, 1.0, 1.0,
    )
    d_model = phys.dimensionless()
    dt_star = float(base.dt) / phys.time_scale
    c, s = np.cos(base.robot.yaw), np.sin(base.robot.yaw)
    tgt = getattr(base, "sub_goal", base.goal)
    g_w = np.array([tgt.x - base.robot.x, tgt.y - base.robot.y])
    g_b = np.array([c * g_w[0] + s * g_w[1], -s * g_w[0] + c * g_w[1]])
    clr = max(base.safe_dist, 0.075 * L) if transfer else base.safe_dist

    pts_d, vels_d, _, _ = extract_scan(base, n_rays=96, vel_mode=vel_mode, scan_diff_est=est_flt)
    nav_dense = Observation.from_physical(
        phys, pts_d, [base.robot.vx, base.robot.vw], g_b, obstacle_velocity=vels_d, safety_clearance=clr
    )
    pts32, v32, _, _ = extract_scan(base, n_rays=32, vel_mode=vel_mode, scan_diff_est=est_pol)
    nav32 = Observation.from_physical(
        phys, pts32, [base.robot.vx, base.robot.vw], g_b, obstacle_velocity=v32, safety_clearance=clr
    )
    pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(np.linalg.norm(nav32.goal))
    heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, np.sin(heading), np.cos(heading),
        pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
    ].astype(np.float32)
    field = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=0.0
    ).channels.astype(np.float32)
    return field, aux, d_model, fp, nav_dense, aspect, dt_star


def _select_trainable_params(backbone: DCSVFFlowPolicy, param_scope: str) -> list[nn.Parameter]:
    for p in backbone.parameters():
        p.requires_grad_(False)
    if param_scope == "full":
        for p in backbone.parameters():
            p.requires_grad_(True)
    elif param_scope == "film_head":
        # Adapt Pi-FiLM modulation, aux embedding, fusion layer, and action head (keep spatial CNN frozen)
        for name, p in backbone.named_parameters():
            if any(k in name for k in ("aux_net", "geo_film", "geo_norm", "fuse", "bc_head")):
                p.requires_grad_(True)
    elif param_scope == "head_only":
        for name, p in backbone.named_parameters():
            if any(k in name for k in ("geo_film", "bc_head")):
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown param_scope: {param_scope}")
    return [p for p in backbone.parameters() if p.requires_grad]


def _init_worker(backend: str):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure(backend)


# =============================================================================
# Mode 1: Autonomous S2->S1 Safe Self-Distillation (Zero External Oracle!)
# =============================================================================


def _collect_self_distill_worker(job: dict) -> dict:
    specs = job["specs"]
    ckpt_path = job["ckpt_path"]
    teacher_kind = job["teacher_kind"]
    seeds = job["seeds"]
    horizon = job["horizon"]

    pol_u = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu") if teacher_kind != "cold_guided" else None
    ep_records = []
    tot_steps = tot_succ = tot_coll = tot_to = tot_s2 = 0

    for idx, s in enumerate(seeds):
        spec = specs[idx % len(specs)]
        env, base = _make_env_from_spec(spec)
        ctrl = UnifiedScaleFreeController(
            pol_u,
            mppi_config=ScaleFreeMPPIConfig(horizon=horizon, n_samples=64, n_iters=2),
            seed=s,
            use_guidance=True,
            use_warm_start=(pol_u is not None),
            use_dyn_screen=True,
            use_vor_gate=(teacher_kind == "vfg_full"),
            use_learned_frontier=(teacher_kind == "vfg_full"),
            enable_goal_lead=True,
        )
        est_pol = local_estimator(spec["vel_mode"])
        est_flt = local_estimator(spec["vel_mode"])
        prev_u = np.zeros(2, dtype=float)
        fields, auxs, acts, is_s2_list = [], [], [], []
        ep_coll = False
        outcome = "timeout"
        try:
            np.random.seed(s)
            random.seed(s)
            if spec["suite"] == "schema3":
                env.reset(seed=s)
            else:
                env.reset(seed=s, obstacle_num=base.obstacle_num, dynamic_goal=base.dynamic_goal)
            for _ in range(base.max_episode_steps):
                field, aux, d_model, fp, nav_dense, aspect, dt_star = _extract_dcsvf_obs(
                    base, prev_u, spec["vel_mode"], est_pol, est_flt, spec["transfer"]
                )
                obs_dict = {"field": field, "aux": aux}
                u_exec, used_s2 = ctrl.act(
                    obs_dict, d_model, fp, nav_dense,
                    aspect=aspect, min_linear_command=0.0, prev_u=prev_u, dt_star=dt_star,
                    force_s2=(teacher_kind == "cold_guided"),
                )
                u_fwd = np.array([np.clip(float(u_exec[0]), 0.0, 1.0), np.clip(float(u_exec[1]), -1.0, 1.0)], dtype=np.float32)
                fields.append(field)
                auxs.append(aux)
                acts.append(u_fwd)
                is_s2_list.append(1.0 if used_s2 else 0.0)
                tot_s2 += int(used_s2)
                prev_u = u_fwd.astype(float)
                act_env = normalize_action(u_fwd[0] * MAX_VELOCITY, u_fwd[1] * MAX_ANGULAR_VELOCITY)
                _, _, term, trunc, info = env.step(act_env)
                tot_steps += 1
                if spec["suite"] == "schema3":
                    ep_coll |= bool(info.get("collision", False))
                if term or trunc:
                    if spec["suite"] == "schema3":
                        if info.get("is_success", False):
                            outcome = "success"
                        elif ep_coll:
                            outcome = "collision"
                        else:
                            outcome = "timeout"
                    else:
                        if trunc:
                            outcome = "collision"
                        elif info.get("is_success", False):
                            outcome = "success"
                        else:
                            outcome = "timeout"
                    break
        finally:
            env.close()

        if outcome == "success":
            tot_succ += 1
            keep_n = len(acts)
        elif outcome == "collision":
            tot_coll += 1
            keep_n = 0  # Strictly exclude crashed episodes from imitation labels!
        else:
            tot_to += 1
            keep_n = 0

        if keep_n > 0:
            # Build exact future 8-step executed action chunks (huber-imitated by S1 backbone)
            act_arr = np.asarray(acts[:keep_n], dtype=np.float32)
            chunks = np.zeros((keep_n, horizon, 2), dtype=np.float32)
            for t in range(keep_n):
                for h in range(horizon):
                    chunks[t, h] = act_arr[min(t + h, keep_n - 1)]
            weights = np.where(np.asarray(is_s2_list[:keep_n]) > 0.5, 2.5, 1.0).astype(np.float32)
            ep_records.append(
                (
                    np.asarray(fields[:keep_n], dtype=np.float32),
                    np.asarray(auxs[:keep_n], dtype=np.float32),
                    chunks,
                    weights,
                )
            )
    return dict(
        episodes=ep_records,
        total_steps=tot_steps,
        success=tot_succ,
        collision=tot_coll,
        timeout=tot_to,
        s2_steps=tot_s2,
    )


def run_distill_mode(args):
    specs = REGIME_SPECS[args.regime]
    max_eps = max(args.budgets)
    seeds = list(range(args.train_seed_start, args.train_seed_start + max_eps))
    t_col0 = perf_counter()

    # Collect autonomously in parallel across workers (zero external oracle!)
    per_w = np.array_split(seeds, min(args.workers, len(seeds)))
    jobs = [
        dict(specs=specs, ckpt_path=str(args.meta_ckpt), teacher_kind=args.teacher_kind, seeds=arr.tolist(), horizon=8)
        for arr in per_w if len(arr) > 0
    ]
    ep_pool = []
    tot_steps = tot_succ = tot_coll = tot_to = tot_s2 = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.backend,)) as pool:
        for res in pool.map(_collect_self_distill_worker, jobs):
            ep_pool.extend(res["episodes"])
            tot_steps += res["total_steps"]
            tot_succ += res["success"]
            tot_coll += res["collision"]
            tot_to += res["timeout"]
            tot_s2 += res["s2_steps"]
    collect_wall = perf_counter() - t_col0
    print(
        f"[DISTILL-COLLECT regime={args.regime}] collected {max_eps} eps ({tot_steps} steps, "
        f"SR={tot_succ}/{max_eps}, CR={tot_coll}/{max_eps}, S2={100*tot_s2/max(1,tot_steps):.1f}%) "
        f"kept {len(ep_pool)} clean eps in {collect_wall:.1f}s",
        flush=True,
    )

    anchor_npz = None
    if args.anchor_buffer is not None and args.anchor_buffer.is_file() and args.anchor_frac > 0:
        raw = np.load(args.anchor_buffer)
        anchor_npz = dict(sp=raw["sp"], aux=raw["aux"], act=raw["act"])

    args.out.mkdir(parents=True, exist_ok=True)
    cost_log = dict(
        mode="distill",
        regime=args.regime,
        meta_ckpt=str(args.meta_ckpt),
        param_scope=args.param_scope,
        anchor_frac=args.anchor_frac,
        init=args.init,
        collect_max_eps=max_eps,
        collect_total_steps=tot_steps,
        collect_success=tot_succ,
        collect_collision=tot_coll,
        collect_timeout=tot_to,
        collect_wall_s=round(collect_wall, 2),
        runs={},
    )

    for b in sorted(args.budgets):
        n_clean = max(1, min(len(ep_pool), int(round(b * (len(ep_pool) / max(1, max_eps))))))
        sub = ep_pool[:n_clean]
        sp_tgt = np.concatenate([e[0] for e in sub], axis=0)
        aux_tgt = np.concatenate([e[1] for e in sub], axis=0)
        act_tgt = np.concatenate([e[2] for e in sub], axis=0)
        w_tgt = np.concatenate([e[3] for e in sub], axis=0)
        est_steps_b = int(round(tot_steps * (b / max(1, max_eps))))
        est_coll_b = int(round(tot_coll * (b / max(1, max_eps))))
        est_col_s_b = collect_wall * (b / max(1, max_eps))

        t_tr0 = perf_counter()
        torch.manual_seed(args.seed + b)
        np.random.seed(args.seed + b)
        model = UnifiedDCSVFPolicy.load(args.meta_ckpt, device=args.device)
        if args.init == "scratch":
            bb_old = model.backbone
            model.backbone = DCSVFFlowPolicy(
                encoding=bb_old.encoding, horizon=bb_old.horizon, cond_dim=bb_old.cond_dim,
                hidden_dim=bb_old.hidden_dim, n_blocks=bb_old.n_blocks, policy_type=bb_old.policy_type,
                scan_size=bb_old.scan_size, use_far_polar=bb_old.use_far_polar, polar_bins=bb_old.polar_bins,
                polar_max_range=bb_old.polar_max_range, use_film=bb_old.use_film, context_route=bb_old.context_route,
            ).to(args.device)
            model.backbone.set_aux_stats(aux_tgt.mean(0), aux_tgt.std(0))
        model.invalidate_cache()
        bb = model.backbone.train()
        trainable = _select_trainable_params(bb, "full" if args.init == "scratch" else args.param_scope)
        n_trainable = sum(p.numel() for p in trainable)

        if anchor_npz is not None and args.init != "scratch":
            n_anc = max(128, int(round(len(sp_tgt) * args.anchor_frac / max(1e-6, 1.0 - args.anchor_frac))))
            rng = np.random.default_rng(args.seed + 77 + b)
            ia = rng.choice(len(anchor_npz["sp"]), size=n_anc, replace=(n_anc > len(anchor_npz["sp"])))
            sp_mix = np.concatenate([sp_tgt, anchor_npz["sp"][ia]], axis=0)
            aux_mix = np.concatenate([aux_tgt, anchor_npz["aux"][ia]], axis=0)
            act_mix = np.concatenate([act_tgt, anchor_npz["act"][ia]], axis=0)
            w_mix = np.concatenate([w_tgt, np.ones(n_anc, dtype=np.float32)], axis=0)
        else:
            sp_mix, aux_mix, act_mix, w_mix = sp_tgt, aux_tgt, act_tgt, w_tgt

        ds = TensorDataset(
            torch.from_numpy(sp_mix), torch.from_numpy(aux_mix),
            torch.from_numpy(act_mix), torch.from_numpy(w_mix),
        )
        bs = min(256, max(32, len(sp_mix) // 4))
        loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=(len(sp_mix) > bs))
        steps_total = args.grad_steps if args.grad_steps > 0 else (600 if args.init == "meta" else 1500)
        lr = args.lr if args.init == "meta" else max(args.lr, 8e-4)
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps_total), eta_min=lr * 0.05)
        ema_bb = copy.deepcopy(bb).eval().requires_grad_(False)

        it = iter(loader)
        last_loss = 0.0
        for step_i in range(1, steps_total + 1):
            try:
                sp_b, aux_b, act_b, w_b = next(it)
            except StopIteration:
                it = iter(loader)
                sp_b, aux_b, act_b, w_b = next(it)
            sp_b = sp_b.to(args.device)
            aux_b = aux_b.to(args.device)
            act_b = act_b.to(args.device).reshape(-1, bb.act_dim)
            w_b = w_b.to(args.device)
            opt.zero_grad(set_to_none=True)
            pred = bb.predict_bc(sp_b, aux_b, None)
            # Weighted Huber loss emphasizing step-0 immediate control and S2 rescues
            per_dim = F.smooth_l1_loss(pred, act_b, beta=0.1, reduction="none")
            dim_w = torch.ones(bb.act_dim, device=args.device)
            dim_w[:2] = 2.0
            loss = ((per_dim * dim_w[None, :]).mean(dim=1) * w_b).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema_bb.parameters(), bb.parameters()):
                    pe.mul_(0.98).add_(p, alpha=0.02)
            last_loss = float(loss.item())

        model.backbone = ema_bb.cpu().eval()
        model.invalidate_cache()
        train_wall = perf_counter() - t_tr0
        ckpt_out = args.out / f"distill_{args.init}_{args.param_scope}_{b}ep.pt"
        model.save(ckpt_out)
        cost_log["runs"][f"{b}ep"] = dict(
            ckpt=str(ckpt_out),
            episodes=b,
            clean_episodes_used=n_clean,
            samples=int(len(sp_tgt)),
            env_steps=est_steps_b,
            pct_of_sttrl_3M=round(100.0 * est_steps_b / STTRL_BUDGET_STEPS, 4),
            adapt_collisions=est_coll_b,
            trainable_params=int(n_trainable),
            collect_wall_s=round(est_col_s_b, 2),
            train_wall_s=round(train_wall, 2),
            total_wall_s=round(est_col_s_b + train_wall, 2),
            final_loss=round(last_loss, 5),
        )
        print(
            f"[DISTILL {args.init}/{args.param_scope} {b:3d}ep] steps={est_steps_b:6d} "
            f"({100*est_steps_b/STTRL_BUDGET_STEPS:.3f}% of STTRL) coll={est_coll_b} "
            f"col={est_col_s_b:.1f}s train={train_wall:.1f}s loss={last_loss:.5f} -> {ckpt_out.name}",
            flush=True,
        )

    (args.out / "cost_log.json").write_text(json.dumps(cost_log, indent=2) + "\n")
    print(f"Saved distill cost log -> {args.out / 'cost_log.json'}", flush=True)


# =============================================================================
# Mode 2: Safe-Gated Fast RL Fine-Tuning (Meta-Prior + PPO-KL + Physics Filter)
# =============================================================================


class DCSVFActorCritic(nn.Module):
    """Wraps UnifiedDCSVFPolicy backbone as a Gaussian PPO Actor-Critic over step-0 (v*, w*)."""

    def __init__(self, backbone: DCSVFFlowPolicy, init_log_std: tuple[float, float] = (-1.6, -1.4)):
        super().__init__()
        self.backbone = backbone
        self.log_std = nn.Parameter(torch.tensor(init_log_std, dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(backbone.cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_mean_value(self, sp: torch.Tensor, aux: torch.Tensor):
        bb = self.backbone
        cond = bb.encode(sp, aux, obs_polar=None)
        chunk = bb.bc_head(cond)  # (B, 2*H) in (-1, 1)
        # Match UnifiedDCSVFPolicy.propose_chunk directly: step-0 v* is clamped to [0, 1]
        mean = torch.cat([chunk[:, 0:1].clamp(0.0, 1.0), chunk[:, 1:2]], dim=-1)
        # Detach cond into critic so heterogeneous multi-task value regression never warps Pi-FiLM
        val = self.critic(cond.detach()).squeeze(-1)
        return mean, chunk, val

    def evaluate_actions(self, sp: torch.Tensor, aux: torch.Tensor, actions: torch.Tensor):
        mean, chunk, val = self.forward_mean_value(sp, aux)
        std = self.log_std.clamp(-3.2, -0.3).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val, mean, chunk


def run_ppo_mode(args):
    specs = REGIME_SPECS[args.regime]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_model = UnifiedDCSVFPolicy.load(args.meta_ckpt, device=args.device)
    bb = copy.deepcopy(base_model.backbone)
    if args.mode == "scratch_ppo":
        bb = DCSVFFlowPolicy(
            encoding=bb.encoding, horizon=bb.horizon, cond_dim=bb.cond_dim,
            hidden_dim=bb.hidden_dim, n_blocks=bb.n_blocks, policy_type=bb.policy_type,
            scan_size=bb.scan_size, use_far_polar=bb.use_far_polar, polar_bins=bb.polar_bins,
            polar_max_range=bb.polar_max_range, use_film=bb.use_film, context_route=bb.context_route,
        ).to(args.device)
        bb.aux_mean.copy_(base_model.backbone.aux_mean)
        bb.aux_std.copy_(base_model.backbone.aux_std)

    # Frozen reference copy of meta-prior for KL/behavioral anchor regularization
    meta_ref = copy.deepcopy(base_model.backbone).to(args.device).eval().requires_grad_(False)
    bb_kwargs = dict(
        encoding=bb.encoding, horizon=bb.horizon, cond_dim=bb.cond_dim,
        hidden_dim=bb.hidden_dim, n_blocks=bb.n_blocks, policy_type=bb.policy_type,
        scan_size=bb.scan_size, use_far_polar=bb.use_far_polar, polar_bins=bb.polar_bins,
        polar_max_range=bb.polar_max_range, use_film=bb.use_film, context_route=bb.context_route,
    )

    init_std = (-1.6, -1.4) if args.mode == "safe_ppo" else (-0.8, -0.8)
    ac = DCSVFActorCritic(bb, init_log_std=init_std).to(args.device)

    actor_params = _select_trainable_params(ac.backbone, "full" if args.mode == "scratch_ppo" else args.param_scope)
    n_trainable_actor = sum(p.numel() for p in actor_params)
    critic_lr_base = max(args.lr * 3.0, 6e-4)
    opt = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": args.lr},
            {"params": [ac.log_std], "lr": args.lr * 0.5},
            {"params": list(ac.critic.parameters()), "lr": critic_lr_base},
        ],
        weight_decay=1e-4,
    )
    ema_bb = copy.deepcopy(ac.backbone).to(args.device).eval().requires_grad_(False)
    # Per-step weights over the 8-step proposal chunk (16 dims: v0,w0,...,v7,w7)
    step_w = torch.tensor([2.0, 1.0, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2], dtype=torch.float32, device=args.device)
    chunk_dim_w = step_w.repeat_interleave(2)
    chunk_dim_w = chunk_dim_w / chunk_dim_w.mean()

    args.out.mkdir(parents=True, exist_ok=True)
    save_milestones = sorted(args.step_budgets)
    max_steps = max(save_milestones)
    next_m_idx = 0

    total_steps = total_eps = total_succ = total_coll = total_to = total_interv = 0
    collect_wall_tot = train_wall_tot = 0.0
    cost_log = dict(
        mode=args.mode,
        regime=args.regime,
        meta_ckpt=str(args.meta_ckpt),
        param_scope="full" if args.mode == "scratch_ppo" else args.param_scope,
        safe_explore=bool(args.safe_explore),
        kl_coef=float(args.kl_coef),
        bc_weight=float(args.bc_weight),
        ema_decay=float(args.ema_decay),
        target_kl=float(args.target_kl),
        lr=float(args.lr),
        lr_min_frac=float(args.lr_min_frac),
        trainable_actor_params=int(n_trainable_actor),
        runs={},
    )

    rollout_round = 0
    steps_per_round = args.rollout_steps
    per_worker_steps = max(128, steps_per_round // args.workers)
    est_total_rounds = max(1, math.ceil(max_steps / max(1, per_worker_steps * args.workers)))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.backend,)) as pool:
        while total_steps < max_steps:
            rollout_round += 1
            # Smooth cosine LR decay across adaptation rounds
            prog_frac = min(1.0, (rollout_round - 1) / max(1, est_total_rounds))
            lr_mult = args.lr_min_frac + 0.5 * (1.0 - args.lr_min_frac) * (1.0 + math.cos(math.pi * prog_frac))
            opt.param_groups[0]["lr"] = args.lr * lr_mult
            opt.param_groups[1]["lr"] = args.lr * 0.5 * lr_mult
            opt.param_groups[2]["lr"] = critic_lr_base * (0.2 + 0.8 * lr_mult)

            t_c0 = perf_counter()
            bb_state_cpu = {k: v.detach().cpu().numpy() for k, v in ac.backbone.state_dict().items()}
            critic_state_cpu = {k: v.detach().cpu().numpy() for k, v in ac.critic.state_dict().items()}
            log_std_np = ac.log_std.detach().cpu().numpy().copy()

            jobs = [
                dict(
                    specs=specs,
                    bb_state=bb_state_cpu,
                    bb_kwargs=bb_kwargs,
                    log_std=log_std_np,
                    critic_state=critic_state_cpu,
                    n_steps=per_worker_steps,
                    seed_base=args.train_seed_start + rollout_round * 100 + w,
                    safe_explore=bool(args.safe_explore),
                    speed_bonus=float(args.speed_bonus),
                    prog_weight=float(args.prog_weight),
                )
                for w in range(args.workers)
            ]
            results = list(pool.map(_ppo_rollout_worker_direct, jobs))
            collect_wall_tot += perf_counter() - t_c0

            sp_b = np.concatenate([r["sp"] for r in results], axis=0)
            aux_b = np.concatenate([r["aux"] for r in results], axis=0)
            act_b = np.concatenate([r["act"] for r in results], axis=0)
            chunk_tgt_b = np.concatenate([r["chunk_tgt"] for r in results], axis=0)
            logp_old_b = np.concatenate([r["logp"] for r in results], axis=0)
            interv_b = np.concatenate([r["interv"] for r in results], axis=0)
            adv_b = np.concatenate([r["adv"] for r in results], axis=0)
            ret_b = np.concatenate([r["ret"] for r in results], axis=0)

            rd_steps = sum(r["steps"] for r in results)
            rd_eps = sum(r["episodes"] for r in results)
            rd_succ = sum(r["success"] for r in results)
            rd_coll = sum(r["collision"] for r in results)
            rd_to = sum(r["timeout"] for r in results)
            rd_interv = sum(r["safe_interventions"] for r in results)

            total_steps += rd_steps
            total_eps += rd_eps
            total_succ += rd_succ
            total_coll += rd_coll
            total_to += rd_to
            total_interv += rd_interv

            # Normalize advantages cleanly
            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            t_u0 = perf_counter()
            ds = TensorDataset(
                torch.from_numpy(sp_b), torch.from_numpy(aux_b), torch.from_numpy(act_b),
                torch.from_numpy(chunk_tgt_b), torch.from_numpy(logp_old_b),
                torch.from_numpy(adv_b), torch.from_numpy(ret_b), torch.from_numpy(interv_b),
            )
            loader = DataLoader(ds, batch_size=256, shuffle=True)
            ac.train()
            # Warm-up critic on round 1 (detached cond keeps meta-prior untouched!)
            if rollout_round == 1 and args.mode == "safe_ppo":
                for _ in range(4):
                    for sp_t, aux_t, _, _, _, _, ret_t, _ in loader:
                        sp_t, aux_t, ret_t = sp_t.to(args.device), aux_t.to(args.device), ret_t.to(args.device)
                        _, _, v_pred = ac.forward_mean_value(sp_t, aux_t)
                        v_loss = F.smooth_l1_loss(v_pred, ret_t, beta=1.0)
                        opt.zero_grad(set_to_none=True)
                        v_loss.backward()
                        torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                        opt.step()

            pg_loss_val = vf_loss_val = bc_loss_val = kl_val = approx_kl_last = 0.0
            n_upd = 0
            for ep_i in range(args.ppo_epochs):
                ep_kl_sum = 0.0
                ep_kl_n = 0
                for sp_t, aux_t, act_t, ctgt_t, old_lp_t, adv_t, ret_t, int_t in loader:
                    sp_t = sp_t.to(args.device)
                    aux_t = aux_t.to(args.device)
                    act_t = act_t.to(args.device)
                    ctgt_t = ctgt_t.to(args.device)
                    old_lp_t = old_lp_t.to(args.device)
                    adv_t = adv_t.to(args.device)
                    ret_t = ret_t.to(args.device)
                    int_t = int_t.to(args.device)

                    new_lp, ent, val, mean, chunk = ac.evaluate_actions(sp_t, aux_t, act_t)
                    on_pol = (int_t < 0.5).float()
                    off_pol = (int_t >= 0.5).float()

                    # On-policy clipped PPO loss (strictly masked to non-intervened actions)
                    log_ratio = (new_lp - old_lp_t).clamp(-5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_t
                    surr2 = ratio.clamp(1.0 - 0.16, 1.0 + 0.16) * adv_t
                    pg_loss = (-torch.min(surr1, surr2) * on_pol).sum() / on_pol.sum().clamp_min(1.0)
                    with torch.no_grad():
                        mb_kl = (((ratio - 1.0) - log_ratio) * on_pol).sum() / on_pol.sum().clamp_min(1.0)
                        ep_kl_sum += float(mb_kl.item())
                        ep_kl_n += 1

                    # Full 8-step S2-Chunk DAgger supervision on safety-rescued steps
                    # (sharpens BOTH Pure S1 step-0 AND System-2 VFG 8-step warm-start!)
                    if off_pol.sum() > 0:
                        per_dim = F.smooth_l1_loss(chunk, ctgt_t, beta=0.1, reduction="none")
                        bc_rescue = ((per_dim * chunk_dim_w[None, :]).mean(dim=-1) * off_pol).sum() / off_pol.sum()
                    else:
                        bc_rescue = torch.zeros((), device=args.device)

                    vf_loss = 0.5 * F.smooth_l1_loss(val, ret_t, beta=1.0)
                    ent_loss = -0.003 * (ent * on_pol).sum() / on_pol.sum().clamp_min(1.0)

                    # Soft meta-prior anchor (keeps out-of-distribution generalization intact)
                    kl_loss = torch.zeros((), device=args.device)
                    if args.mode == "safe_ppo" and args.kl_coef > 0:
                        with torch.no_grad():
                            ref_chunk = meta_ref.predict_bc(sp_t, aux_t, None)
                        kl_step0 = F.mse_loss(chunk[:, :2], ref_chunk[:, :2])
                        kl_tail = F.mse_loss(chunk[:, 2:], ref_chunk[:, 2:])
                        kl_loss = (0.25 * args.kl_coef) * kl_step0 + (0.5 * args.kl_coef) * kl_tail

                    loss = pg_loss + float(args.bc_weight) * bc_rescue + vf_loss + ent_loss + kl_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.7)
                    opt.step()

                    if args.ema_decay > 0.0:
                        with torch.no_grad():
                            for pe, p in zip(ema_bb.parameters(), ac.backbone.parameters()):
                                pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

                    pg_loss_val += float(pg_loss.item())
                    vf_loss_val += float(vf_loss.item())
                    bc_loss_val += float(bc_rescue.item())
                    kl_val += float(kl_loss.item())
                    n_upd += 1

                approx_kl_last = ep_kl_sum / max(1, ep_kl_n)
                if args.target_kl > 0.0 and approx_kl_last > 1.5 * args.target_kl and ep_i >= 0:
                    break
            train_wall_tot += perf_counter() - t_u0

            print(
                f"[{args.mode} r={rollout_round:2d}] steps={total_steps:6d}/{max_steps} "
                f"({100*total_steps/STTRL_BUDGET_STEPS:.3f}% STTRL) lr={opt.param_groups[0]['lr']:.1e} | "
                f"rd_SR={rd_succ}/{rd_eps} rd_CR={rd_coll}/{rd_eps} cum_CR={total_coll} interv={rd_interv} | "
                f"pg={pg_loss_val/max(1,n_upd):.4f} bc={bc_loss_val/max(1,n_upd):.4f} "
                f"vf={vf_loss_val/max(1,n_upd):.4f} akl={approx_kl_last:.4f} "
                f"wall={collect_wall_tot+train_wall_tot:.1f}s",
                flush=True,
            )

            while next_m_idx < len(save_milestones) and total_steps >= save_milestones[next_m_idx]:
                m_steps = save_milestones[next_m_idx]
                next_m_idx += 1
                tag = f"{m_steps // 1000}k"
                ckpt_out = args.out / f"{args.mode}_{args.param_scope}_{tag}.pt"
                src_bb = ema_bb if args.ema_decay > 0.0 else ac.backbone
                bb_copy = copy.deepcopy(src_bb).cpu().eval()
                u_save = UnifiedDCSVFPolicy.load(args.meta_ckpt, device="cpu")
                u_save.backbone.load_state_dict(bb_copy.state_dict())
                u_save.backbone.eval()
                u_save.invalidate_cache()
                u_save.save(ckpt_out)
                cost_log["runs"][tag] = dict(
                    ckpt=str(ckpt_out),
                    env_steps=int(total_steps),
                    env_episodes=int(total_eps),
                    pct_of_sttrl_3M=round(100.0 * total_steps / STTRL_BUDGET_STEPS, 4),
                    adapt_successes=int(total_succ),
                    adapt_collisions=int(total_coll),
                    adapt_timeouts=int(total_to),
                    safety_interventions=int(total_interv),
                    trainable_actor_params=int(n_trainable_actor),
                    collect_wall_s=round(collect_wall_tot, 2),
                    train_wall_s=round(train_wall_tot, 2),
                    total_wall_s=round(collect_wall_tot + train_wall_tot, 2),
                )
                print(f"  -> Saved milestone {tag} => {ckpt_out.name}", flush=True)

    (args.out / "cost_log.json").write_text(json.dumps(cost_log, indent=2) + "\n")
    print(f"Saved PPO cost log -> {args.out / 'cost_log.json'}", flush=True)


def _ppo_rollout_worker_direct(job: dict) -> dict:
    """Worker matching direct `bc_head(cond)[:, 0:2]` semantics of UnifiedDCSVFPolicy."""
    specs = job["specs"]
    state_dict_bb = job["bb_state"]
    bb_kwargs = job["bb_kwargs"]
    log_std = np.asarray(job["log_std"], dtype=np.float32)
    critic_state = job["critic_state"]
    n_steps_target = job["n_steps"]
    seed_base = job["seed_base"]
    safe_explore = job["safe_explore"]
    speed_bonus = job["speed_bonus"]

    bb = DCSVFFlowPolicy(**bb_kwargs)
    bb.load_state_dict({k: torch.from_numpy(v) for k, v in state_dict_bb.items()})
    bb.eval()
    ac = DCSVFActorCritic(bb)
    ac.critic.load_state_dict({k: torch.from_numpy(v) for k, v in critic_state.items()})
    ac.log_std.data.copy_(torch.from_numpy(log_std))
    ac.eval()

    rng = np.random.default_rng(seed_base)
    std_np = np.exp(np.clip(log_std, -3.2, -0.3))
    pol_u = UnifiedDCSVFPolicy(bb, None) if safe_explore else None

    obs_sp, obs_aux, act_list, chunk_tgt_list, logp_list, rew_list, val_list, done_list, interv_list = (
        [], [], [], [], [], [], [], [], []
    )
    ep_count = ep_succ = ep_coll = ep_to = safe_interventions = 0
    ep_idx = 0

    while len(rew_list) < n_steps_target:
        spec = specs[(seed_base + ep_idx) % len(specs)]
        s = seed_base * 1000 + ep_idx
        ep_idx += 1
        env, base = _make_env_from_spec(spec)
        est_pol = local_estimator(spec["vel_mode"])
        est_flt = local_estimator(spec["vel_mode"])
        prev_u = np.zeros(2, dtype=float)
        safety_ctrl = (
            UnifiedScaleFreeController(
                pol_u,
                mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
                seed=s,
                use_guidance=True,
                use_warm_start=True,
                use_dyn_screen=True,
                use_vor_gate=False,
                use_learned_frontier=False,
                enable_goal_lead=True,
            )
            if safe_explore
            else None
        )
        ep_coll_flag = False
        ep_finished = False
        outcome = "timeout"
        last_bootstrap_val = 0.0
        prev_subgoal_dist_L: float | None = None
        try:
            np.random.seed(s)
            random.seed(s)
            if spec["suite"] == "schema3":
                env.reset(seed=s)
            else:
                env.reset(seed=s, obstacle_num=base.obstacle_num, dynamic_goal=base.dynamic_goal)

            for _ in range(base.max_episode_steps):
                field, aux, d_model, fp, nav_dense, aspect, dt_star = _extract_dcsvf_obs(
                    base, prev_u, spec["vel_mode"], est_pol, est_flt, spec["transfer"]
                )
                cur_dist_L = float(np.linalg.norm(nav_dense.goal))
                with torch.no_grad():
                    sp_t = torch.from_numpy(field).unsqueeze(0)
                    aux_t = torch.from_numpy(aux).unsqueeze(0)
                    cond = bb.encode(sp_t, aux_t, obs_polar=None)
                    chunk = bb.bc_head(cond)
                    mean_np = np.array(
                        [float(chunk[0, 0].clamp(0.0, 1.0).item()), float(chunk[0, 1].item())],
                        dtype=np.float32,
                    )
                    val_f = float(ac.critic(cond)[0, 0].item())

                u_samp = mean_np + rng.normal(0.0, std_np)
                u_exec = np.array([np.clip(u_samp[0], 0.0, 1.0), np.clip(u_samp[1], -1.0, 1.0)], dtype=np.float32)

                intervened = False
                chunk_tgt_flat = np.zeros(bb.act_dim, dtype=np.float32)
                if safe_explore:
                    unsafe = not accepts(field, u_exec, nav_dense, margin=0.045)
                    # Also screen against dense moving-obstacle rays & close static clearances so exploration stays safe!
                    if (not unsafe) and len(nav_dense.points) > 0:
                        pts_d = np.linalg.norm(nav_dense.points, axis=-1)
                        is_dyn_sc = not spec.get("is_static", True)
                        if is_dyn_sc or float(np.min(pts_d)) <= 1.6:
                            _, brk_interv, mb_clr = safety_ctrl.mppi.certify_action_with_brake(
                                d_model, fp, nav_dense, u_exec, dt_sim_star=dt_star, min_linear_command=0.0
                            )
                            if brk_interv or mb_clr < (0.04 if is_dyn_sc else 0.02):
                                unsafe = True
                    if unsafe:
                        intervened = True
                        safe_interventions += 1
                        u_safe, _ = safety_ctrl.act(
                            {"field": field, "aux": aux}, d_model, fp, nav_dense,
                            aspect=aspect, min_linear_command=0.0, prev_u=prev_u, dt_star=dt_star,
                            force_s2=True,
                        )
                        u_exec = np.array([np.clip(u_safe[0], 0.0, 1.0), np.clip(u_safe[1], -1.0, 1.0)], dtype=np.float32)
                        # Extract full 8-step S2 safe trajectory chunk for multi-step DAgger supervision
                        if safety_ctrl.prev_seq is not None and safety_ctrl.prev_seq.shape == (bb.horizon, 2):
                            c_safe = np.vstack([u_exec[None, :], safety_ctrl.prev_seq[:-1]]).astype(np.float32)
                        else:
                            c_safe = np.repeat(u_exec[None, :], bb.horizon, axis=0).astype(np.float32)
                        c_safe[:, 0] = np.clip(c_safe[:, 0], 0.0, 1.0)
                        c_safe[:, 1] = np.clip(c_safe[:, 1], -1.0, 1.0)
                        chunk_tgt_flat = c_safe.reshape(-1)

                logp_f = float(
                    -0.5 * np.sum(((u_exec - mean_np) / std_np) ** 2 + 2.0 * np.log(std_np) + math.log(2.0 * math.pi))
                )
                act_env = normalize_action(float(u_exec[0]) * MAX_VELOCITY, float(u_exec[1]) * MAX_ANGULAR_VELOCITY)
                _, env_rew, term, trunc, info = env.step(act_env)
                prev_u = u_exec.astype(float)

                # Scale-free dimensionless progress toward current (sub)goal + native Zhou reward + collision aversion
                tgt_after = getattr(base, "sub_goal", base.goal)
                next_dist_L = float(np.hypot(tgt_after.x - base.robot.x, tgt_after.y - base.robot.y)) / float(base.robot_length)
                prog_L = float(np.clip(cur_dist_L - next_dist_L, -0.5, 0.5))
                is_coll_step = bool(info.get("collision", False)) if spec["suite"] == "schema3" else bool(trunc)
                r_shaped = (
                    float(env_rew)
                    + float(job["prog_weight"]) * prog_L
                    - float(speed_bonus)
                    - (0.04 if intervened else 0.0)
                    - (3.0 if is_coll_step else 0.0)
                )
                if spec["suite"] == "schema3":
                    ep_coll_flag |= bool(info.get("collision", False))

                done = bool(term or trunc)
                obs_sp.append(field)
                obs_aux.append(aux)
                act_list.append(u_exec)
                chunk_tgt_list.append(chunk_tgt_flat)
                logp_list.append(logp_f)
                rew_list.append(r_shaped)
                val_list.append(val_f)
                done_list.append(1.0 if done else 0.0)
                interv_list.append(1.0 if intervened else 0.0)

                if done:
                    ep_finished = True
                    if spec["suite"] == "schema3":
                        if info.get("is_success", False):
                            outcome = "success"
                        elif ep_coll_flag:
                            outcome = "collision"
                        else:
                            outcome = "timeout"
                    else:
                        if trunc:
                            outcome = "collision"
                        elif info.get("is_success", False):
                            outcome = "success"
                        else:
                            outcome = "timeout"
                    break
                if len(rew_list) >= n_steps_target:
                    # Mid-episode rollout cutoff: bootstrap final value cleanly
                    last_bootstrap_val = val_f
                    break
        finally:
            env.close()

        if ep_finished:
            ep_count += 1
            if outcome == "success":
                ep_succ += 1
            elif outcome == "collision":
                ep_coll += 1
            else:
                ep_to += 1

    n = len(rew_list)
    rews = np.asarray(rew_list, dtype=np.float32)
    vals = np.asarray(val_list, dtype=np.float32)
    dones = np.asarray(done_list, dtype=np.float32)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        if t == n - 1:
            next_val = 0.0 if dones[t] > 0.5 else last_bootstrap_val
        else:
            next_val = 0.0 if dones[t] > 0.5 else vals[t + 1]
        next_nonterm = 1.0 - dones[t]
        delta = rews[t] + 0.99 * next_val * next_nonterm - vals[t]
        last_gae = delta + 0.99 * 0.95 * next_nonterm * last_gae
        adv[t] = last_gae
    rets = adv + vals

    return dict(
        sp=np.asarray(obs_sp, dtype=np.float32),
        aux=np.asarray(obs_aux, dtype=np.float32),
        act=np.asarray(act_list, dtype=np.float32),
        chunk_tgt=np.asarray(chunk_tgt_list, dtype=np.float32),
        logp=np.asarray(logp_list, dtype=np.float32),
        interv=np.asarray(interv_list, dtype=np.float32),
        adv=adv,
        ret=rets,
        steps=n,
        episodes=ep_count,
        success=ep_succ,
        collision=ep_coll,
        timeout=ep_to,
        safe_interventions=safe_interventions,
    )


def main():
    p = argparse.ArgumentParser(description="Ultra-Fast Safe Meta-Fine-Tuning on Zhou's MagRobotNavGym")
    p.add_argument("--mode", choices=("distill", "safe_ppo", "scratch_ppo"), required=True)
    p.add_argument("--regime", choices=list(REGIME_SPECS.keys()), default="all_9_stress")
    p.add_argument("--meta-ckpt", type=Path, default=REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt")
    p.add_argument("--param-scope", choices=("full", "film_head", "head_only"), default="film_head")
    p.add_argument("--init", choices=("meta", "scratch"), default="meta")
    p.add_argument("--teacher-kind", choices=("vfg_analytic", "vfg_full", "cold_guided"), default="vfg_analytic")
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50], help="Episode budgets for distill mode")
    p.add_argument("--step-budgets", type=int, nargs="+", default=[5000, 15000, 30000, 60000], help="Env step budgets for PPO mode")
    p.add_argument("--rollout-steps", type=int, default=2500, help="Env steps per PPO iteration")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--safe-explore", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--bc-weight", type=float, default=2.0, help="8-step S2-chunk DAgger weight on safety-rescued steps")
    p.add_argument("--ema-decay", type=float, default=0.985, help="Per-update EMA actor smoothing (0 disables EMA)")
    p.add_argument("--target-kl", type=float, default=0.025, help="PPO approx-KL early stop threshold (0 disables)")
    p.add_argument("--lr-min-frac", type=float, default=0.15, help="Cosine LR decay final multiplier")
    p.add_argument("--speed-bonus", type=float, default=0.008, help="Per-step time cost to encourage fast goal arrival")
    p.add_argument("--prog-weight", type=float, default=0.35, help="Dimensionless subgoal-closure progress reward weight")
    p.add_argument("--anchor-buffer", type=Path, default=REPO_ROOT / "runs" / "study" / "anchor.npz")
    p.add_argument("--anchor-frac", type=float, default=0.20)
    p.add_argument("--grad-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train-seed-start", type=int, default=50000)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--backend", choices=native.BACKENDS, default="compiled")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    if args.mode == "distill":
        run_distill_mode(args)
    else:
        run_ppo_mode(args)


if __name__ == "__main__":
    main()
