"""Ultra-Fast Safe Meta-Fine-Tuning (`Safe-PPO v3`) on AgileX Limo & Scout Mini (`FleetWorld`).

Identical `< 1 MB` `Pi-FiLM + Head` (`248,496` trainable params) adaptation algorithm
used on Zhou's 6 mm magnetic microrobot:
  - Critic `cond.detach()` (zero interference with pretrained Pi-FiLM representation)
  - Physics-gated safe exploration + full 8-step S2-chunk DAgger supervision
  - On-policy clipped PPO over non-intervened actions + approx-KL early stop
  - Cosine LR schedule + EMA actor smoothing + soft meta-prior anchor
  - Supports `safe_ppo`, `ungated` (`--no-safe-explore`), and `scratch_ppo` ablations!

Trains strictly on disjoint seeds (default `50000+` vs locked test seeds `960000+`)
and writes a full transparent `cost_log.json` (env steps, wall time, adaptation collisions,
safety interventions, trainable actor params).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_limo_scout_dcsvf import extract_fleet_dcsvf_obs, robot_drive_and_fp
from examples.fleet_scenarios import (
    CLEARANCE,
    HardwareMismatchPlant,
    SCENARIO_NAMES,
    load_fleet_world_module,
    make_fleet_scenario,
)
from scale_free_nav import ScaleFreeMPPIConfig, native
from scale_free_nav.flow_policy import DCSVFFlowPolicy
from scale_free_nav.study.field_policy import accepts
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController


def _select_trainable_params(backbone: DCSVFFlowPolicy, param_scope: str) -> list[nn.Parameter]:
    for p in backbone.parameters():
        p.requires_grad_(False)
    if param_scope == "full":
        for p in backbone.parameters():
            p.requires_grad_(True)
    elif param_scope == "film_head":
        for name, p in backbone.named_parameters():
            if any(k in name for k in ("aux_net", "geo_film", "geo_norm", "fuse", "bc_head")):
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown param_scope: {param_scope}")
    return [p for p in backbone.parameters() if p.requires_grad]


class FleetDCSVFActorCritic(nn.Module):
    """Gaussian PPO Actor-Critic over step-0 (v*, w*) with bidirectional linear bounds [min_v, 1]."""

    def __init__(self, backbone: DCSVFFlowPolicy, min_v_cmd: float, init_log_std: tuple[float, float] = (-1.6, -1.4)):
        super().__init__()
        self.backbone = backbone
        self.min_v_cmd = float(min_v_cmd)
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
        chunk = bb.bc_head(cond)
        mean = torch.cat([chunk[:, 0:1].clamp(self.min_v_cmd, 1.0), chunk[:, 1:2]], dim=-1)
        val = self.critic(cond.detach()).squeeze(-1)
        return mean, chunk, val

    def evaluate_actions(self, sp: torch.Tensor, aux: torch.Tensor, actions: torch.Tensor):
        mean, chunk, val = self.forward_mean_value(sp, aux)
        std = self.log_std.clamp(-3.2, -0.3).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val, mean, chunk


def _init_worker(backend: str):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure(backend)


def _fleet_rollout_worker(job: dict) -> dict:
    robot_key = job["robot_key"]
    scenarios = job["scenarios"]
    bb_state = job["bb_state"]
    bb_kwargs = job["bb_kwargs"]
    log_std = np.asarray(job["log_std"], dtype=np.float32)
    critic_state = job["critic_state"]
    min_v_cmd = float(job["min_v_cmd"])
    n_steps_target = int(job["n_steps"])
    seed_base = int(job["seed_base"])
    safe_explore = bool(job["safe_explore"])
    horizon = int(job["horizon"])
    clearance_m = float(job["clearance_m"])
    prog_weight = float(job["prog_weight"])
    speed_bonus = float(job["speed_bonus"])

    fw_mod, _ = load_fleet_world_module()
    bb = DCSVFFlowPolicy(**bb_kwargs)
    bb.load_state_dict({k: torch.from_numpy(v) for k, v in bb_state.items()})
    bb.eval()
    ac = FleetDCSVFActorCritic(bb, min_v_cmd=min_v_cmd)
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

    # Store per-agent trajectories cleanly so multi-robot dyn_crossing GAE is never interleaved!
    all_sp, all_aux, all_act, all_ctgt, all_lp, all_adv, all_ret, all_int = [], [], [], [], [], [], [], []
    tot_steps = 0

    while tot_steps < n_steps_target:
        sc = scenarios[(seed_base + ep_idx) % len(scenarios)]
        ep_seed = seed_base * 1000 + ep_idx
        ep_idx += 1
        pay = make_fleet_scenario(robot_key, sc, ep_seed)
        cfg = pay["cfg"]
        world = fw_mod.FleetWorld(cfg)
        plant = HardwareMismatchPlant(cfg["robots"], pay["hw_mismatch"])
        goals = np.asarray(cfg["goals"], dtype=float)
        n_rob = len(cfg["robots"])
        rob_meta = [robot_drive_and_fp(r) for r in cfg["robots"]]
        max_steps = int(cfg["simulation"]["max_steps"])

        safety_ctrls = []
        for i in range(n_rob):
            if safe_explore:
                sc_obj = UnifiedScaleFreeController(
                    pol_u,
                    mppi_config=ScaleFreeMPPIConfig(horizon=horizon, dt_star=0.24, n_samples=64, n_iters=2),
                    seed=ep_seed + 1009 * i,
                    margin=0.055,
                    use_guidance=True,
                    use_warm_start=True,
                    use_dyn_screen=True,
                    use_vor_gate=False,
                    use_learned_frontier=False,
                    enable_goal_lead=True,
                )
                sc_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
                safety_ctrls.append(sc_obj)
            else:
                safety_ctrls.append(None)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        # Per-robot rollout buffers
        buf = [
            dict(sp=[], aux=[], act=[], ctgt=[], lp=[], rew=[], val=[], done=[], interv=[], boot=0.0)
            for _ in range(n_rob)
        ]
        prev_latched = np.zeros(n_rob, dtype=bool)
        ep_finished = False
        outcome = "timeout"

        for _step in range(max_steps):
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            step_records = [None] * n_rob

            for i in range(n_rob):
                if world.goal_reached[i]:
                    nom_cmds[i] = np.zeros(2, dtype=float)
                    prev_us[i] = np.zeros(2, dtype=float)
                    continue

                spec = cfg["robots"][i]
                phys, fp, aspect, mv = rob_meta[i]
                field, aux, d_model, nav_dense, dt_star = extract_fleet_dcsvf_obs(
                    world, i, spec, phys, fp, aspect, mv, goals[i], prev_us[i],
                    clearance_m=clearance_m,
                )
                cur_dist_L = float(np.linalg.norm(nav_dense.goal))

                with torch.no_grad():
                    sp_t = torch.from_numpy(field).unsqueeze(0)
                    aux_t = torch.from_numpy(aux).unsqueeze(0)
                    cond = bb.encode(sp_t, aux_t, obs_polar=None)
                    chunk = bb.bc_head(cond)
                    mean_np = np.array(
                        [float(chunk[0, 0].clamp(mv, 1.0).item()), float(chunk[0, 1].item())],
                        dtype=np.float32,
                    )
                    val_f = float(ac.critic(cond)[0, 0].item())

                u_samp = mean_np + rng.normal(0.0, std_np)
                u_exec = np.array([np.clip(u_samp[0], mv, 1.0), np.clip(u_samp[1], -1.0, 1.0)], dtype=np.float32)

                intervened = False
                chunk_tgt_flat = np.zeros(bb.act_dim, dtype=np.float32)
                if safe_explore:
                    sctrl = safety_ctrls[i]
                    unsafe = not accepts(field, u_exec, nav_dense, margin=0.055)
                    # Anti-stall & dense clearance screen (mirrors UnifiedScaleFreeController)
                    if (not unsafe) and cur_dist_L > 0.25 and max(abs(float(u_exec[0])), abs(float(nav_dense.velocity[0]))) < 0.12:
                        unsafe = True
                    if (not unsafe) and len(nav_dense.points) > 0:
                        pts_d = np.linalg.norm(nav_dense.points, axis=-1)
                        if (n_rob > 1) or float(np.min(pts_d)) <= 1.8 or (pay["hw_mismatch"] is not None):
                            _, brk_interv, mb_clr = sctrl.mppi.certify_action_with_brake(
                                d_model, fp, nav_dense, u_exec, dt_sim_star=dt_star, min_linear_command=mv
                            )
                            if brk_interv or mb_clr < (0.09 if pay["hw_mismatch"] is not None else 0.035):
                                unsafe = True
                    if unsafe:
                        intervened = True
                        safe_interventions += 1
                        u_safe, _ = sctrl.act(
                            {"field": field, "aux": aux}, d_model, fp, nav_dense,
                            aspect=aspect, min_linear_command=mv, prev_u=prev_us[i], dt_star=dt_star,
                            force_s2=True,
                        )
                        u_exec = np.array([np.clip(u_safe[0], mv, 1.0), np.clip(u_safe[1], -1.0, 1.0)], dtype=np.float32)
                        if sctrl.prev_seq is not None and sctrl.prev_seq.shape[1] == 2:
                            # Align S2 plan horizon with backbone horizon (bb.horizon = 8)
                            tail = sctrl.prev_seq[: bb.horizon - 1]
                            if len(tail) < bb.horizon - 1:
                                tail = np.vstack([tail, np.repeat(tail[-1:], bb.horizon - 1 - len(tail), axis=0)])
                            c_safe = np.vstack([u_exec[None, :], tail]).astype(np.float32)
                        else:
                            c_safe = np.repeat(u_exec[None, :], bb.horizon, axis=0).astype(np.float32)
                        c_safe[:, 0] = np.clip(c_safe[:, 0], mv, 1.0)
                        c_safe[:, 1] = np.clip(c_safe[:, 1], -1.0, 1.0)
                        chunk_tgt_flat = c_safe.reshape(-1)

                logp_f = float(
                    -0.5 * np.sum(((u_exec - mean_np) / std_np) ** 2 + 2.0 * np.log(std_np) + math.log(2.0 * math.pi))
                )
                prev_us[i] = u_exec.astype(float)
                nom_cmds[i] = np.array([float(u_exec[0]) * phys.v_max, float(u_exec[1]) * phys.omega_max], dtype=float)
                step_records[i] = (field, aux, u_exec, chunk_tgt_flat, logp_f, val_f, intervened, cur_dist_L, phys.length)

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            coll_set = set(res["collision"])
            any_coll = len(coll_set) > 0
            all_arr = bool(world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001)
            done_world = any_coll or all_arr

            for i in range(n_rob):
                rec = step_records[i]
                if rec is None:
                    continue
                field, aux, u_exec, ctgt, logp_f, val_f, intervened, cur_dist_L, L_i = rec
                next_dist_L = float(np.linalg.norm(world.poses[i, :2] - goals[i, :2])) / L_i
                prog_L = float(np.clip(cur_dist_L - next_dist_L, -0.5, 0.5))
                newly_reached = bool(world.goal_reached[i] and (not prev_latched[i]))
                gap_i = float(res["minimum_gap"][i])
                clr_pen = 0.25 if gap_i < CLEARANCE else (0.05 if gap_i < CLEARANCE + 0.02 else 0.0)
                r_i = (
                    prog_weight * prog_L
                    - speed_bonus
                    - (0.04 if intervened else 0.0)
                    - clr_pen
                    + (3.0 if newly_reached else 0.0)
                    - (4.0 if (i in coll_set) else 0.0)
                )
                done_i = bool(done_world or newly_reached)
                b = buf[i]
                b["sp"].append(field)
                b["aux"].append(aux)
                b["act"].append(u_exec)
                b["ctgt"].append(ctgt)
                b["lp"].append(logp_f)
                b["rew"].append(r_i)
                b["val"].append(val_f)
                b["done"].append(1.0 if done_i else 0.0)
                b["interv"].append(1.0 if intervened else 0.0)
                b["boot"] = val_f
                tot_steps += 1

            prev_latched = world.goal_reached.copy()
            if done_world:
                ep_finished = True
                outcome = "collision" if any_coll else "success"
                break
            # Always finish the episode (do not cut off mid-corridor!) so every worker sees
            # both baffles of chicane_trap and the terminal +3.0 goal-arrival reward.

        if not ep_finished and _step + 1 >= max_steps:
            ep_finished = True
            outcome = "timeout"

        if ep_finished:
            ep_count += 1
            if outcome == "success":
                ep_succ += 1
            elif outcome == "collision":
                ep_coll += 1
            else:
                ep_to += 1

        # Compute GAE independently per robot trajectory
        ep_clean = 1.0 if (outcome == "success") else 0.0
        for b in buf:
            n = len(b["rew"])
            if n == 0:
                continue
            rews = np.asarray(b["rew"], dtype=np.float32)
            vals = np.asarray(b["val"], dtype=np.float32)
            dones = np.asarray(b["done"], dtype=np.float32)
            adv = np.zeros(n, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(n)):
                next_val = (0.0 if dones[t] > 0.5 else b["boot"]) if t == n - 1 else (0.0 if dones[t] > 0.5 else vals[t + 1])
                nt = 1.0 - dones[t]
                delta = rews[t] + 0.99 * next_val * nt - vals[t]
                last_gae = delta + 0.99 * 0.95 * nt * last_gae
                adv[t] = last_gae
            rets = adv + vals
            all_sp.append(np.asarray(b["sp"], dtype=np.float32))
            all_aux.append(np.asarray(b["aux"], dtype=np.float32))
            all_act.append(np.asarray(b["act"], dtype=np.float32))
            all_ctgt.append(np.asarray(b["ctgt"], dtype=np.float32))
            all_lp.append(np.asarray(b["lp"], dtype=np.float32))
            all_adv.append(adv)
            all_ret.append(rets)
            # Outcome-filtered S2-DAgger: only mark S2 rescues for imitation on collision-free successful
            # episodes so model-biased nominal S2 actions on mismatched hardware are never distilled!
            int_arr = np.asarray(b["interv"], dtype=np.float32)
            if job.get("outcome_filter_bc", True) and ep_clean < 0.5:
                # Keep PPO masked out on intervened steps (-1.0 sentinel -> neither on-pol PPO nor BC)
                int_arr = np.where(int_arr >= 0.5, -1.0, 0.0).astype(np.float32)
            all_int.append(int_arr)

    return dict(
        sp=np.concatenate(all_sp, axis=0),
        aux=np.concatenate(all_aux, axis=0),
        act=np.concatenate(all_act, axis=0),
        chunk_tgt=np.concatenate(all_ctgt, axis=0),
        logp=np.concatenate(all_lp, axis=0),
        interv=np.concatenate(all_int, axis=0),
        adv=np.concatenate(all_adv, axis=0),
        ret=np.concatenate(all_ret, axis=0),
        steps=tot_steps,
        episodes=ep_count,
        success=ep_succ,
        collision=ep_coll,
        timeout=ep_to,
        safe_interventions=safe_interventions,
    )


def main():
    p = argparse.ArgumentParser(description="Safe-PPO v3 fast adaptation on AgileX Limo & Scout Mini")
    p.add_argument("--robot", choices=("limo", "scout"), required=True)
    p.add_argument("--mode", choices=("safe_ppo", "scratch_ppo"), default="safe_ppo")
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIO_NAMES), default=list(SCENARIO_NAMES))
    p.add_argument("--meta-ckpt", type=Path, default=REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt")
    p.add_argument("--param-scope", choices=("full", "film_head"), default="film_head")
    p.add_argument("--step-budgets", type=int, nargs="+", default=[10000, 20000, 30000, 60000])
    p.add_argument("--rollout-steps", type=int, default=3600)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--safe-explore", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--outcome-filter-bc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--clearance-m", type=float, default=0.024)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--bc-weight", type=float, default=2.0)
    p.add_argument("--ema-decay", type=float, default=0.985)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-min-frac", type=float, default=0.15)
    p.add_argument("--prog-weight", type=float, default=0.40)
    p.add_argument("--speed-bonus", type=float, default=0.01)
    p.add_argument("--train-seed-start", type=int, default=50000)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--backend", choices=native.BACKENDS, default="compiled")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    from examples.fleet_scenarios import ROBOT_SPECS
    spec = ROBOT_SPECS[args.robot]
    min_v_cmd = float(spec["v_min"]) / float(spec["v_max"])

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

    meta_ref = copy.deepcopy(base_model.backbone).to(args.device).eval().requires_grad_(False)
    bb_kwargs = dict(
        encoding=bb.encoding, horizon=bb.horizon, cond_dim=bb.cond_dim,
        hidden_dim=bb.hidden_dim, n_blocks=bb.n_blocks, policy_type=bb.policy_type,
        scan_size=bb.scan_size, use_far_polar=bb.use_far_polar, polar_bins=bb.polar_bins,
        polar_max_range=bb.polar_max_range, use_film=bb.use_film, context_route=bb.context_route,
    )

    init_std = (-1.6, -1.4) if args.mode == "safe_ppo" else (-0.8, -0.8)
    ac = FleetDCSVFActorCritic(bb, min_v_cmd=min_v_cmd, init_log_std=init_std).to(args.device)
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
        robot=args.robot,
        mode=args.mode,
        scenarios=list(args.scenarios),
        meta_ckpt=str(args.meta_ckpt),
        param_scope="full" if args.mode == "scratch_ppo" else args.param_scope,
        safe_explore=bool(args.safe_explore),
        trainable_actor_params=int(n_trainable_actor),
        runs={},
    )

    rollout_round = 0
    per_worker_steps = max(128, args.rollout_steps // args.workers)
    est_total_rounds = max(1, math.ceil(max_steps / max(1, per_worker_steps * args.workers)))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.backend,)) as pool:
        while total_steps < max_steps:
            rollout_round += 1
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
                    robot_key=args.robot,
                    scenarios=list(args.scenarios),
                    bb_state=bb_state_cpu,
                    bb_kwargs=bb_kwargs,
                    log_std=log_std_np,
                    critic_state=critic_state_cpu,
                    min_v_cmd=min_v_cmd,
                    n_steps=per_worker_steps,
                    seed_base=args.train_seed_start + rollout_round * 100 + w,
                    safe_explore=bool(args.safe_explore),
                    outcome_filter_bc=bool(args.outcome_filter_bc),
                    horizon=args.horizon,
                    clearance_m=args.clearance_m,
                    prog_weight=args.prog_weight,
                    speed_bonus=args.speed_bonus,
                )
                for w in range(args.workers)
            ]
            results = list(pool.map(_fleet_rollout_worker, jobs))
            collect_wall_tot += perf_counter() - t_c0

            sp_b = np.concatenate([r["sp"] for r in results], axis=0)
            aux_b = np.concatenate([r["aux"] for r in results], axis=0)
            act_b = np.concatenate([r["act"] for r in results], axis=0)
            ctgt_b = np.concatenate([r["chunk_tgt"] for r in results], axis=0)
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

            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            t_u0 = perf_counter()
            ds = TensorDataset(
                torch.from_numpy(sp_b), torch.from_numpy(aux_b), torch.from_numpy(act_b),
                torch.from_numpy(ctgt_b), torch.from_numpy(logp_old_b),
                torch.from_numpy(adv_b), torch.from_numpy(ret_b), torch.from_numpy(interv_b),
            )
            loader = DataLoader(ds, batch_size=256, shuffle=True)
            ac.train()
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

            pg_val = bc_val = vf_val = akl_last = 0.0
            n_upd = 0
            for _ep_i in range(args.ppo_epochs):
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

                    new_lp, ent, val, _mean, chunk = ac.evaluate_actions(sp_t, aux_t, act_t)
                    on_pol = (int_t.abs() < 0.5).float()
                    off_pol = (int_t >= 0.5).float()

                    log_ratio = (new_lp - old_lp_t).clamp(-5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_t
                    surr2 = ratio.clamp(1.0 - 0.16, 1.0 + 0.16) * adv_t
                    pg_loss = (-torch.min(surr1, surr2) * on_pol).sum() / on_pol.sum().clamp_min(1.0)
                    with torch.no_grad():
                        mb_kl = (((ratio - 1.0) - log_ratio) * on_pol).sum() / on_pol.sum().clamp_min(1.0)
                        ep_kl_sum += float(mb_kl.item())
                        ep_kl_n += 1

                    if off_pol.sum() > 0:
                        per_dim = F.smooth_l1_loss(chunk, ctgt_t, beta=0.1, reduction="none")
                        bc_rescue = ((per_dim * chunk_dim_w[None, :]).mean(dim=-1) * off_pol).sum() / off_pol.sum()
                    else:
                        bc_rescue = torch.zeros((), device=args.device)

                    vf_loss = 0.5 * F.smooth_l1_loss(val, ret_t, beta=1.0)
                    ent_loss = -0.003 * (ent * on_pol).sum() / on_pol.sum().clamp_min(1.0)

                    kl_loss = torch.zeros((), device=args.device)
                    if args.mode == "safe_ppo" and args.kl_coef > 0:
                        with torch.no_grad():
                            ref_chunk = meta_ref.predict_bc(sp_t, aux_t, None)
                        kl_loss = (0.25 * args.kl_coef) * F.mse_loss(chunk[:, :2], ref_chunk[:, :2]) + (
                            0.5 * args.kl_coef
                        ) * F.mse_loss(chunk[:, 2:], ref_chunk[:, 2:])

                    loss = pg_loss + float(args.bc_weight) * bc_rescue + vf_loss + ent_loss + kl_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.7)
                    opt.step()

                    if args.ema_decay > 0.0:
                        with torch.no_grad():
                            for pe, p in zip(ema_bb.parameters(), ac.backbone.parameters()):
                                pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

                    pg_val += float(pg_loss.item())
                    bc_val += float(bc_rescue.item())
                    vf_val += float(vf_loss.item())
                    n_upd += 1

                akl_last = ep_kl_sum / max(1, ep_kl_n)
                if args.target_kl > 0.0 and akl_last > 1.5 * args.target_kl:
                    break
            train_wall_tot += perf_counter() - t_u0

            print(
                f"[{args.robot}/{args.mode} r={rollout_round:2d}] steps={total_steps:6d}/{max_steps} "
                f"lr={opt.param_groups[0]['lr']:.1e} | rd_SR={rd_succ}/{rd_eps} rd_CR={rd_coll}/{rd_eps} "
                f"cum_CR={total_coll} interv={rd_interv} | pg={pg_val/max(1,n_upd):.4f} "
                f"bc={bc_val/max(1,n_upd):.4f} akl={akl_last:.4f} wall={collect_wall_tot+train_wall_tot:.1f}s",
                flush=True,
            )

            while next_m_idx < len(save_milestones) and total_steps >= save_milestones[next_m_idx]:
                m_steps = save_milestones[next_m_idx]
                next_m_idx += 1
                tag = f"{m_steps // 1000}k"
                ckpt_out = args.out / f"{args.robot}_{args.mode}_{args.param_scope}_{tag}.pt"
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
    print(f"Saved Fleet PPO cost log -> {args.out / 'cost_log.json'}", flush=True)


if __name__ == "__main__":
    main()
