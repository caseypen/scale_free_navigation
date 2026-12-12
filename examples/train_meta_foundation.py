"""Train Scale-Free DCSVF-FlowPolicy (Rectified Flow Matching + 2-Round Closed-Loop DAgger)
EXCLUSIVELY on Official BARN (240 static) + DynaBARN (45 dynamic) benchmark worlds.

Zero IR-SIM data, zero MagRobotNavGym data, zero T-shape/F-shape training.
Supports full ablations: ShapeDR vs RectOnly, DCSVF vs LiDAR+vp, Mask vs NoMask, Flow vs Unimodal-BC.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scale_free_nav import (
    DCSVFFlowPolicy,
    FlowMPPIController,
    Observation,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    resolve_barn_root,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv


def _extract_nav(env: OfficialBarnDynaEnv) -> Observation:
    if getattr(env, "_last_nav_dense", None) is not None:
        return env._last_nav_dense
    pts, vels, _, _, _ = env._lidar_scan()
    c, s = np.cos(env._state[2]), np.sin(env._state[2])
    dg = env._goal - env._state[:2]
    gb = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
    return Observation(
        points=pts,
        velocity=env._state[3:].copy(),
        goal=gb,
        obstacle_velocity=vels,
        safety_clearance=env.safety_clearance,
    )


def _collect_worker(args):
    (
        worker_id, n_episodes, barn_root, encoding, shape_dr, barn_prob, crossing_prob,
        forward_only_prob, delay_prob, vel_noise, vel_dropout, dt_star_range, horizon,
        teacher_horizon, hard_dr, use_far_polar, polar_bins, polar_max_range, expert_samples,
        ckpt_path, beta_expert, seed_base,
    ) = args
    torch.set_num_threads(1)
    env = OfficialBarnDynaEnv(
        barn_root,
        encoding=encoding,
        split="train",
        barn_prob=barn_prob,
        crossing_prob=crossing_prob,
        shape_dr=shape_dr,
        forward_only_prob=forward_only_prob,
        delay_prob=delay_prob,
        obs_vel_noise_std=vel_noise,
        obs_vel_dropout=vel_dropout,
        dt_star_range=dt_star_range,
        hard_dr=hard_dr,
        include_polar=use_far_polar,
        polar_bins=polar_bins,
        polar_max_range=polar_max_range,
        terminal_hold=0.5,
        seed=seed_base + worker_id * 1000,
    )
    expert = ScaleFreeModalMPPI(
        ScaleFreeMPPIConfig(horizon=teacher_horizon, n_samples=expert_samples, n_iters=2),
        seed=seed_base + worker_id * 37,
    )
    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu") if ckpt_path is not None else None
    rng = np.random.default_rng(seed_base + worker_id * 91)
    sp_key = "field" if encoding == "v2" else "scan"

    sp_list, aux_list, act_list, pol_list = [], [], [], []
    succ = coll = to = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + worker_id * 10000 + ep)
        ws = None
        ep_sp, ep_aux, ep_act, ep_pol = [], [], [], []
        while True:
            nav = _extract_nav(env)
            out = expert.solve(
                env._drive, env._fp, nav,
                min_linear_command=env._min_v,
                prev_u=env._previous,
                warm_start=ws,
                return_distinct_modes=(ckpt_path is None),
                dt_sim_star=env._dt_star,
            )
            seq_star = out["sequence"].copy()
            u_cert, interv, mb_clr = expert.certify_action_with_brake(
                env._drive, env._fp, nav, out["action"],
                dt_sim_star=env._dt_star, min_linear_command=env._min_v,
                extra_candidates=out.get("candidate_actions"),
            )
            if interv:
                seq_star[0] = u_cert
            ws = np.vstack([seq_star[1:], seq_star[-1:]])

            # Record expert supervision (slicing long-horizon teacher sequence to policy horizon!)
            if out["clear"] or mb_clr >= 0.0:
                modes = out["modes"] if (ckpt_path is None and (not interv) and len(out["modes"]) > 0) else [seq_star]
                for m_seq in modes:
                    ep_sp.append(obs[sp_key].astype(np.float32))
                    ep_aux.append(obs["aux"].astype(np.float32))
                    ep_act.append(m_seq[:horizon].astype(np.float32))
                    if use_far_polar:
                        ep_pol.append(obs["polar"].astype(np.float32))

            # Execute expert (Round 0) or DAgger mixture (beta_expert * expert + (1-beta) * student)
            if policy is not None and rng.random() >= beta_expert:
                u_exec = policy.sample_chunks(
                    obs[sp_key], obs["aux"], obs_polar=obs.get("polar"), n_samples=1, n_ode_steps=4,
                    min_linear_command=env._min_v, deterministic=False,
                )[0, 0]
            else:
                u_exec = u_cert

            obs, _, term, trunc, info = env.step(u_exec)
            if term or trunc:
                if info.get("is_success"):
                    succ += 1
                    # Always keep successful trajectories
                    sp_list.extend(ep_sp)
                    aux_list.extend(ep_aux)
                    act_list.extend(ep_act)
                    if use_far_polar:
                        pol_list.extend(ep_pol)
                elif info.get("collision"):
                    coll += 1
                    # In DAgger rounds, keep certified safe expert recovery labels even if student crashed later!
                    if ckpt_path is not None and len(ep_sp) > 3:
                        sp_list.extend(ep_sp[:-2])
                        aux_list.extend(ep_aux[:-2])
                        act_list.extend(ep_act[:-2])
                        if use_far_polar:
                            pol_list.extend(ep_pol[:-2])
                else:
                    to += 1
                break

    if len(sp_list) == 0:
        return None
    return (
        np.asarray(sp_list, dtype=np.float32),
        np.asarray(aux_list, dtype=np.float32),
        np.asarray(act_list, dtype=np.float32),
        np.asarray(pol_list, dtype=np.float32) if use_far_polar else None,
        succ, coll, to,
    )


def collect_dataset(
    *,
    n_episodes: int,
    workers: int,
    barn_root: str,
    encoding: str,
    shape_dr: bool,
    barn_prob: float,
    crossing_prob: float,
    forward_only_prob: float,
    delay_prob: float,
    vel_noise: float,
    vel_dropout: float,
    dt_star_range: tuple[float, float] | None,
    horizon: int,
    teacher_horizon: int,
    hard_dr: bool,
    use_far_polar: bool,
    polar_bins: int,
    polar_max_range: float,
    expert_samples: int,
    ckpt_path: str | None,
    beta_expert: float,
    seed_base: int,
):
    per_w = [n_episodes // workers + (1 if i < n_episodes % workers else 0) for i in range(workers)]
    jobs = [
        (
            i, per_w[i], barn_root, encoding, shape_dr, barn_prob, crossing_prob,
            forward_only_prob, delay_prob, vel_noise, vel_dropout, dt_star_range, horizon,
            teacher_horizon, hard_dr, use_far_polar, polar_bins, polar_max_range, expert_samples,
            ckpt_path, beta_expert, seed_base,
        )
        for i in range(workers) if per_w[i] > 0
    ]
    t0 = perf_counter()
    sps, auxs, acts, pols = [], [], [], []
    succ = coll = to = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_collect_worker, jobs):
            if res is None:
                continue
            sp, ax, ac, po, s, c, t = res
            sps.append(sp)
            auxs.append(ax)
            acts.append(ac)
            if po is not None:
                pols.append(po)
            succ += s
            coll += c
            to += t
    sp_all = np.concatenate(sps, axis=0)
    aux_all = np.concatenate(auxs, axis=0)
    act_all = np.concatenate(acts, axis=0)
    pol_all = np.concatenate(pols, axis=0) if pols else None
    elapsed = perf_counter() - t0
    tot = max(1, succ + coll + to)
    print(
        f"[COLLECT] {len(sp_all)} samples from {tot} eps (SR={100*succ/tot:.1f}% CR={100*coll/tot:.1f}%) in {elapsed:.1f}s",
        flush=True,
    )
    return sp_all, aux_all, act_all, pol_all


def _eval_val_worker(args):
    mode, ckpt_path, barn_root, encoding, shape_dr, forward_only_prob, use_s2, episodes, seed = args
    torch.set_num_threads(1)
    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
    env = OfficialBarnDynaEnv(
        barn_root,
        encoding=encoding,
        split="val",
        barn_prob=1.0 if mode == "barn" else 0.0,
        crossing_prob=1.0 if mode == "synthetic" else 0.0,
        shape_dr=shape_dr,
        hard_dr=(mode == "synthetic"),
        forward_only_prob=forward_only_prob,
        delay_prob=0.0,
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
        include_polar=policy.use_far_polar,
        polar_bins=policy.polar_bins,
        polar_max_range=policy.polar_max_range,
        terminal_hold=0.5,
        seed=seed,
    )
    ctrl = FlowMPPIController(
        policy,
        mppi_config=ScaleFreeMPPIConfig(horizon=policy.horizon, n_samples=64, n_iters=2),
        use_system2=use_s2,
        k_proposals=16,
        n_ode_steps=4,
        seed=seed,
    )
    succ = coll = to = 0
    step_ms = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ctrl.reset()
        while True:
            nav = _extract_nav(env)
            t0 = perf_counter()
            u, _ = ctrl.act(
                obs, env._drive, env._fp, nav,
                min_linear_command=env._min_v, prev_u=env._previous, dt_star=env._dt_star,
            )
            step_ms.append((perf_counter() - t0) * 1e3)
            obs, _, term, trunc, info = env.step(u)
            if term or trunc:
                if info.get("is_success"):
                    succ += 1
                elif info.get("collision"):
                    coll += 1
                else:
                    to += 1
                break
    return mode, use_s2, {
        "episodes": episodes,
        "success": succ,
        "collision": coll,
        "timeout": to,
        "sr": succ / episodes,
        "cr": coll / episodes,
        "median_ms": float(np.median(step_ms)),
        "s2_trigger_rate": ctrl.s2_triggers / max(1, ctrl.total_steps),
    }


def evaluate_val(ckpt_path: Path, barn_root: str | None, encoding: str, shape_dr: bool, forward_only_prob: float, episodes: int = 40, synthetic_only: bool = False):
    if synthetic_only or not barn_root:
        jobs = [
            ("synthetic", str(ckpt_path), None, encoding, shape_dr, forward_only_prob, False, episodes, 9000),
            ("synthetic", str(ckpt_path), None, encoding, shape_dr, forward_only_prob, True, episodes, 9000),
        ]
        out = {}
        with ProcessPoolExecutor(max_workers=2) as pool:
            for mode, use_s2, res in pool.map(_eval_val_worker, jobs):
                out[f"{mode}_{'s1s2' if use_s2 else 's1'}"] = res
        out["mean_s1"] = out["synthetic_s1"]["sr"]
        out["mean_s1s2"] = out["synthetic_s1s2"]["sr"]
        print(
            f"[VAL SYNTH] S1={100*out['mean_s1']:.1f}% S1+S2={100*out['mean_s1s2']:.1f}%",
            flush=True,
        )
        return out
    jobs = [
        ("barn", str(ckpt_path), barn_root, encoding, shape_dr, forward_only_prob, False, episodes, 9000),
        ("dyna", str(ckpt_path), barn_root, encoding, shape_dr, forward_only_prob, False, episodes, 9500),
        ("barn", str(ckpt_path), barn_root, encoding, shape_dr, forward_only_prob, True, episodes, 9000),
        ("dyna", str(ckpt_path), barn_root, encoding, shape_dr, forward_only_prob, True, episodes, 9500),
    ]
    out = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for mode, use_s2, res in pool.map(_eval_val_worker, jobs):
            tag = f"{mode}_{'s1s2' if use_s2 else 's1'}"
            out[tag] = res
    out["mean_s1"] = 0.5 * (out["barn_s1"]["sr"] + out["dyna_s1"]["sr"])
    out["mean_s1s2"] = 0.5 * (out["barn_s1s2"]["sr"] + out["dyna_s1s2"]["sr"])
    print(
        f"[VAL] S1: BARN={100*out['barn_s1']['sr']:.1f}% Dyna={100*out['dyna_s1']['sr']:.1f}% (Mean={100*out['mean_s1']:.1f}%, {out['barn_s1']['median_ms']:.2f}ms) | "
        f"S1+S2: BARN={100*out['barn_s1s2']['sr']:.1f}% Dyna={100*out['dyna_s1s2']['sr']:.1f}% (Mean={100*out['mean_s1s2']:.1f}%, {out['barn_s1s2']['median_ms']:.2f}ms)",
        flush=True,
    )
    return out


def train_epochs(
    model: DCSVFFlowPolicy,
    ema_model: DCSVFFlowPolicy,
    sp_data: np.ndarray,
    aux_data: np.ndarray,
    act_data: np.ndarray,
    *,
    pol_data: np.ndarray | None = None,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    ema_decay: float = 0.995,
):
    model.train()
    tensors = [
        torch.from_numpy(sp_data),
        torch.from_numpy(aux_data),
        torch.from_numpy(act_data),
    ]
    if pol_data is not None:
        tensors.append(torch.from_numpy(pol_data))
    ds = TensorDataset(*tensors)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=(device != "cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)), eta_min=lr * 0.05)

    last_loss = 0.0
    for ep in range(epochs):
        total = 0.0
        n_b = 0
        for batch in loader:
            sp_b = batch[0].to(device, non_blocking=True)
            aux_b = batch[1].to(device, non_blocking=True)
            act_b = batch[2].to(device, non_blocking=True)
            pol_b = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None
            opt.zero_grad(set_to_none=True)
            loss = model.flow_loss(sp_b, aux_b, act_b, obs_polar=pol_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
            total += float(loss.item())
            n_b += 1
        last_loss = total / max(1, n_b)
        if (ep + 1) % max(1, epochs // 4) == 0 or ep == epochs - 1:
            print(f"  epoch {ep+1:3d}/{epochs}  loss={last_loss:.5f}", flush=True)
    ema_model.aux_mean.copy_(model.aux_mean)
    ema_model.aux_std.copy_(model.aux_std)
    return last_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--barn-root", type=str, default=None, help="Path to local barn_official (or set BARN_ROOT)")
    parser.add_argument("--synthetic-only", action="store_true", help="Train on pure synthetic 5-submode Hard-DR (zero BARN dataset required)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoding", choices=("v2", "lidar_vel"), default="v2")
    parser.add_argument("--policy-type", choices=("flow", "unimodal_bc"), default="flow")
    parser.add_argument("--shape-dr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hard-dr", action="store_true")
    parser.add_argument("--use-far-polar", action="store_true")
    parser.add_argument("--polar-bins", type=int, default=64)
    parser.add_argument("--polar-max-range", type=float, default=12.0)
    parser.add_argument("--use-film", action="store_true")
    parser.add_argument("--cond-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--barn-prob", type=float, default=0.50)
    parser.add_argument("--crossing-prob", type=float, default=0.0)
    parser.add_argument("--forward-only-prob", type=float, default=0.50)
    parser.add_argument("--delay-prob", type=float, default=0.30)
    parser.add_argument("--obs-vel-noise", type=float, default=0.08)
    parser.add_argument("--obs-vel-dropout", type=float, default=0.20)
    parser.add_argument("--dt-star-min", type=float, default=None)
    parser.add_argument("--dt-star-max", type=float, default=None)
    parser.add_argument("--save-anchor-buffer", type=Path, default=None)
    parser.add_argument("--anchor-size", type=int, default=30000)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--teacher-horizon", type=int, default=None)
    parser.add_argument("--base-episodes", type=int, default=1600)
    parser.add_argument("--dagger-rounds", type=int, default=2)
    parser.add_argument("--dagger-episodes", type=int, default=600)
    parser.add_argument("--expert-samples", type=int, default=128)
    parser.add_argument("--collect-workers", type=int, default=16)
    parser.add_argument("--base-dataset", type=Path, default=None, help="Optional cached Round-0 .npz path")
    parser.add_argument("--collect-only", action="store_true", help="Only collect and save --base-dataset then exit")
    parser.add_argument("--epochs-base", type=int, default=45)
    parser.add_argument("--epochs-dagger", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t_start = perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    resolved_barn = resolve_barn_root(args.barn_root)
    if args.synthetic_only:
        args.barn_root = None
        args.barn_prob = 0.0
        args.crossing_prob = 1.0
        args.hard_dr = True
    else:
        if resolved_barn is None or not (resolved_barn / "worlds" / "BARN").is_dir():
            raise FileNotFoundError(
                "BARN dataset not found. Either pass --barn-root /path/to/barn_official "
                "(see simulators/barn_loader/README.md) OR pass --synthetic-only to train "
                "purely on the built-in 5-submode Hard-DR environment without BARN."
            )
        args.barn_root = str(resolved_barn)

    dt_star_range = (
        (args.dt_star_min, args.dt_star_max)
        if (args.dt_star_min is not None and args.dt_star_max is not None) else None
    )
    teacher_horizon = int(args.horizon if args.teacher_horizon is None else args.teacher_horizon)

    # Round 0: Load or collect multimodal ScaleFreeModalMPPI base dataset
    if args.base_dataset is not None and args.base_dataset.is_file():
        print(f"Loading cached base dataset: {args.base_dataset}", flush=True)
        npz = np.load(args.base_dataset)
        sp_all, aux_all, act_all = npz["sp"], npz["aux"], npz["act"]
        pol_all = npz["polar"] if (args.use_far_polar and "polar" in npz) else None
    else:
        sp_all, aux_all, act_all, pol_all = collect_dataset(
            n_episodes=args.base_episodes,
            workers=args.collect_workers,
            barn_root=args.barn_root,
            encoding=args.encoding,
            shape_dr=args.shape_dr,
            barn_prob=args.barn_prob,
            crossing_prob=args.crossing_prob,
            forward_only_prob=args.forward_only_prob,
            delay_prob=args.delay_prob,
            vel_noise=args.obs_vel_noise,
            vel_dropout=args.obs_vel_dropout,
            dt_star_range=dt_star_range,
            horizon=args.horizon,
            teacher_horizon=teacher_horizon,
            hard_dr=args.hard_dr,
            use_far_polar=args.use_far_polar,
            polar_bins=args.polar_bins,
            polar_max_range=args.polar_max_range,
            expert_samples=args.expert_samples,
            ckpt_path=None,
            beta_expert=1.0,
            seed_base=10000 + args.seed * 100,
        )
        if args.base_dataset is not None:
            args.base_dataset.parent.mkdir(parents=True, exist_ok=True)
            save_kw = {"sp": sp_all, "aux": aux_all, "act": act_all}
            if pol_all is not None:
                save_kw["polar"] = pol_all
            np.savez(args.base_dataset, **save_kw)
            print(f"Saved base dataset ({len(sp_all)} samples) -> {args.base_dataset}", flush=True)
        if args.collect_only:
            return

    args.output.mkdir(parents=True, exist_ok=True)
    model = DCSVFFlowPolicy(
        encoding=args.encoding,
        horizon=args.horizon,
        cond_dim=args.cond_dim,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        policy_type=args.policy_type,
        use_far_polar=args.use_far_polar,
        polar_bins=args.polar_bins,
        polar_max_range=args.polar_max_range,
        use_film=args.use_film,
    ).to(args.device)
    model.set_aux_stats(aux_all.mean(axis=0), aux_all.std(axis=0))
    ema_model = copy.deepcopy(model).to(args.device)
    ema_model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"=== Round 0 Training ({args.policy_type}, {args.encoding}, polar={args.use_far_polar}, film={args.use_film}, "
        f"H_teach={teacher_horizon}, params={n_params/1e6:.2f}M, N={len(sp_all)}, seed={args.seed}) ===",
        flush=True,
    )
    loss0 = train_epochs(
        model, ema_model, sp_all, aux_all, act_all,
        pol_data=pol_all,
        epochs=args.epochs_base, batch_size=args.batch_size, lr=args.lr, device=args.device,
    )
    ckpt_path = args.output / "flow_policy.pt"
    ema_model.save(ckpt_path)
    history = [{"round": 0, "samples": int(len(sp_all)), "loss": loss0, "val": evaluate_val(ckpt_path, args.barn_root, args.encoding, args.shape_dr, args.forward_only_prob, synthetic_only=args.synthetic_only)}]

    # Closed-loop DAgger rounds
    for r in range(1, args.dagger_rounds + 1):
        beta_exp = 0.25 if r == 1 else 0.10
        print(f"=== DAgger Round {r}/{args.dagger_rounds} (beta_expert={beta_exp}) ===", flush=True)
        sp_new, aux_new, act_new, pol_new = collect_dataset(
            n_episodes=args.dagger_episodes,
            workers=args.collect_workers,
            barn_root=args.barn_root,
            encoding=args.encoding,
            shape_dr=args.shape_dr,
            barn_prob=args.barn_prob,
            crossing_prob=args.crossing_prob,
            forward_only_prob=args.forward_only_prob,
            delay_prob=args.delay_prob,
            vel_noise=args.obs_vel_noise,
            vel_dropout=args.obs_vel_dropout,
            dt_star_range=dt_star_range,
            horizon=args.horizon,
            teacher_horizon=teacher_horizon,
            hard_dr=args.hard_dr,
            use_far_polar=args.use_far_polar,
            polar_bins=args.polar_bins,
            polar_max_range=args.polar_max_range,
            expert_samples=args.expert_samples,
            ckpt_path=str(ckpt_path),
            beta_expert=beta_exp,
            seed_base=50000 + r * 20000 + args.seed * 100,
        )
        sp_all = np.concatenate([sp_all, sp_new], axis=0)
        aux_all = np.concatenate([aux_all, aux_new], axis=0)
        act_all = np.concatenate([act_all, act_new], axis=0)
        if pol_all is not None and pol_new is not None:
            pol_all = np.concatenate([pol_all, pol_new], axis=0)
        # Keep dataset bounded at 550k most recent+diverse samples
        if len(sp_all) > 550000:
            sp_all, aux_all, act_all = sp_all[-550000:], aux_all[-550000:], act_all[-550000:]
            if pol_all is not None:
                pol_all = pol_all[-550000:]
        loss_r = train_epochs(
            model, ema_model, sp_all, aux_all, act_all,
            pol_data=pol_all,
            epochs=args.epochs_dagger, batch_size=args.batch_size, lr=args.lr * 0.5, device=args.device,
        )
        ema_model.save(ckpt_path)
        val_r = evaluate_val(ckpt_path, args.barn_root, args.encoding, args.shape_dr, args.forward_only_prob, synthetic_only=args.synthetic_only)
        history.append({"round": r, "samples": int(len(sp_all)), "loss": loss_r, "val": val_r})

    if args.save_anchor_buffer is not None:
        rng_a = np.random.default_rng(args.seed + 777)
        k_anc = min(len(sp_all), int(args.anchor_size))
        idx_a = rng_a.choice(len(sp_all), size=k_anc, replace=False)
        args.save_anchor_buffer.parent.mkdir(parents=True, exist_ok=True)
        anc_kw = {"sp": sp_all[idx_a], "aux": aux_all[idx_a], "act": act_all[idx_a]}
        if pol_all is not None:
            anc_kw["polar"] = pol_all[idx_a]
        np.savez(args.save_anchor_buffer, **anc_kw)
        print(f"Saved Meta Anchor Replay Buffer ({k_anc} samples) -> {args.save_anchor_buffer}", flush=True)

    summary = {
        "encoding": args.encoding,
        "policy_type": args.policy_type,
        "shape_dr": args.shape_dr,
        "hard_dr": args.hard_dr,
        "use_far_polar": args.use_far_polar,
        "use_film": args.use_film,
        "cond_dim": args.cond_dim,
        "hidden_dim": args.hidden_dim,
        "n_blocks": args.n_blocks,
        "params": n_params,
        "barn_prob": args.barn_prob,
        "crossing_prob": args.crossing_prob,
        "forward_only_prob": args.forward_only_prob,
        "horizon": args.horizon,
        "teacher_horizon": teacher_horizon,
        "seed": args.seed,
        "elapsed_sec": perf_counter() - t_start,
        "final_val": history[-1]["val"],
        "history": history,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE in {summary['elapsed_sec']:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
