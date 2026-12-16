"""Train the Unified Multi-Domain DCSVF Student (3 seeds) + Temporal GRU/MLP VoR Heads.

Stage 1 (--stage backbone):
  Trains a single compact DCSVF Action-Field + Pi-FiLM student across 4 strictly disjoint
  scale-free training pools (0% MagRobotNavGym data, 0% DynaBARN validation worlds, 0% test seeds):
    - 30% anchor.npz          (Official BARN-240 train + DynaBARN-45 train + Hard-DR clutter)
    - 25% sr_turns_guided     (636000+ guided-teacher strict >=0.025L coupled turns)
    - 25% mix + target        (631000-631895 dynamic crossings & fast cut-ins)
    - 20% sr_moving_target    (637000+ pure-NumPy dimensionless moving-goal dynamic pursuit)

Stage 2 (--stage vor):
  Freezes each backbone seed and trains BOTH a 64-unit GRU and an equal-budget memoryless MLP
  Frontier Selector + Value-of-Replanning (VoR) head on exact same-state counterfactual sequences.
  Saves self-contained checkpoints:
    - {out}/vfg_gru_s{seed}.pt
    - {out}/vfg_mlp_s{seed}.pt
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

from examples.study_representation import build, read_pool
from scale_free_nav import DCSVFFlowPolicy
from scale_free_nav.study.vor_network import TemporalVoRHead, UnifiedDCSVFPolicy


SEEDS = (31, 47, 83)


def _load_npz_tuple(path: Path, device: str):
    with np.load(path) as f:
        arrs = tuple(torch.as_tensor(f[k], dtype=torch.float32, device=device) for k in ("sp", "aux", "act", "polar"))
    return arrs, sha256(path.read_bytes()).hexdigest()


def load_four_domains(root: Path, device: str):
    # 1. Multi-domain anchor (BARN-240 train + DynaBARN-45 train + synthetic Hard-DR)
    anchor, h_anc = _load_npz_tuple(root / "anchor.npz", device)
    # 2. Straight crossings & fast cut-ins (631000-631895)
    pool, ids, h_cross = read_pool(root)
    idx = np.flatnonzero((ids >= 631000) & (ids < 631896))
    cross = tuple(torch.as_tensor(x[idx], dtype=torch.float32, device=device) for x in pool)
    # 3. Guided strict swept-clearance turns (636000+)
    turns, h_turn = _load_npz_tuple(root / "sr_turns_guided/dataset.npz", device)
    # 4. Dimensionless synthetic moving-target dynamic pursuit (637000+)
    moving, h_mov = _load_npz_tuple(root / "sr_moving_target/dataset.npz", device)

    domains = [anchor, cross, turns, moving]
    weights = [0.30, 0.25, 0.25, 0.20]
    # Weighted moments across the 4 balanced domains
    mean = sum(w * d[1].double().mean(0) for w, d in zip(weights, domains))
    var = sum(w * ((d[1].double() - mean) ** 2).mean(0) for w, d in zip(weights, domains))
    std = var.sqrt().clamp_min(1e-3)
    hashes = dict(anchor=h_anc, **h_cross, turns_guided=h_turn, moving_target=h_mov)
    return domains, weights, mean.float().cpu().numpy(), std.float().cpu().numpy(), hashes


def train_backbone(args):
    device = args.device
    domains, weights, mean, std, hashes = load_four_domains(args.root, device)
    drop = getattr(args, "drop_channel", None)
    if drop is not None:
        for spatial, *_ in domains:
            spatial[:, drop].zero_()
    b_sizes = [154, 128, 128, 102]  # sum = 512 (30%, 25%, 25%, 20%)
    assert sum(b_sizes) == 512
    args.out.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        t0 = perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build("none").to(device).train()
        model.context_route = args.route
        model.set_aux_stats(mean, std)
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
            if step % 500 == 0 or step == args.steps:
                lv = float(loss.detach().item())
                losses.append(lv)
                print(f"[backbone {args.route} s{seed}] step {step}/{args.steps} loss={lv:.5f} ({perf_counter()-t0:.1f}s)", flush=True)

        label = args.route
        if drop is not None:
            # Fold the input mask into the first convolution for deployment.
            # This leaves the independent controller screen's field intact.
            ema.encoder.spatial[0].weight[:, drop].zero_()
            label += f"_drop{drop}"
        path = args.out / f"backbone_{label}_s{seed}.pt"
        ema.save(path)
        meta = dict(
            stage="backbone",
            route=args.route,
            drop_channel=drop,
            seed=seed,
            steps=args.steps,
            batch=512,
            lr=args.lr,
            domain_frames=[len(d[0]) for d in domains],
            domain_weights=weights,
            losses=losses,
            hashes=hashes,
            elapsed_s=round(perf_counter() - t0, 2),
            checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"Saved {path} ({meta['elapsed_s']}s)")


def train_vor(args):
    device = args.device
    cf_path = args.cf_dir / "cf_sequences.npz"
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
    # Hold out 15% of full episodes for validation diagnostics (never used for test evaluation)
    n_val = max(16, int(0.15 * E))
    perm = torch.randperm(E, generator=torch.Generator().manual_seed(20261213))
    val_idx = perm[:n_val].to(device)
    trn_idx = perm[n_val:].to(device)

    # Calibrated BCE (pos_weight=1.0) so sigmoid(risk_logit) is a true probability without logit bias!
    pos_rate = float(((risk_y[trn_idx] * vor_mask[trn_idx]).sum() / vor_mask[trn_idx].sum().clamp_min(1.0)).item())
    print(f"[vor] E={E} (train={len(trn_idx)}, val={len(val_idx)}), T_max={T_max}, risk_pos_rate={pos_rate:.3f} (calibrated pos_w=1.0)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    cf_hash = sha256(cf_path.read_bytes()).hexdigest()

    for seed in args.seeds:
        bb_path = args.out / f"backbone_{args.route}_s{seed}.pt"
        backbone = DCSVFFlowPolicy.load(bb_path, device=device).eval()
        wrapper_gpu = UnifiedDCSVFPolicy(backbone, None)
        # Pre-compute seed-matched frozen encoder embeddings on GPU in ~0.2s!
        with torch.no_grad():
            flat_sp = sp_all.reshape(-1, 4, 11, 11)
            flat_aux = aux_all.reshape(-1, 15)
            chunks = []
            for i0 in range(0, len(flat_sp), 4096):
                chunks.append(wrapper_gpu.fast_encode(flat_sp[i0 : i0 + 4096], flat_aux[i0 : i0 + 4096], None))
            cond = torch.cat(chunks, dim=0).reshape(E, T_max, -1)
        D_cond = cond.shape[-1]
        backbone_cpu = DCSVFFlowPolicy.load(bb_path, device="cpu").eval()
        for mem_mode in ("gru", "mlp"):
            t0 = perf_counter()
            torch.manual_seed(seed + (1000 if mem_mode == "mlp" else 0))
            head = TemporalVoRHead(cond_dim=D_cond, proj_dim=32, hidden_dim=64, memory_mode=mem_mode).to(device)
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
                z_all = torch.stack(z_steps, dim=1)  # (B, t_lim, 64)

                # Flatten valid time steps
                t_grid = torch.arange(t_lim, device=device)[None, :] < lens[:, None]
                vm_eff = vm_b[:, :t_lim] * t_grid.float()
                fm_eff = fm_b[:, :t_lim] * t_grid.float()

                # VoR predictions
                pred = head.predict_vor(
                    z_all.reshape(-1, 64),
                    u_b[:, :t_lim].reshape(-1, 2),
                    bc_b[:, :t_lim].reshape(-1, 1),
                ).reshape(B, t_lim, 3)

                vm_sum = vm_eff.sum().clamp_min(1.0)
                l_risk = (F.binary_cross_entropy_with_logits(pred[..., 0], ry_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum
                l_prog = (F.smooth_l1_loss(pred[..., 1], py_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum
                l_cost = (F.binary_cross_entropy_with_logits(pred[..., 2], cy_b[:, :t_lim], reduction="none") * vm_eff).sum() / vm_sum

                # Frontier ranking loss (where occluded & >= 2 valid candidates)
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
                    print(f"[vor {mem_mode} s{seed}] step {step}/{args.vor_steps} val_loss={vl.item():.4f} "
                          f"fr_acc={vm['fr_acc']*100:.1f}% risk_acc={vm['risk_acc']*100:.1f}% prog_mae={vm['prog_mae']:.3f}", flush=True)

            head.eval().cpu()
            unified = UnifiedDCSVFPolicy(
                deepcopy(backbone_cpu).cpu().eval(),
                head,
                vor_weights=(1.1, 1.0, 0.25),
                vor_threshold=0.72,
            )
            save_path = args.out / f"vfg_{mem_mode}_s{seed}.pt"
            unified.save(save_path)
            meta = dict(
                stage="vor",
                memory_mode=mem_mode,
                seed=seed,
                route=args.route,
                backbone_ckpt=str(bb_path),
                cf_sha256=cf_hash,
                val_metrics=vm,
                elapsed_s=round(perf_counter() - t0, 2),
                checkpoint_sha256=sha256(save_path.read_bytes()).hexdigest(),
            )
            save_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            print(f"Saved {save_path} ({meta['elapsed_s']}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("backbone", "vor"), required=True)
    p.add_argument("--root", type=Path, default=Path("runs/study"))
    p.add_argument("--out", type=Path, default=Path("runs/study/sr_unified"))
    p.add_argument("--cf-dir", type=Path, default=Path("runs/study/sr_cf_data"))
    p.add_argument("--route", choices=("field", "joint"), default="field")
    p.add_argument("--drop-channel", type=int, choices=range(4),
                   help="Mask a field channel in the backbone during training and inference")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--vor-steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.drop_channel is not None and a.stage != "backbone":
        p.error("--drop-channel produces standalone backbone checkpoints only")
    torch.set_num_threads(1)
    if a.stage == "backbone":
        train_backbone(a)
    else:
        train_vor(a)


if __name__ == "__main__":
    main()
