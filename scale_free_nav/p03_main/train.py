"""One paired-seed training chain. No test scenes or test metrics are read here."""

import argparse
import copy
import hashlib
import json
import time

import numpy as np
import torch
from examples.p03_models import P03RepresentationPolicy, mirror_p03_batch
from examples.p03_train_bc_ppo import P03ActorCritic
from torch import nn
from torch.nn import functional as F

from .audit import keep_mask
from .core import ARMS, CFG, DOMAINS, ROOT, SEEDS, checksum, init, save_json
from .online import TERMS, Workers, stack

BC = CFG["bc"]
PPO = CFG["ppo"]
PILOT = CFG["development_seed"]
CHECKS = PPO["checkpoints_at_iterations"]


def schedule(seed, lengths, n, anchor):
    # Shuffle row indices inside each domain, so the selected mirror half is
    # a random sample independent of model initialization and exploration.
    rng = np.random.default_rng([seed, 936 if anchor else 935])
    counts = np.array(BC["domain_counts"]) // (2 if anchor else 1)
    positive = []
    flipped = []
    offset = 0
    for i, (length, count) in enumerate(zip(lengths, counts, strict=True)):
        indices = rng.integers(offset, offset + length, size=(n, int(count)))
        half = count // 2
        if count % 2:
            # Two odd strata in a 256-anchor batch, alternate the spare row.
            a, b = indices[:, :half], indices[:, half : 2 * half]
            positive.append(a)
            flipped.append(b)
            if i == 0:
                spare = indices[:, -1:]
            else:
                swap = (np.arange(n) % 2 == 0)[:, None]
                positive.append(np.where(swap, spare, indices[:, -1:]))
                flipped.append(np.where(swap, indices[:, -1:], spare))
        else:
            positive.append(indices[:, :half])
            flipped.append(indices[:, half:])
        offset += length
    plain = np.concatenate(positive, axis=1)
    mirror = np.concatenate(flipped, axis=1)
    assert plain.shape == mirror.shape
    return np.concatenate([plain, mirror], axis=1)


class Examples:
    def __init__(self, arm, seed, device):
        self.arm = arm
        key = {"A": "raw_pts", "B": "field_b", "C": "field_c"}[arm]
        tables = []
        for d in DOMAINS:
            with np.load(ROOT / "data" / (d + ".npz")) as z:
                a, u = z["aux"], z["act"]
                keep = keep_mask(a, u)
                tables.append(
                    (
                        z[key][keep],
                        a[keep],
                        u[keep].reshape(-1, 16),
                        z["fp_verts"][keep] if arm == "A" else None,
                    )
                )
        sizes = [len(t[1]) for t in tables]
        arrays = [np.concatenate(c) if c[0] is not None else None for c in zip(*tables)]
        self.mean = arrays[1].mean(0)
        self.std = np.maximum(arrays[1].std(0), 1e-3)
        self.main, self.aux, self.act, self.fp = tensors(arrays, device)
        bc = schedule(seed, sizes, BC["steps"], False)
        updates = (
            PPO["n_envs"]
            * PPO["rollout_steps"]
            * PPO["epochs"]
            * PPO["iterations"]
            // PPO["minibatch"]
        )
        anchor = schedule(seed, sizes, updates, True)
        self.indices = [torch.as_tensor(x, device=device) for x in (bc, anchor)]
        self.hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in (bc, anchor)]

    def sample(self, i, anchor=False):
        ix = self.indices[int(anchor)][i]
        m, a, u = self.main[ix], self.aux[ix], self.act[ix]
        f = None if self.fp is None else self.fp[ix]
        cut = len(ix) // 2
        m[cut:], a[cut:], fp, u[cut:] = mirror_p03_batch(
            self.arm, m[cut:], a[cut:], None if f is None else f[cut:], u[cut:]
        )
        if f is not None:
            f[cut:] = fp
        return m, a, f, u


def weights_hash(net):
    h = hashlib.sha256()
    for v in net.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def bc_train(data, seed, path, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    model = P03RepresentationPolicy(data.arm).to(device)
    model.set_aux_stats(data.mean, data.std)
    initial = weights_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=BC["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, BC["steps"], eta_min=0.05 * BC["lr"]
    )
    losses = []
    for i in range(BC["steps"]):
        m, a, f, u = data.sample(i)
        diff = (model.forward_chunk(m, a, f) - u) ** 2
        loss = diff.mean() + 0.5 * diff[:, :2].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % 1000 == 0:
            losses.append(loss.item())
            print(
                path.name,
                "BC",
                i + 1,
                losses[-1],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    model.eval()
    model.save(path / "bc.pt")
    save_json(
        path / "bc.json",
        {
            "seed": seed,
            "arm": data.arm,
            "indices": data.hashes,
            "initial_weights": initial,
            "loss": losses,
            "params": sum(x.numel() for x in model.parameters()),
            "elapsed": time.monotonic() - start,
            "weights": checksum(path / "bc.pt"),
            "data": checksum(ROOT / "verified_data.json"),
        },
    )
    return model


def gae(reward, value, last, done, dt, terminal_values):
    # terminal_values contains V(pre-reset final observation) for timeouts only.
    after = np.concatenate([value[1:], last[None, :]])
    after[done] = 0.0
    for key, v in terminal_values.items():
        assert done[key]
        after[key] = v
    gamma = np.power(0.98, dt / 0.15)
    delta = reward + gamma * after - value
    adv = np.empty_like(reward)
    carry = 0.0
    for t in reversed(range(len(value))):
        carry = delta[t] + gamma[t] * 0.95 * (~done[t]) * carry
        adv[t] = carry
    return adv, adv + value


def tensors(row, device):
    return tuple(None if x is None else torch.as_tensor(x, device=device) for x in row)


@torch.no_grad()
def values(ac, obs, device):
    m, f, a = tensors(obs, device)
    return ac.forward_mean_value(m, f, a, a[:, 15])[-1].cpu().numpy()


@torch.no_grad()
def rollout(ac, vec, obs, device):
    history = []
    episodes = []
    timeouts = {}
    parts = []
    ac.eval()
    for t in range(PPO["rollout_steps"]):
        m, f, a = tensors(obs, device)
        u, logp, v, _ = ac.act_batch(m, f, a, a[:, 15])
        action = u.cpu().numpy()
        nxt, r, info, end, components, _applied = zip(*vec.call("step", action))
        done = np.asarray([entry is not None for entry in info])
        episodes.extend(x for x in info if x is not None)
        for i, x in enumerate(end):
            if x is not None:
                timeouts[t, i] = x
        parts.append(components)
        history.append((*obs, action, logp.cpu().numpy(), v.cpu().numpy(), r, done))
        obs = stack(nxt)
    m, f, a, act, lp, v, r, done = [
        None if col[0] is None else np.stack(col) for col in zip(*history)
    ]
    tr = {}
    if timeouts:
        tr = dict(
            zip(timeouts, values(ac, stack(timeouts.values()), device), strict=True)
        )
    adv, ret = gae(
        r.astype(np.float32), v, values(ac, obs, device), done, a[:, :, 12], tr
    )
    batch = tensors(
        [
            None if x is None else x.reshape(-1, *x.shape[2:])
            for x in [m, f, a, act, lp, adv, ret]
        ],
        device,
    )
    meta = {
        "terminal_bootstraps": len(tr),
        "episodes": len(episodes),
        "outcomes": {
            k: [int(sum(x[j] for x in episodes if x[0] == k)) for j in (1, 2, 3)]
            for k in ("barn", "dyna", "synth")
        },
        "reward": dict(zip(TERMS, np.mean(parts, axis=(0, 1)).tolist())),
    }
    return batch, obs, meta


def update(ac, ref, ema, opt, batch, data, it):
    m, f, a, act, lp, adv, ret = batch
    size = len(a)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    with torch.no_grad():
        bc = ref.forward_chunk(m, a, f)[:, :2].clone()
        bc[:, 0] = torch.maximum(bc[:, 0], a[:, 15])
        replay = ac.evaluate_actions(m, f, a, a[:, 15], act)[0]
        err = (replay - lp).abs().max().item()
        if not err < 0.002:
            raise ArithmeticError(f"log probability drift {err}")
    ac.train()
    mb = PPO["minibatch"]
    stats = []
    for epoch in range(PPO["epochs"]):
        perm = torch.randperm(size, device=a.device)
        for start in range(0, size, mb):
            idx = perm[start : start + mb]
            newlp, entropy, v, mu, _ = ac.evaluate_actions(
                m[idx], None if f is None else f[idx], a[idx], a[idx, 15], act[idx]
            )
            ratio = (newlp - lp[idx]).exp()
            clipped = ratio.clamp(0.85, 1.15)
            pg = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
            vf = 0.5 * F.mse_loss(v, ret[idx])
            drift = F.mse_loss(mu, bc[idx])
            step = ((it - 1) * PPO["epochs"] + epoch) * (size // mb) + start // mb
            main, aux, fp, u = data.sample(step, True)
            anchor = F.mse_loss(ac.policy.forward_chunk(main, aux, fp), u)
            loss = pg + 0.5 * vf - 0.002 * entropy.mean() + 0.30 * drift + 0.35 * anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                for target, param in zip(
                    ema.parameters(), ac.policy.parameters(), strict=True
                ):
                    target.mul_(PPO["ema"]).add_(param, alpha=1 - PPO["ema"])
                stats.append(
                    torch.stack(
                        [loss, pg, vf, drift, anchor, (clipped != ratio).float().mean()]
                    )
                )
    means = torch.stack(stats).mean(0).tolist()
    return {
        "max_logp_diff": err,
        **dict(zip(("loss", "pg", "vf", "bc_mse", "anchor", "clip"), means)),
    }


def checkpoint(path, it, ac, ema, opt, sched, snaps, obs, device):
    dest = path / f"state_{it}.pt"
    ema.save(path / f"ema_{it}.pt")
    state = {
        "it": it,
        "ac": ac.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "snapshots": snaps,
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device == "cuda" else None,
        "obs": hashlib.sha256(
            b"".join(x.tobytes() for x in obs if x is not None)
        ).hexdigest(),
    }
    tmp = dest.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(dest)


def train(arm, seed, until, device):
    path = ROOT / ("pilot" if seed == PILOT else "formal") / f"{arm}{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if seed != PILOT:
        assert (ROOT / "freeze.json").is_file() and seed in SEEDS and until == 86
    verified = json.loads((ROOT / "verified_data.json").read_text())
    for d in DOMAINS:
        assert checksum(ROOT / "data" / (d + ".npz")) == verified[d]["sha256"]
    latest = max([i for i in CHECKS if (path / f"state_{i}.pt").exists()], default=-1)
    if latest >= until:
        print("already done", path, latest)
        return
    vec = Workers(arm, seed, PPO["n_envs"])
    try:
        data = Examples(arm, seed, device)
        if latest < 0:
            base = bc_train(data, seed, path, device)
        else:
            base = P03RepresentationPolicy.load(path / "bc.pt", device)
            assert data.hashes == json.loads((path / "bc.json").read_text())["indices"]
        torch.manual_seed(seed + 230)
        ac = P03ActorCritic(copy.deepcopy(base)).to(device)
        ema = copy.deepcopy(base).eval().requires_grad_(False)
        ref = base.eval().requires_grad_(False)
        lr = PPO["lr"]
        opt = torch.optim.AdamW(
            [
                {"params": list(ac.policy.parameters()) + [ac.log_std], "lr": lr},
                {"params": ac.critic.parameters(), "lr": lr * 3},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, PPO["iterations"], eta_min=lr * 0.15
        )
        torch.manual_seed(seed + 430)
        if latest < 0:
            obs = stack(vec.call("start"))
            snaps, rows = zip(*vec.call("snapshot"))
            save_json(path / "resets_0.json", [x for l in rows for x in l])
            checkpoint(path, 0, ac, ema, opt, sched, snaps, obs, device)
            latest = 0
        else:
            state = torch.load(
                path / f"state_{latest}.pt", map_location="cpu", weights_only=True
            )
            ac.load_state_dict(state["ac"])
            ema.load_state_dict(state["ema"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["scheduler"])
            obs = stack(vec.call("start", state["snapshots"]))
            assert (
                hashlib.sha256(
                    b"".join(x.tobytes() for x in obs if x is not None)
                ).hexdigest()
                == state["obs"]
            )
            torch.set_rng_state(state["cpu"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda"], device)
            print("restored", path, latest, flush=True)
        for it in range(latest + 1, until + 1):
            start = time.monotonic()
            batch, obs, meta = rollout(ac, vec, obs, device)
            roll = time.monotonic() - start
            stats = update(ac, ref, ema, opt, batch, data, it)
            sched.step()
            snaps, rows = zip(*vec.call("snapshot"))
            save_json(path / f"resets_{it}.json", [x for l in rows for x in l])
            meta.update(
                stats, it=it, rollout_s=roll, elapsed_s=time.monotonic() - start
            )
            save_json(path / f"iter_{it}.json", meta)
            if it in CHECKS:
                checkpoint(path, it, ac, ema, opt, sched, snaps, obs, device)
            print(
                path.name,
                it,
                round(meta["elapsed_s"], 2),
                round(roll, 2),
                round(stats["clip"], 4),
                stats["max_logp_diff"],
                flush=True,
            )
    finally:
        vec.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int, choices=SEEDS + [PILOT])
    p.add_argument("until", type=int, choices=[10, 86])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    init()
    train(args.arm, args.seed, args.until, args.device)
