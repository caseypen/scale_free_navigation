"""Fixed-update ablations of synthetic data, sampling emphasis and student head.

The v4 anchor is optional. Use the same --anchor for every compared run.
Each seed reuses one frozen initial checkpoint and changes fine-tuning randomness.
"""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, DCSVFFlowPolicy

KEYS = ("sp", "aux", "act", "polar")


def load_dataset(paths, device):
    rows = []
    digest = sha256()
    for path in paths:
        digest.update(path.read_bytes())
        with np.load(path) as f:
            rows.append([f[k] for k in KEYS])
    if not rows:
        raise ValueError("Missing teacher data")
    return [
        torch.as_tensor(np.concatenate(x), device=device) for x in zip(*rows)
    ], digest.hexdigest()


def initialize(path, device, head, scratch, reset_head=False):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    ckpt["kwargs"]["policy_type"] = "unimodal_bc" if head == "bc" else head
    model = DCSVFFlowPolicy(**ckpt["kwargs"])
    if scratch:
        model.set_aux_stats(
            ckpt["state_dict"]["aux_mean"], ckpt["state_dict"]["aux_std"]
        )
    elif head != "flow" or reset_head:
        model.encoder.load_state_dict(
            {
                k[8:]: v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("encoder.")
            }
        )
        model.set_aux_stats(
            ckpt["state_dict"]["aux_mean"], ckpt["state_dict"]["aux_std"]
        )
    else:
        model.load_state_dict(ckpt["state_dict"])
    return model.to(device).train()


def state_digest(model):
    digest = sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def paired_indices(seed, steps, fresh, replay, size, anchor_size, device):
    """Draw one data schedule independent of torch's initialization and loss RNG."""
    rng = np.random.default_rng(seed)
    x = rng.integers(size, size=(steps, fresh), dtype=np.int64)
    y = rng.integers(max(1, anchor_size), size=(steps, replay), dtype=np.int64)
    digest = sha256(x.tobytes() + y.tobytes()).hexdigest()
    return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device), digest


def train(a, seed, pool, anchor, provenance):
    torch.manual_seed(seed)
    model = initialize(a.ckpt, a.device, a.head, a.scratch, a.paired)
    provenance = dict(
        provenance, init_state=state_digest(model), encoder=state_digest(model.encoder)
    )
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=a.steps, eta_min=a.lr * 0.05
    )
    n_replay = round(a.batch * a.replay) if anchor else 0
    n_fresh = a.batch - n_replay
    if a.paired:
        fresh_idx, replay_idx, provenance["schedule"] = paired_indices(
            seed,
            a.steps,
            n_fresh,
            n_replay,
            len(pool[0]),
            len(anchor[0]) if anchor else 0,
            a.device,
        )
    # More repeated supervision at nontrivial braking transitions. Never used
    # for 'mix' vs 'target' data-only comparisons.
    brake = torch.where(
        (pool[1][:, 0] > 0.38) & (pool[2][:, 0, 0] < pool[1][:, 0] - 0.38)
    )[0]
    n_focus = round(n_fresh * a.focus)
    if n_focus and not len(brake):
        raise ValueError("No braking examples")
    losses = []
    start = perf_counter()
    for step in range(a.steps):
        idx = (
            fresh_idx[step]
            if a.paired
            else torch.randint(len(pool[0]), (n_fresh,), device=a.device)
        )
        if n_focus:
            idx[:n_focus] = brake[
                torch.randint(len(brake), (n_focus,), device=a.device)
            ]
        batch = [x[idx] for x in pool]
        if n_replay:
            ri = (
                replay_idx[step]
                if a.paired
                else torch.randint(len(anchor[0]), (n_replay,), device=a.device)
            )
            batch = [torch.cat((x, y[ri])) for x, y in zip(batch, anchor)]
        if a.mask == "field":
            batch[0].zero_()
        elif a.mask == "polar":
            batch[3].zero_()
        elif a.mask == "pi":
            batch[1][:, 5:12] = model.aux_mean[5:12]
        opt.zero_grad(set_to_none=True)
        loss = model.flow_loss(*batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
        if (step + 1) % 250 == 0 or step + 1 == a.steps:
            losses.append(float(loss.detach()))
            print(
                f"{seed} {step + 1} loss={losses[-1]:.5f} elapsed={perf_counter() - start:.2f}s",
                flush=True,
            )
    if not np.isfinite(losses).all():
        raise ValueError("Training diverged")
    path = a.out / f"s{seed}.pt"
    ema.eval().save(path)
    meta = dict(
        **vars(a),
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        pool=len(pool[0]),
        focus_pool=len(brake),
        replay_per_batch=n_replay,
        elapsed=perf_counter() - start,
        loss=losses,
        torch=torch.__version__,
        hashes=provenance,
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--anchor", type=Path)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--replay", type=float, default=0.5)
    p.add_argument("--focus", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 47, 83])
    p.add_argument("--head", choices=("flow", "bc", "direct"), default="flow")
    p.add_argument(
        "--paired",
        action="store_true",
        help="Reset every prediction head and isolate the schedule RNG for paired objective comparisons",
    )
    p.add_argument("--scratch", action="store_true", help="Keep normalization only")
    p.add_argument("--mask", choices=("none", "field", "polar", "pi"), default="none")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 <= a.replay < 1 or not 0 <= a.focus <= 1 or a.steps <= 0 or a.batch < 1:
        p.error("Invalid replay, focus or training size")
    if a.paired and a.focus:
        p.error("Paired updates require unbiased minibatches")
    torch.set_num_threads(1)
    pool, digest = load_dataset(sorted(a.data.glob("batch_*.npz")), a.device)
    anchor, anchor_hash = (
        load_dataset([a.anchor], a.device) if a.anchor else (None, None)
    )
    a.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(
        data=digest, anchor=anchor_hash, initial=sha256(a.ckpt.read_bytes()).hexdigest()
    )
    for seed in a.seeds:
        train(a, seed, pool, anchor, provenance)


if __name__ == "__main__":
    main()
