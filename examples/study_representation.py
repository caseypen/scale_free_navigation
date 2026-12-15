"""Data efficiency with fresh networks, matched training schedules, no replay.

The unit of data selection is an *attempted teacher episode*, including the
episodes without retained decisions. Validation is held out by entire seed and
distribution. No pretrained weights or fitted normalization are used.
"""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from examples.train_crossings import KEYS, paired_indices, state_digest
from scale_free_nav import DCSVFFlowPolicy
from scale_free_nav.study.ablation import MASKS, transform


def split_ids(start, n, seed):
    """Nested size n from the first 896, balanced by parity (tracker)."""
    if not 2 <= n <= 896 or n % 2:
        raise ValueError("Use an even number of teacher attempts, at most 896")
    rng = np.random.default_rng(seed + 39400)
    pairs = rng.permutation(448)[: n // 2]
    train = np.sort(np.r_[2 * pairs, 2 * pairs + 1]) + start
    return train, np.arange(start + 896, start + 1024)


def read_pool(root):
    chunks = []
    source = {}
    for dist in ("mix", "target"):
        path = root / dist
        cfg = json.loads((path / "config.json").read_text())
        if cfg["episodes"] != 1024 or cfg["start"] != 631000:
            raise ValueError("Unexpected data partition")
        digest = sha256()
        for p in sorted(path.glob("batch_*.npz")):
            digest.update(p.read_bytes())
            with np.load(p) as f:
                chunks.append(tuple(f[k] for k in (*KEYS, "seed")))
        source[dist] = digest.hexdigest()
    arrays = [np.concatenate(xx) for xx in zip(*chunks, strict=True)]
    return arrays[:-1], arrays[-1], source


def build(mask):
    cnn = mask == "polar_cnn"
    return DCSVFFlowPolicy(
        encoding="lidar_vel" if cnn else "v2",
        horizon=8,
        cond_dim=192,
        hidden_dim=256,
        n_blocks=4,
        scan_size=64 if cnn else 32,
        use_film=True,
        policy_type="unimodal_bc",
        use_far_polar=not cnn,
    )


def dataset(pool, indices, mask, mean, device):
    sp, aux, act, polar = [x[indices] for x in pool]
    sp, aux, polar = transform(sp, aux, polar, mask, mean)
    return [torch.as_tensor(t, device=device) for t in (sp, aux, act, polar)]


@torch.no_grad()
def validate(model, data):
    abs_err = []
    for i in range(0, len(data[0]), 1024):
        sp, aux, act, polar = (t[i : i + 1024] for t in data)
        pred = model.bc_head(model.encode(sp, aux, polar)).view_as(act)
        abs_err.append((pred - act).abs().cpu().numpy())
    x = np.concatenate(abs_err)
    return dict(
        n=len(x),
        step_mae=x[:, 0].mean(axis=0).tolist(),
        chunk_mse=float(np.square(x).mean()),
        p90=float(np.quantile(x[:, 0].mean(axis=1), 0.90)),
    )


def fit(a, pool, ids, source, mask, n, seed, path):
    train_ids, test_ids = split_ids(631000, n, seed)
    train = np.flatnonzero(np.isin(ids, train_ids))
    val = np.flatnonzero(np.isin(ids, test_ids))
    if not len(train) or not len(val):
        raise ValueError("Empty partition")
    mean = np.mean(pool[1][train], axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(pool[1][train], axis=0, dtype=np.float64).astype(np.float32)
    data = dataset(pool, train, mask, mean, a.device)
    held = dataset(pool, val, mask, mean, a.device)
    torch.manual_seed(seed)
    model = build(mask).to(a.device).train()
    model.set_aux_stats(mean, std)
    ema = deepcopy(model).requires_grad_(False).eval()
    hashes = dict(
        **source,
        init_state=state_digest(model),
        train_episodes=sha256(train_ids.astype("<i8").tobytes()).hexdigest(),
        retained=sha256(train.astype("<i8").tobytes()).hexdigest(),
    )
    schedule, _, hashes["schedule"] = paired_indices(
        seed, a.steps, a.batch, 0, len(train), 0, a.device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=a.steps, eta_min=0.05 * a.lr
    )
    start = perf_counter()
    losses = []
    for k in range(a.steps):
        idx = schedule[k]
        opt.zero_grad(set_to_none=True)
        loss = model.flow_loss(*(x[idx] for x in data))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
        if k % 250 == 249 or k == a.steps - 1:
            losses.append(float(loss.detach()))
    score = validate(ema, held)
    ema.save(path)
    meta = dict(
        seed=seed,
        mask=mask,
        episodes_each=n,
        train_rows=len(train),
        parameters=sum(p.numel() for p in model.parameters()),
        lr=a.lr,
        steps=a.steps,
        batch=a.batch,
        hashes=hashes,
        torch=torch.__version__,
        elapsed=perf_counter() - start,
        loss=losses,
        validation=score,
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(
        f"{path} retained={len(train)} val_mae={score['step_mae']} time={meta['elapsed']:.1f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/study"))
    p.add_argument("--masks", nargs="+", choices=MASKS, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[32, 128, 512, 896])
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 47, 83])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.batch, a.lr, a.steps) <= 0:
        p.error("Expected positive training parameters")
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    pool, ids, source = read_pool(a.root)
    for n in a.sizes:
        for mask in a.masks:
            for seed in a.seeds:
                path = a.out / f"{mask}_{n}_s{seed}.pt"
                if path.exists() or path.with_suffix(".json").exists():
                    if not a.resume:
                        raise FileExistsError(path)
                    info = json.loads(path.with_suffix(".json").read_text())
                    if (
                        any(info[k] != getattr(a, k) for k in ("lr", "steps", "batch"))
                        or any(info["hashes"][k] != v for k, v in source.items())
                        or info["checkpoint_sha256"]
                        != sha256(path.read_bytes()).hexdigest()
                    ):
                        raise ValueError(f"Changed training recipe or source: {path}")
                    continue
                fit(a, pool, ids, source, mask, n, seed, path)


if __name__ == "__main__":
    main()
