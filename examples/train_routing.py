"""From-scratch BC on both straight crossings and executed turning sequences."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from examples.study_representation import build, read_pool
from examples.train_crossings import load_dataset, paired_indices, state_digest

ROUTES = ("field", "local", "joint", "steering", "polar")
SEEDS = (31, 47, 83)
STEPS = 2400


def inputs(root, device):
    pool, ids, hashes = read_pool(root)
    index = np.flatnonzero((ids >= 631000) & (ids < 631896))
    straight = [torch.as_tensor(x[index], device=device) for x in pool]
    files = sorted((root / "turn_teacher/strict").glob("batch_*.npz"))
    demos = json.loads((root / "turn_teacher/demos.json").read_text())
    if [int(f.stem.split("_")[1]) for f in files] != demos["selection"]["strict"]:
        raise ValueError("Training episode IDs differ from the strict filter")
    turns, hashes["turns"] = load_dataset(files, device)
    # Per-channel moments of a balanced mixture of the two retained-frame pools.
    aux = [x[1].double() for x in (straight, turns)]
    mean = sum(x.mean(0) for x in aux) / 2
    std = (sum(((x - mean) ** 2).mean(0) for x in aux) / 2).sqrt()
    return (
        straight,
        turns,
        mean.float().cpu().numpy(),
        std.float().cpu().numpy(),
        hashes,
    )


def fit(data, seed, route, path, device):
    straight, turns, mean, std, source = data
    torch.manual_seed(seed)
    model = build("none").to(device).train()
    model.context_route = route
    model.set_aux_stats(mean, std)
    ema = deepcopy(model).eval().requires_grad_(False)
    x, y, schedule = paired_indices(
        seed, STEPS, 192, 192, len(straight[0]), len(turns[0]), device
    )
    hashes = dict(source, init_state=state_digest(model), schedule=schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=1e-4)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STEPS, eta_min=0.00002
    )
    losses = []
    for i in range(STEPS):
        batch = [
            torch.cat([a[x[i]], b[y[i]]]) for a, b in zip(straight, turns, strict=True)
        ]
        optimizer.zero_grad(set_to_none=True)
        loss = model.flow_loss(*batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        anneal.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.02)
        if (i + 1) % 400 == 0:
            losses.append(float(loss.detach()))
            print(route, seed, i + 1, losses[-1], flush=True)
    ema.save(path)
    info = dict(
        route=route,
        seed=seed,
        batch=384,
        steps=STEPS,
        lr=0.0004,
        torch=torch.__version__,
        parameters=sum(t.numel() for t in model.parameters()),
        losses=losses,
        train_frames=[len(straight[0]), len(turns[0])],
        hashes=hashes,
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=list(ROUTES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.root / "route13"
    out.mkdir(exist_ok=True, parents=True)
    data = inputs(args.root, args.device)
    for seed in SEEDS:
        for route in args.routes:
            path = out / f"{route}_s{seed}.pt"
            if path.with_suffix(".json").exists():
                j = json.loads(path.with_suffix(".json").read_text())
                if (
                    j["checkpoint_sha256"] != sha256(path.read_bytes()).hexdigest()
                    or j["steps"] != STEPS
                    or any(j["hashes"][k] != v for k, v in data[-1].items())
                ):
                    raise ValueError("Inconsistent cached experiment")
                continue
            fit(data, seed, route, path, args.device)


if __name__ == "__main__":
    main()
