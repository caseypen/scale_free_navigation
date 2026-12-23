"""Reconstruct nominal capabilities independently and check against saved inputs."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from scale_free_nav.capabilities import (
    HOLDOUTS,
    RANGES,
    held_out_regions,
    sample_capability,
    sample_universal_capability,
)
from scale_free_nav.envs.barn_env import sample_shape_footprint

root = Path("runs/theory_v2")
models = root / "p03_models"
for name, digest in re.findall(
    r"`(ppo_\w+\.pt)`: `([0-9a-f]+)`",
    Path("reports/theory_v2/p0_review/REPLY_TO_CODEX.md").read_text(),
):
    actual = hashlib.sha256((models / name).read_bytes()).hexdigest()
    last = json.loads(
        (models / name.replace("ema.pt", "log.jsonl")).read_text().splitlines()[-1]
    )
    meta = json.loads(
        (models / name.replace("ppo", "bc").replace("_ema.pt", ".json")).read_text()
    )
    print(
        name,
        actual,
        "matches",
        actual == digest,
        "steps",
        last["steps"],
        "rollouts",
        last["iter"],
        "BC steps,params,loss",
        meta["steps"],
        meta["n_params"],
        meta["losses"][-1],
    )
evals = {
    json.loads(s)["layout_seed"]
    for p in (root / "p03_eval_final").glob("eval*.jsonl")
    for s in p.read_text().splitlines()
}
total = np.zeros(5, dtype=int)
for p in sorted((root / "p03_data").glob("*.npz")):
    with np.load(p) as z:
        data = {k: z[k] for k in z}
    aux, act, seeds = data["aux"], data["act"], data["seed"]
    keep = ~(
        (abs(act[:, 0, 0]) < 0.10) & (abs(act[:, 0, 1]) < 0.14) & (aux[:, 2] > 0.60)
    )
    expect = {
        "raw_pts": (32, 7),
        "fp_verts": (12, 3),
        "aux": (16,),
        "field_b": (4, 11, 11),
        "field_c": (4, 11, 11),
        "act": (8, 2),
        "seed": (),
    }
    assert all(
        data[k].shape == (len(aux), *shape) and np.isfinite(data[k]).all()
        for k, shape in expect.items()
    )
    uniq, indices, inv = np.unique(seeds, return_index=True, return_inverse=True)
    reconstructed = []
    regions = []
    inside = []
    for seed in uniq:
        gen = np.random.default_rng(int(seed))
        if p.stem.startswith(("d1", "d4")):
            cap = sample_universal_capability(gen)
            aspect = (
                sample_shape_footprint(gen, cap.aspect, shape_dr=True)[1]
                if p.stem.startswith("d1")
                else np.clip(cap.aspect, 0.28, 0.90)
            )
            cap = replace(cap, aspect=float(aspect))
        else:
            cap = sample_capability(gen, "train")
        reconstructed.append(list(vars(cap).values())[2:])
        inside.append(
            all(lo <= getattr(cap, k) <= hi for k, (lo, hi) in RANGES.items())
        )
        regions.append(held_out_regions(cap))
    err = np.max(abs(np.array(reconstructed)[inv] - np.exp(aux[:, 5:12].astype(float))))
    print(
        p.stem,
        "nominal Pi max error",
        err,
        "episode count",
        len(uniq),
        "range",
        min(uniq),
        max(uniq),
        "numeric seed intersection",
        sorted(map(int, evals.intersection(uniq))),
    )
    assert err < 1e-6
    held = np.array([bool(a) for a in regions])
    print("inside entire IR box and holdout", sum(held & inside))
    print(
        "region counts",
        Counter(regions),
        "examples",
        [(int(u), v) for u, v in zip(uniq, regions) if v][:3],
    )
    print("held rows", Counter(regions[i] for i in inv if regions[i]))
    subtotal = np.array(
        [len(aux), sum(keep), sum(held), sum(held[inv]), sum(held[inv] & keep)]
    )
    print("N, kept, held ep, held frames, held kept", subtotal)
    total += subtotal
print("total", total)
for sp in HOLDOUTS:
    caps = [
        sample_capability(np.random.default_rng(i), sp) for i in range(972000, 972008)
    ]
    print(
        sp,
        "change L,V to midpoints",
        Counter(held_out_regions(replace(c, length=0.615, speed=0.85)) for c in caps),
    )
