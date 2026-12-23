"""Check the joint table before training, including post-filter support."""

import itertools
import json
from collections import Counter

import numpy as np

from .collect import CROSS
from .core import CELLS, CFG, COURSES, DOMAINS, ROOT, checksum, held, save_json


def keep_mask(a, u):
    return ~((abs(u[:, 0, 0]) < 0.10) & (abs(u[:, 0, 1]) < 0.14) & (a[:, 2] > 0.60))


def audit():
    summary = {}
    seeds = set()
    for d, domain in enumerate(DOMAINS, 1):
        file = ROOT / "data" / (domain + ".npz")
        rows = [
            json.loads(line)
            for line in file.with_suffix(".jsonl").read_text().splitlines()
        ]
        meta = json.loads(file.with_suffix(".json").read_text())
        assert checksum(file) == meta["sha256"]
        assert meta["attempts"] == len(rows) == CFG["bc_attempts"][d - 1]
        assert Counter(r["outcome"] for r in rows) == meta["counts"]
        for r in rows:
            assert r["seed"] not in seeds
            seeds.add(r["seed"])
            for key in ("cap", "executed"):
                p = r[key]
                assert not held(p["braking"], p["linear_lag"])
        with np.load(file) as z:
            a, u, idx = z["aux"], z["act"], z["seed"]
            b, c = z["field_b"], z["field_c"]
            f, pts = z["fp_verts"], z["raw_pts"]
        assert all(
            len(x) == meta["frames"] and np.isfinite(x).all()
            for x in [a, u, idx, b, c, f, pts]
        )
        assert np.array_equal(b[:, [0, 1, 3]], c[:, [0, 1, 3]])
        assert np.any(b[:, 2] != c[:, 2])
        assert not held(*np.exp(a[:, [7, 9]].astype(float).T)).any()
        keep = keep_mask(a, u)
        accepted = set(idx[keep].tolist())
        assert Counter(idx.tolist()) == {
            r["seed"]: r["frames"] for r in rows if r["frames"]
        }
        offset = 0
        support = Counter()
        for r in rows:
            if r["frames"] == 0:
                continue
            sl = slice(offset, offset + r["frames"])
            assert np.all(idx[sl] == r["seed"])
            assert np.allclose(np.exp(a[sl, 7]), r["executed"]["braking"])
            assert np.allclose(np.exp(a[sl, 9]), r["executed"]["linear_lag"])
            n = len(r["vertices"])
            assert np.all(f[sl, :, 2].sum(axis=1) == n) and np.allclose(
                f[sl, :n, :2], r["vertices"]
            )
            if r["seed"] in accepted:
                support[(r["course"], r["cell"], r["min_v"])] += 1
            offset += r["frames"]
        if d in (2, 3):
            keys = set(
                itertools.product(
                    COURSES if d == 2 else CROSS,
                    CELLS[:3] if d == 2 else ["mixed"],
                    [-1.0, 0.0],
                )
            )
            assert set(support) == keys, keys - set(support)
            assert set(
                Counter((r["course"], r["cell"], r["min_v"]) for r in rows).values()
            ) == {36 if d == 2 else 80}
        summary[domain] = {
            **meta,
            "kept_frames": int(keep.sum()),
            "kept_episodes": len(accepted),
            "max_vertices": int(f[:, :, 2].sum(1).max()),
            "retained_above_8_vertices": int((f[keep, :, 2].sum(1) > 8).sum()),
            "b_c_f2_changed_frames": int(np.any(b[:, 2] != c[:, 2], axis=(1, 2)).sum()),
            "attempt_log": checksum(file.with_suffix(".jsonl")),
            "support": {"|".join(map(str, k)): v for k, v in sorted(support.items())}
            if d in (2, 3)
            else {},
            "braking_lag_hist": np.histogram2d(
                *np.exp(a[keep][:, [7, 9]].T),
                bins=[
                    [0, 0.7, 0.94, 0.98, 1.42, 1.7, 10],
                    [0, 0.13, 0.20, 0.316, 0.33, 0.39, 1],
                ],
            )[0]
            .astype(int)
            .tolist(),
        }
    return summary


if __name__ == "__main__":
    stats = audit()
    save_json(ROOT / "verified_data.json", stats)
    for d, v in stats.items():
        print(d, v["kept_frames"], v["kept_episodes"], v["max_vertices"], v["support"])
