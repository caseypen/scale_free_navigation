"""Recompute all paired contrasts from individual episodes, without the study's aggregation functions."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path("runs/theory_v2")


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def pct(x):
    return round(float(np.mean(x)) * 100, 2)


def bootstrap(mapping):
    values = np.array(list(mapping.values()), float)
    n = len(values)
    idx = np.random.default_rng(20261222).integers(0, n, size=(30000, n))
    stats = values[idx].sum(axis=1)
    lo, hi = np.percentile(100 * (stats[:, 0] / stats[:, 1]), [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


previous = None
for tag, d in [("bc", "p03_eval"), ("ppo", "p03_eval_final")]:
    path = root / d
    files = sorted(path.glob("*.jsonl"))
    rows = [r for p in files for r in read(p)]
    j = json.loads((path / f"summary_{tag}.json").read_text())
    groups = defaultdict(dict)
    keys = {(r["axis"], r["mode"], r["rep"], r["key"]) for r in rows}
    print(
        tag, [(p.name, len(read(p))) for p in files], len(keys), "distinct episode keys"
    )
    assert len(keys) == len(rows) == 7488
    if previous is not None:
        assert previous == keys
    previous = keys
    for r in rows:
        groups[r["axis"], r["mode"], r["rep"]][r["key"]] = r
    mismatch = []
    matched = 0
    for axis, mode in sorted({k[:2] for k in groups}):
        maps = {k: groups[axis, mode, k] for k in "ABC"}
        assert maps["A"].keys() == maps["B"].keys() == maps["C"].keys()
        if axis in j["results"][mode]:
            res = j["results"][mode][axis]
            comparisons = j["contrasts"][mode][axis]
        elif tag == "ppo":
            comparisons = json.loads((path / "summary_ppo_fleet.json").read_text())[
                mode
            ][axis]
            res = comparisons["results"]
        else:
            res = comparisons = {}
        data = {}
        for k, mp in maps.items():
            g = list(mp.values())
            data[k] = dict(
                n=len(g),
                **{
                    label: pct([x[col] for x in g])
                    for label, col in [
                        ("strict", "strict"),
                        ("arrival", "arrival"),
                        ("cr", "collision"),
                        ("s2", "s2_rate"),
                    ]
                },
            )
            data[k]["s2"] = round(100.0 * float(np.mean([x["s2_rate"] for x in g])), 1)
            if res and data[k] != res[k]:
                mismatch.append((mode, axis, k, data[k], res[k]))
        print(
            mode,
            axis,
            "n/rep",
            len(g),
            "strict/arrival/cr/s2 %",
            *[list(x.values())[1:] for x in data.values()],
        )
        for a, b in ["CA", "CB", "BA"]:
            scores = defaultdict(lambda: np.zeros(2))
            by_seed = defaultdict(list)
            by_name = defaultdict(list)
            pairs = []
            for key in sorted(maps[a]):
                x, y = maps[a][key], maps[b][key]
                assert all(
                    x[k] == y[k]
                    for k in ["course", "split", "layout_seed", "train_seed"]
                )
                diff = x["strict"] - y["strict"]
                by_seed[x["train_seed"]].append(diff)
                by_name[x["split"]].append(diff)
                scores[x["layout_seed"]] += [diff, 1]
                pairs.append((x["strict"], y["strict"]))
            v, w = np.array(pairs).T
            out = {
                "n_pairs": len(pairs),
                "n_clusters": len(scores),
                "r1_pct": pct(v),
                "r2_pct": pct(w),
                "delta_pp": round(100 * float(v.mean() - w.mean()), 2),
                "ci95": bootstrap(scores),
            }
            if tag == "ppo" and axis == "unseen_combo" and a == "C":
                matrix = np.array(
                    [
                        [
                            np.mean(
                                [
                                    maps[a][k]["strict"] - maps[b][k]["strict"]
                                    for k, x in maps[a].items()
                                    if x["train_seed"] == sd and x["layout_seed"] == ls
                                ]
                            )
                            for ls in sorted(scores)
                        ]
                        for sd in (31, 47, 83)
                    ]
                )
                gen = np.random.default_rng(20261222)
                sims = matrix[
                    gen.integers(3, size=(30000, 3, 1)),
                    gen.integers(8, size=(30000, 1, 8)),
                ].mean(axis=(1, 2))
                print(
                    "  paired seed x layout percentile sensitivity",
                    a,
                    b,
                    np.round(100 * np.percentile(sims, [2.5, 97.5]), 2),
                )
            label = a + "-" + b
            if comparisons:
                if out != comparisons[label]:
                    mismatch.append((mode, axis, label, out, comparisons[label]))
                else:
                    matched += 1
            if a == "C" or axis == "unseen_combo":
                print(
                    " ",
                    label,
                    "clusters",
                    len(scores),
                    "delta",
                    out["delta_pp"],
                    "CI",
                    out["ci95"],
                    "wins/losses",
                    sum(v > w),
                    sum(v < w),
                    "seed pp",
                    [pct(by_seed[s]) for s in (31, 47, 83)],
                    "split pp",
                    {k: pct(v) for k, v in by_name.items()}
                    if axis == "unseen_combo"
                    else "",
                )
    print("matched contrasts", matched, "mismatches incl summaries", mismatch)


def groupdata(p):
    group = defaultdict(dict)
    for row in read(p):
        k = (
            row.get("group", row.get("tag")),
            row.get("robot", row.get("suite", row.get("bucket"))),
        )
        id_ = tuple(
            row.get(c)
            for c in (
                "robot",
                "suite",
                "bucket",
                "course",
                "split",
                "world",
                "scenario",
                "seed",
            )
        )
        assert id_ not in group[k]
        group[k][id_] = row
    return group


def strict(r):
    return int(r.get("strict", r.get("success")))


def collision(r):
    return int(r.get("collided", r.get("collision", r.get("outcome") == "collision")))


for p in sorted((root / "p0_fixed_runN350ema").glob("*.jsonl")):
    old = groupdata(root / "rl_s1_sota_runN350ema" / p.name)
    print(p.name, len(read(p)))
    for key, mp in groupdata(p).items():
        orig = old[key]
        assert mp.keys() == orig.keys()
        assert all(
            r.get("scene_hash") == orig[k].get("scene_hash") for k, r in mp.items()
        )
        print(
            key,
            len(mp),
            "strict old/new",
            sum(map(strict, orig.values())),
            sum(map(strict, mp.values())),
            "collisions old/new",
            sum(map(collision, orig.values())),
            sum(map(collision, mp.values())),
            "S2%",
            pct([x["s2_rate"] for x in mp.values()]),
            "median p50",
            np.median([x["p50_ms"] for x in mp.values()]),
        )
for p in sorted((root / "p0_stage0").glob("*.jsonl")):
    print(p.name, len(read(p)))
    groups = groupdata(p)
    for key, mp in groups.items():
        assert all(
            mp.keys() == other.keys()
            for key2, other in groups.items()
            if key[1] == key2[1]
        )
        print(
            key,
            len(mp),
            "strict,collision",
            sum(map(strict, mp.values())),
            sum(map(collision, mp.values())),
            "S2%, recovery%",
            *[
                pct([x[col] for x in mp.values()])
                if col in next(iter(mp.values()))
                else "NA"
                for col in ("s2_rate", "s2_rec_rate")
            ],
        )

print("Stage 0 field contrasts. Strict percentage points for zero minus projected.")
ir = read(root / "p0_stage0/irsim_stage0.jsonl")
for prop in ["analytic", "runN", "v1"]:
    vectors = []
    for bucket in ["turns_visible", "turns_tracked"]:

        def lookup(field, bucket=bucket, prop=prop):
            return {
                (r["seed"], r["course"], r["split"]): strict(r)
                for r in ir
                if r["bucket"] == bucket and r["tag"] == f"C_{prop}_{field}"
            }

        zero, proj = lookup("zero"), lookup("proj")
        assert zero.keys() == proj.keys()
        clusters = defaultdict(lambda: np.zeros(2))
        for k in sorted(zero):
            clusters[k[0]] += [zero[k] - proj[k], 1]
        print(
            prop,
            bucket,
            round((sum(zero.values()) - sum(proj.values())) * 100 / len(zero), 2),
            bootstrap(clusters),
        )
        vectors.append(clusters)
    vis, tracked = vectors
    contrast = {k: [tracked[k][0] - vis[k][0], vis[k][1]] for k in vis}
    print(
        prop,
        "tracked minus visible",
        round(100 * sum(z[0] for z in contrast.values()) / 72, 2),
        bootstrap(contrast),
    )
