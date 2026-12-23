"""Aggregate the observation-only audit wrappers. 'Returned' means controller output."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent


def get(name):
    return list(map(json.loads, (base / (name + ".jsonl")).read_text().splitlines()))


def trace(g, field):
    total = Counter()
    hit = good = 0
    for x in g:
        t = x[field]
        total.update(t)
        hit += int(t["rejected_final"] > 0)
        good += int(t["rejected_final"] > 0 and x.get("strict", 0))
    print(
        len(g),
        "totals",
        dict(total),
        "episodes with rejected final",
        hit,
        "strict with rejection / all strict",
        good,
        sum(r.get("strict", 0) for r in g),
    )


rows = get("check_eval")
p = [r for r in rows if r["axis"] == "unseen_combo"]
print("primary", len(p), "mismatch", sum(bool(r["delta"]) for r in p))
for k in "ABC":
    g = [r for r in p if r["mode"] == "dual_v2" and r["rep"] == k]
    print(k, "collisions", sum(r["collision"] for r in g))
    trace(g, "trace")
for path in ["check_eval", "batched", "fleet_batch"]:
    b = [r for r in get(path) if r["rep"] == "B" and r["train_seed"] == 83]
    print(
        path,
        len(b),
        "disagreements by axis and field",
        Counter((r["axis"], k) for r in b for k in r["delta"]),
    )
    print(
        "nonmatch rows",
        sum(bool(r["delta"]) for r in b),
        "first-in-batch for Zhou",
        sum(
            bool(r["delta"])
            for r in b
            if r["axis"] == "zhou_magrobot" and r["layout_seed"] % 8 == 0
        ),
    )
    print(
        "changed strict outcomes",
        [
            (x["key"], x["mode"], x["delta"]["strict"])
            for x in b
            if "strict" in x["delta"]
        ]
        if path != "check_eval"
        else "see grouped replays",
    )
v = get("replay/vel")
print(
    "Velocity study",
    len(v),
    "summary equal",
    json.loads((base / "replay/summary.json").read_text())
    == json.loads(Path("runs/theory_v2/p0_vel_cov/summary.json").read_text()),
)
for bucket in ["turns_visible", "B4_delay_loss"]:
    print(bucket)
    trace([r for r in v if r["bucket"] == bucket and r["vel_mode"] == "true"], "audit")
    sub = [r for r in v if r["bucket"] == bucket]

    def pairs(scope, mode, sub=sub):
        return {
            (r["course"], r["split"], r["seed"]): r
            for r in sub
            if r["scope"] == scope and r["vel_mode"] == mode
        }

    ref = pairs("policy_only", "true")
    for scope in ["policy_only", "full_system"]:
        for mode in ["zero", "flip"]:
            group = pairs(scope, mode)
            assert group.keys() == ref.keys()
            print(
                scope,
                mode,
                "strict and CR n",
                sum(r["strict"] for r in group.values()),
                sum(r["collision"] for r in group.values()),
                "strict pp,CI (intact - manipulated)",
                end=" ",
            )
            dif = np.array(
                [
                    np.mean(
                        [
                            ref[k]["strict"] - group[k]["strict"]
                            for k in ref
                            if k[-1] == sd
                        ]
                    )
                    for sd in sorted({k[-1] for k in ref})
                ]
            )
            print(
                round(100 * dif.mean(), 2),
                np.percentile(
                    np.random.default_rng(20261222)
                    .choice(dif, (30000, len(dif)))
                    .mean(axis=1)
                    * 100,
                    [2.5, 97.5],
                ).round(2),
            )
for delay in [0, 2]:
    g = [r for r in get("replay/cov") if r["delay"] == delay]
    horizons = [round(1 / r["dt"]) * r["dt"] for r in g]
    print(
        "coverage group",
        delay,
        len(g),
        "Kdt range",
        min(horizons),
        max(horizons),
        "actual packet:",
        dict(sum((Counter(r["audit"]) for r in g), Counter())),
    )
    for name in g[0]["step_cov"]:
        print(
            name,
            "covered and eligible windows",
            np.sum([x["step_cov"][name] for x in g], axis=0),
            "episode count",
            sum(x["ep_covered"][name] for x in g),
        )
