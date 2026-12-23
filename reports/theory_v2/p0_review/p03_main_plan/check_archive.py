"""Read existing P0-3 artifacts and audit planning arithmetic. No rollout or training."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("runs/theory_v2")
spec = json.loads((HERE / "design.json").read_text())
plan = spec["formal"]


def read_ir(file):
    grouped = {rep: {} for rep in "ABC"}
    for row in map(json.loads, file.read_text().splitlines()):
        if row["axis"] != spec["historical_axis"] or row["mode"] != "pure_s1":
            continue
        arm = grouped[row["rep"]]
        assert row["key"] not in arm
        arm[row["key"]] = row
    return grouped


def count_outcomes(rows):
    return {
        "episodes": len(rows),
        "strict": sum(x["strict"] for x in rows),
        "collision": sum(x["collision"] for x in rows),
    }


def paired_summary(bc, ppo):
    results = {}
    keys = sorted(bc["A"])
    assert len(keys) == 216
    old_seeds = spec["historical_seeds"]
    assert {x["train_seed"] for x in bc["A"].values()} == set(old_seeds)
    for rep in "ABC":
        first, last = bc[rep], ppo[rep]
        assert sorted(first) == sorted(last) == keys
        assert all(
            row[k][f] == bc["A"][k][f]
            for row in (first, last)
            for k in keys
            for f in ("train_seed", "layout_seed", "course", "split")
        )
        stats = {}
        for label, table in [("bc", first), ("ppo", last)]:
            rows = list(table.values())
            stats[label] = count_outcomes(rows)
            for attr, items in [("course", plan["courses"]), ("train_seed", old_seeds)]:
                stats[label][attr] = {
                    str(a): count_outcomes([r for r in rows if r[attr] == a])
                    for a in items
                }
        stats["bc_strict_to_ppo_collision"] = sum(
            first[k]["strict"] * last[k]["collision"] for k in keys
        )
        stats["bc_strict_to_ppo_strict"] = sum(
            first[k]["strict"] * last[k]["strict"] for k in keys
        )
        results[rep] = stats
    for other in ("A", "B"):
        by_seed = [
            100
            * mean(
                ppo["C"][k]["strict"] - ppo[other][k]["strict"]
                for k in keys
                if ppo["C"][k]["train_seed"] == s
            )
            for s in old_seeds
        ]
        results["ppo_C_minus_" + other] = {
            "by_seed_pp": [round(x, 2) for x in by_seed],
            "sample_sd_pp": round(stdev(by_seed), 2),
        }
    return results


def planning_overlap():
    out = {}
    for p in sorted((ROOT / "p03_data").glob("*.npz")):
        with np.load(p) as z:
            aux, seed, act = z["aux"], z["seed"], z["act"]
        assert aux.shape == (len(seed), 16)
        keep = ~(
            (abs(act[:, 0, 0]) < 0.10) & (abs(act[:, 0, 1]) < 0.14) & (aux[:, 2] > 0.60)
        )
        _, idx, inv = np.unique(seed, return_index=True, return_inverse=True)
        # See examples/p03_models.py, log Pi starts at index 5.
        weak = np.exp(aux[:, 7].astype(float)) <= plan["holdout"]["braking_lte"]
        long = np.exp(aux[:, 9].astype(float)) >= plan["holdout"]["linear_lag_gte"]
        assert np.array_equal(weak, weak[idx][inv]) and np.array_equal(
            long, long[idx][inv]
        )
        out[p.stem] = {
            "unique_domain_seeds": len(idx),
            "kept_frames": int(keep.sum()),
            "weak_only": int((weak[idx] & ~long[idx]).sum()),
            "long_only": int((~weak[idx] & long[idx]).sum()),
            "new_holdout_episodes": int((weak[idx] & long[idx]).sum()),
            "new_holdout_kept_frames": int((weak & long & keep).sum()),
        }
        if p.stem.startswith("d3_"):
            courses = ["fast_cut_in", "dyna_barn", "gate_sync", "blind_rand_occ"]
            out[p.stem]["min_v_by_course"] = {
                c: dict(
                    Counter(
                        str(float(x))
                        for x in aux[idx[(seed[idx] - 830000) % 4 == i], 15]
                    )
                )
                for i, c in enumerate(courses)
            }
    assert len(out) == 4
    return out


def audit_design():
    seeds = plan["training_seeds"]
    assert len(set(seeds)) == len(seeds) and not set(seeds).intersection(
        spec["historical_seeds"] + [plan["development_seed"]]
    )
    assert plan["pilot"]["training_seed"] == plan["development_seed"]
    assert plan["pilot"]["schedule_iterations"] == plan["ppo"]["iterations"]
    assert plan["development_rng_root"] != plan["test_rng_root"]
    assert plan["bc"]["batch"] == sum(plan["bc"]["domain_counts"])
    cells = []
    for b, brange in plan["braking"].items():
        for t, trange in plan["linear_lag"].items():
            flags = {
                v <= plan["holdout"]["braking_lte"]
                and lag >= plan["holdout"]["linear_lag_gte"]
                for v in brange
                for lag in trange
            }
            assert flags == {[b, t] == plan["test_cell"]}
            cells.append((b, t))
    timing = []
    for rep in "ABC":
        for seed in spec["historical_seeds"]:
            bc = json.loads((ROOT / f"p03_models/bc_{rep}_s{seed}.json").read_text())
            ppo = json.loads(
                (ROOT / f"p03_models/ppo_{rep}_s{seed}_log.jsonl")
                .read_text()
                .splitlines()[-1]
            )
            timing.append(bc["elapsed_s"] + ppo["elapsed_s"])
    arms = len(plan["arms"])
    nrun = arms * len(seeds)
    cfg = plan["ppo"]
    batch = cfg["n_envs"] * cfg["rollout_steps"]
    assert (
        batch % cfg["minibatch"] == 0
        and cfg["iterations"] == cfg["checkpoints_at_iterations"][-1]
    )
    steps = cfg["iterations"] * batch
    updates = steps * cfg["epochs"] // cfg["minibatch"]
    unit = plan["blocks"] * len(plan["courses"])
    domain_counts = plan["bc"]["domain_counts"]
    mirrored = np.arange(sum(domain_counts)) >= sum(domain_counts) // 2
    return {
        "old_train_elapsed_seconds": timing,
        "old_bc_mirrored_counts_under_default_batch": [
            int(x.sum()) for x in np.split(mirrored, np.cumsum(domain_counts)[:-1])
        ],
        "dev_episodes_per_arm_per_checkpoint": (
            plan["development_blocks"] * len(plan["courses"]) * (len(cells) - 1)
        ),
        "planned_formal_train_runs": nrun,
        "planned_ppo_steps_per_run": steps,
        "planned_ppo_steps_total": steps * nrun,
        "planned_updates_per_run": updates,
        "planned_anchor_draws_per_run": updates * cfg["anchor_per_update"],
        "planned_primary_cell_episodes_per_arm_per_stage": unit * len(seeds),
        "planned_episodes_per_arm_per_stage": unit * len(cells) * len(seeds),
        "planned_formal_eval_total": unit * len(cells) * nrun * len(plan["stages"]),
        "serial_training_hours_at_old_mean_excludes_eval_and_pilot": round(
            nrun * mean(timing) / 3600, 2
        ),
    }


if __name__ == "__main__":
    bc = read_ir(ROOT / "p03_eval/eval_bc.jsonl")
    ppo = read_ir(ROOT / "p03_eval_final/eval_ppo.jsonl")
    print(
        json.dumps(
            {
                "design_sha256": hashlib.sha256(
                    (HERE / "design.json").read_bytes()
                ).hexdigest(),
                "historical_primary": paired_summary(bc, ppo),
                "historical_data_against_proposed_split": planning_overlap(),
                "budget": audit_design(),
            },
            indent=2,
        )
    )
