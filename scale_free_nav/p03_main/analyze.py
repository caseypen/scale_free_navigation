"""Pre-registered two-way paired bootstrap analysis for the clean representation study.

Implements every statistical check specified in `p03_main_plan/README.md` §4 and `design.json`:
  - Integrity verification of `freeze.json`, `weight_lock.json`, `test_manifest.json`,
    per-file model weight hashes, and exact 27,648-episode pairing.
  - Equal course weighting within each `(training_seed, layout_block, cell)`.
  - 30,000 paired two-way bootstrap resamples (`seed=2026122402`) independently sampling
    with replacement along both `training_seed` (8) and `layout_block` (48), sharing
    resampling indices across all arms, stages, and factorial cells.
  - Pre-specified comparisons:
      (1) Primary: held-out cell (`weak_long`) C - A
      (2) Mechanism: held-out cell (`weak_long`) C - B'
      (3) Interaction: held-out diff minus mean of 3 seen cells, plus 2x2 Difference-in-Differences
      (4) Training interaction: PPO - BC per arm, C(PPO) - A(BC), BC-strict -> PPO-collision counts
  - Per-seed breakdown, leave-one-seed-out sensitivity, paired win/tie/loss counts,
    outcome breakdowns (strict / low_margin / collision / timeout), per-course rates,
    and single-method inference latency quantiles (`p50_ms`, `p95_ms`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import ARMS, CELLS, CFG, COURSES, ROOT, SEEDS, checksum, digest, save_json
from .evaluate import check_pairing, manifest

STAGES = (0, 86)  # 0 = bc_8000, 86 = ppo_ema_final
SEEN_CELLS = ("strong_short", "strong_long", "weak_short")
HELD_CELL = "weak_long"


def _load_and_verify() -> list[dict]:
    freeze = json.loads((ROOT / "freeze.json").read_text())
    wlock = json.loads((ROOT / "weight_lock.json").read_text())
    cases = manifest(True)
    assert freeze["cases_sha256"] == digest(cases), "test manifest mismatch"
    assert wlock["freeze"] == checksum(ROOT / "freeze.json"), "weight_lock freeze mismatch"
    weights = wlock["weights"]

    rows: list[dict] = []
    for seed in SEEDS:
        for it in STAGES:
            for arm in ARMS:
                path = ROOT / "test" / f"{arm}{seed}_{it}.jsonl"
                assert path.is_file(), f"Missing test evaluation file: {path}"
                part = [json.loads(line) for line in path.read_text().splitlines()]
                assert len(part) == len(cases), f"Row count mismatch in {path}"
                expected_w = weights[f"{arm}{seed}_{it}"]
                assert all(r["weight"] == expected_w for r in part), f"Weight hash mismatch in {path}"
                rows.extend(part)

    expected_total = len(SEEDS) * len(STAGES) * len(ARMS) * len(cases)
    check_pairing(rows, expected_total)
    return rows


def _build_tensor(rows: list[dict], metric: str) -> np.ndarray:
    """Return array of shape (len(ARMS), len(STAGES), len(CELLS), len(SEEDS), blocks)
    averaging equally over the 3 courses inside each (seed, block, cell)."""
    n_blocks = int(CFG["blocks"])
    arm_i = {a: i for i, a in enumerate(ARMS)}
    st_i = {s: i for i, s in enumerate(STAGES)}
    cell_i = {c: i for i, c in enumerate(CELLS)}
    seed_i = {s: i for i, s in enumerate(SEEDS)}
    course_i = {c: i for i, c in enumerate(COURSES)}

    raw = np.full(
        (len(ARMS), len(STAGES), len(CELLS), len(SEEDS), n_blocks, len(COURSES)),
        np.nan,
        dtype=np.float64,
    )
    for r in rows:
        val = float(r[metric]) if metric in r else float(r["outcome"] == metric)
        raw[
            arm_i[r["arm"]],
            st_i[r["iteration"]],
            cell_i[r["cell"]],
            seed_i[r["seed"]],
            int(r["block"]),
            course_i[r["course"]],
        ] = val
    assert np.isfinite(raw).all(), f"Missing entries in metric tensor for {metric}"
    return raw.mean(axis=-1)


def _boot_stat(diff_sb: np.ndarray, idx_s: np.ndarray, idx_b: np.ndarray) -> dict:
    """Two-way paired bootstrap over (seed, block) matrix `diff_sb` of shape (S, B)."""
    # Compute mean over blocks for each (draw, seed) then average across resampled seeds
    # Equivalent to sampling S seeds and B blocks independently and taking the SxB mean:
    # mean_{i,j} M[s_i, b_j] = mean_i ( mean_j M[s_i, b_j] )
    n_s, _ = diff_sb.shape
    # Step 1: for each draw d and original seed s, average M[s, idx_b[d, :]] -> shape (D, S)
    # Chunk draws to keep memory small (~25 MB peak for 30,000 draws).
    n_draws = len(idx_s)
    boots = np.empty(n_draws, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_draws, chunk):
        end = min(n_draws, start + chunk)
        ib = idx_b[start:end]  # (C, B)
        is_ = idx_s[start:end]  # (C, S)
        # diff_sb[:, ib] -> (S, C, B) -> mean over B -> (S, C) -> transpose (C, S)
        seed_means = diff_sb[:, ib].mean(axis=2).T
        boots[start:end] = np.take_along_axis(seed_means, is_, axis=1).mean(axis=1)

    est = 100.0 * float(diff_sb.mean())
    lo, hi = np.percentile(100.0 * boots, [2.5, 97.5])
    by_seed = [round(100.0 * float(diff_sb[i].mean()), 2) for i in range(n_s)]
    loso = [
        round(100.0 * float(np.delete(diff_sb, i, axis=0).mean()), 2)
        for i in range(n_s)
    ]
    return {
        "delta_pp": round(est, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "ci_excludes_zero_pos": bool(lo > 0.0),
        "by_seed_pp": dict(zip([str(s) for s in SEEDS], by_seed)),
        "seed_sd_pp": round(float(np.std(by_seed, ddof=1)), 2),
        "leave_one_seed_out_pp": dict(zip([str(s) for s in SEEDS], loso)),
        "loso_range_pp": [min(loso), max(loso)],
    }


def _paired_ep_counts(rows: list[dict], cell: str, stage: int, a1: str, a2: str) -> dict:
    m1 = {
        (r["seed"], r["block"], r["course"]): r["strict"]
        for r in rows
        if r["cell"] == cell and r["iteration"] == stage and r["arm"] == a1
    }
    m2 = {
        (r["seed"], r["block"], r["course"]): r["strict"]
        for r in rows
        if r["cell"] == cell and r["iteration"] == stage and r["arm"] == a2
    }
    assert m1.keys() == m2.keys()
    only1 = sum(1 for k in m1 if m1[k] == 1 and m2[k] == 0)
    only2 = sum(1 for k in m1 if m1[k] == 0 and m2[k] == 1)
    both1 = sum(1 for k in m1 if m1[k] == 1 and m2[k] == 1)
    both0 = sum(1 for k in m1 if m1[k] == 0 and m2[k] == 0)
    return {
        "n_episodes": len(m1),
        f"{a1}_only": only1,
        f"{a2}_only": only2,
        "both_strict": both1,
        "both_fail": both0,
    }


def analyze() -> dict:
    rows = _load_and_verify()
    strict_t = _build_tensor(rows, "strict")
    coll_t = _build_tensor(rows, "collision")
    lowm_t = _build_tensor(rows, "low_margin")
    tout_t = _build_tensor(rows, "timeout")

    n_draws = int(CFG["resampling"]["draws"])
    rng = np.random.default_rng(int(CFG["resampling"]["seed"]))
    n_seeds = len(SEEDS)
    n_blocks = int(CFG["blocks"])
    idx_s = rng.integers(0, n_seeds, size=(n_draws, n_seeds))
    idx_b = rng.integers(0, n_blocks, size=(n_draws, n_blocks))

    arm_i = {a: i for i, a in enumerate(ARMS)}
    st_i = {s: i for i, s in enumerate(STAGES)}
    cell_i = {c: i for i, c in enumerate(CELLS)}
    stage_names = {0: "bc_8000", 86: "ppo_ema_final"}

    # Per-(arm, stage, cell) rates and transitions
    table = {}
    for arm in ARMS:
        ai = arm_i[arm]
        table[arm] = {}
        for st in STAGES:
            si = st_i[st]
            sname = stage_names[st]
            table[arm][sname] = {}
            for cell in CELLS:
                ci = cell_i[cell]
                sub = [r for r in rows if r["arm"] == arm and r["iteration"] == st and r["cell"] == cell]
                table[arm][sname][cell] = {
                    "episodes": len(sub),
                    "strict_pct": round(100.0 * float(strict_t[ai, si, ci].mean()), 2),
                    "collision_pct": round(100.0 * float(coll_t[ai, si, ci].mean()), 2),
                    "low_margin_pct": round(100.0 * float(lowm_t[ai, si, ci].mean()), 2),
                    "timeout_pct": round(100.0 * float(tout_t[ai, si, ci].mean()), 2),
                    "by_course_strict_pct": {
                        c: round(100.0 * float(np.mean([r["strict"] for r in sub if r["course"] == c])), 2)
                        for c in COURSES
                    },
                    "p50_ms_median": round(float(np.median([r["p50_ms"] for r in sub])), 3),
                    "p95_ms_median": round(float(np.median([r["p95_ms"] for r in sub])), 3),
                }

    # BC -> PPO transitions per arm and cell
    transitions = {}
    for arm in ARMS:
        transitions[arm] = {}
        for cell in CELLS:
            bc_m = {
                (r["seed"], r["block"], r["course"]): r
                for r in rows
                if r["arm"] == arm and r["iteration"] == 0 and r["cell"] == cell
            }
            ppo_m = {
                (r["seed"], r["block"], r["course"]): r
                for r in rows
                if r["arm"] == arm and r["iteration"] == 86 and r["cell"] == cell
            }
            assert bc_m.keys() == ppo_m.keys()
            transitions[arm][cell] = {
                "episodes": len(bc_m),
                "bc_strict": sum(r["strict"] for r in bc_m.values()),
                "ppo_strict": sum(r["strict"] for r in ppo_m.values()),
                "bc_strict_to_ppo_strict": sum(
                    1 for k in bc_m if bc_m[k]["strict"] and ppo_m[k]["strict"]
                ),
                "bc_strict_to_ppo_collision": sum(
                    1 for k in bc_m if bc_m[k]["strict"] and ppo_m[k]["collision"]
                ),
                "bc_collision": sum(r["collision"] for r in bc_m.values()),
                "ppo_collision": sum(r["collision"] for r in ppo_m.values()),
            }

    # Pre-specified comparisons (strict & collision)
    comparisons = {}
    for metric_name, tens in (("strict", strict_t), ("collision", coll_t)):
        comp = {}
        for st in STAGES:
            si = st_i[st]
            sname = stage_names[st]
            for label, a1, a2 in (("C_minus_A", "C", "A"), ("C_minus_B_prime", "C", "B"), ("B_prime_minus_A", "B", "A")):
                per_cell = {}
                for cell in CELLS:
                    diff_sb = tens[arm_i[a1], si, cell_i[cell]] - tens[arm_i[a2], si, cell_i[cell]]
                    per_cell[cell] = _boot_stat(diff_sb, idx_s, idx_b)
                    if metric_name == "strict":
                        per_cell[cell]["paired_counts"] = _paired_ep_counts(rows, cell, st, a1, a2)
                # Comparison (3): held-out diff minus mean of 3 seen cells
                d_held = tens[arm_i[a1], si, cell_i[HELD_CELL]] - tens[arm_i[a2], si, cell_i[HELD_CELL]]
                d_seen_mean = np.mean(
                    [tens[arm_i[a1], si, cell_i[c]] - tens[arm_i[a2], si, cell_i[c]] for c in SEEN_CELLS],
                    axis=0,
                )
                # 2x2 Difference-in-Differences: weak_long - weak_short - strong_long + strong_short
                d_did = (
                    (tens[arm_i[a1], si, cell_i["weak_long"]] - tens[arm_i[a2], si, cell_i["weak_long"]])
                    - (tens[arm_i[a1], si, cell_i["weak_short"]] - tens[arm_i[a2], si, cell_i["weak_short"]])
                    - (tens[arm_i[a1], si, cell_i["strong_long"]] - tens[arm_i[a2], si, cell_i["strong_long"]])
                    + (tens[arm_i[a1], si, cell_i["strong_short"]] - tens[arm_i[a2], si, cell_i["strong_short"]])
                )
                comp[f"{sname}|{label}"] = {
                    "cells": per_cell,
                    "held_minus_seen_mean": _boot_stat(d_held - d_seen_mean, idx_s, idx_b),
                    "did_2x2": _boot_stat(d_did, idx_s, idx_b),
                }
        # Comparison (4): PPO - BC per arm, and C(PPO) - A(BC)
        for arm in ARMS:
            per_cell = {}
            for cell in CELLS:
                diff_sb = tens[arm_i[arm], st_i[86], cell_i[cell]] - tens[arm_i[arm], st_i[0], cell_i[cell]]
                per_cell[cell] = _boot_stat(diff_sb, idx_s, idx_b)
            comp[f"ppo_minus_bc|{arm}"] = per_cell
        comp["C_ppo_minus_A_bc"] = {
            cell: _boot_stat(
                tens[arm_i["C"], st_i[86], cell_i[cell]] - tens[arm_i["A"], st_i[0], cell_i[cell]],
                idx_s,
                idx_b,
            )
            for cell in CELLS
        }
        comparisons[metric_name] = comp

    summary = {
        "total_episodes": len(rows),
        "seeds": SEEDS,
        "blocks": n_blocks,
        "bootstrap_draws": n_draws,
        "bootstrap_seed": int(CFG["resampling"]["seed"]),
        "freeze_sha256": checksum(ROOT / "freeze.json"),
        "weight_lock_sha256": checksum(ROOT / "weight_lock.json"),
        "rates": table,
        "transitions": transitions,
        "comparisons": comparisons,
    }
    return summary


def format_markdown(summary: dict) -> str:
    lines = [
        "# Clean Representation Study — Pre-Registered Statistical Summary",
        "",
        f"- Total verified paired episodes: **{summary['total_episodes']:,}** "
        f"({len(summary['seeds'])} seeds × {summary['blocks']} layout blocks × 3 courses × 4 cells × 3 arms × 2 stages)",
        f"- Bootstrap: **{summary['bootstrap_draws']:,}** two-way paired draws (`seed={summary['bootstrap_seed']}`)",
        f"- `freeze.json` SHA-256: `{summary['freeze_sha256']}`",
        f"- `weight_lock.json` SHA-256: `{summary['weight_lock_sha256']}`",
        "",
        "## Strict Arrival Rate (%) Across Factorial Cells",
        "",
        "| Stage | Cell | A (Points) | B' (Matched-Clock Ideal) | C (Full DCSVF) | C − A [95% CI] | C − B' [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rates = summary["rates"]
    sc = summary["comparisons"]["strict"]
    for st_name in ("bc_8000", "ppo_ema_final"):
        for cell in CELLS:
            ra = rates["A"][st_name][cell]["strict_pct"]
            rb = rates["B"][st_name][cell]["strict_pct"]
            rc = rates["C"][st_name][cell]["strict_pct"]
            ca = sc[f"{st_name}|C_minus_A"]["cells"][cell]
            cb = sc[f"{st_name}|C_minus_B_prime"]["cells"][cell]
            tag = f"**{cell} (HELD-OUT)**" if cell == HELD_CELL else cell
            lines.append(
                f"| {st_name} | {tag} | {ra:.2f}% | {rb:.2f}% | {rc:.2f}% | "
                f"{ca['delta_pp']:+.2f} [{ca['ci95_pp'][0]:+.2f}, {ca['ci95_pp'][1]:+.2f}] | "
                f"{cb['delta_pp']:+.2f} [{cb['ci95_pp'][0]:+.2f}, {cb['ci95_pp'][1]:+.2f}] |"
            )

    lines += [
        "",
        "## Collision Rate (%) Across Factorial Cells",
        "",
        "| Stage | Cell | A | B' | C | C − A [95% CI] | C − B' [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    cc = summary["comparisons"]["collision"]
    for st_name in ("bc_8000", "ppo_ema_final"):
        for cell in CELLS:
            ra = rates["A"][st_name][cell]["collision_pct"]
            rb = rates["B"][st_name][cell]["collision_pct"]
            rc = rates["C"][st_name][cell]["collision_pct"]
            ca = cc[f"{st_name}|C_minus_A"]["cells"][cell]
            cb = cc[f"{st_name}|C_minus_B_prime"]["cells"][cell]
            tag = f"**{cell}**" if cell == HELD_CELL else cell
            lines.append(
                f"| {st_name} | {tag} | {ra:.2f}% | {rb:.2f}% | {rc:.2f}% | "
                f"{ca['delta_pp']:+.2f} [{ca['ci95_pp'][0]:+.2f}, {ca['ci95_pp'][1]:+.2f}] | "
                f"{cb['delta_pp']:+.2f} [{cb['ci95_pp'][0]:+.2f}, {cb['ci95_pp'][1]:+.2f}] |"
            )

    lines += [
        "",
        "## Pre-Specified Interaction & Training Dynamics (Strict Arrival)",
        "",
    ]
    for label in ("ppo_ema_final|C_minus_A", "ppo_ema_final|C_minus_B_prime"):
        hs = sc[label]["held_minus_seen_mean"]
        did = sc[label]["did_2x2"]
        lines.append(
            f"- `{label}` held-out minus seen mean: **{hs['delta_pp']:+.2f} pp** "
            f"[{hs['ci95_pp'][0]:+.2f}, {hs['ci95_pp'][1]:+.2f}]; "
            f"2×2 DiD: **{did['delta_pp']:+.2f} pp** [{did['ci95_pp'][0]:+.2f}, {did['ci95_pp'][1]:+.2f}]"
        )
    c_ppo_a_bc = sc["C_ppo_minus_A_bc"][HELD_CELL]
    lines.append(
        f"- Held-out `C(PPO) − A(BC)`: **{c_ppo_a_bc['delta_pp']:+.2f} pp** "
        f"[{c_ppo_a_bc['ci95_pp'][0]:+.2f}, {c_ppo_a_bc['ci95_pp'][1]:+.2f}]"
    )
    for arm in ARMS:
        d = sc[f"ppo_minus_bc|{arm}"][HELD_CELL]
        tr = summary["transitions"][arm][HELD_CELL]
        lines.append(
            f"- Held-out `{arm}` PPO − BC: **{d['delta_pp']:+.2f} pp** "
            f"[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}] "
            f"(BC strict {tr['bc_strict']} → PPO strict {tr['ppo_strict']}, "
            f"BC strict → PPO collision: {tr['bc_strict_to_ppo_collision']})"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=Path, default=ROOT / "analysis_summary.json")
    p.add_argument("--out-md", type=Path, default=ROOT / "analysis_summary.md")
    args = p.parse_args()
    summary = analyze()
    save_json(args.out_json, summary)
    args.out_md.write_text(format_markdown(summary))
    print(format_markdown(summary), flush=True)


if __name__ == "__main__":
    main()
