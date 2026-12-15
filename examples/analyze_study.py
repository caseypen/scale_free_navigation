"""Reproducible statistical analysis and integrity audit for runs/study.

Computes paired differences and environment-seed cluster bootstrap 95% CIs
(deterministic RNG, B=4000) across all completed independent study suites.
Pilot/dev runs (710xxx-719xxx, pilot, iddev, mag_invalid, test_collect) are
explicitly excluded from confirmatory tables.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STUDY = Path("runs/study")
RNG_SEED = 20261212
N_BOOT = 4000


def load_run(name: str):
    d = STUDY / name
    ep = d / "episodes.jsonl"
    cfg_p = d / "config.json"
    if not ep.exists() or not cfg_p.exists():
        return None, None
    cfg = json.loads(cfg_p.read_text())
    rows = [json.loads(line) for line in ep.open() if line.endswith("\n")]
    if cfg.get("count") is not None and len(rows) != cfg["count"]:
        return cfg, None  # Incomplete; never mix partial results into tables
    return cfg, rows


def cluster_rate_ci(rows, metric_fn, cluster_key="seed", n_boot=N_BOOT):
    """Cluster-bootstrap 95% CI over environment seeds."""
    by_c = defaultdict(list)
    for r in rows:
        by_c[r[cluster_key]].append(float(metric_fn(r)))
    keys = sorted(by_c)
    means = np.array([np.mean(by_c[k]) for k in keys], dtype=float)
    counts = np.array([len(by_c[k]) for k in keys], dtype=float)
    point = float(np.sum(means * counts) / np.sum(counts))
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = np.sum(means[idx] * counts[idx], axis=1) / np.sum(counts[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_delta_ci(
    rows_a, rows_b, key_fields, metric_fn, cluster_key="seed", n_boot=N_BOOT
):
    """Paired difference (A - B) with cluster-bootstrap 95% CI over environment seeds."""
    map_a = {tuple(r[k] for k in key_fields): r for r in rows_a}
    map_b = {tuple(r[k] for k in key_fields): r for r in rows_b}
    if len(map_a) != len(rows_a) or len(map_b) != len(rows_b):
        raise ValueError(f"Duplicate pairing keys for {key_fields}")
    if map_a.keys() != map_b.keys():
        raise ValueError(f"Unmatched scenes for {key_fields}")
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None
    by_c = defaultdict(list)
    for k in common:
        ra, rb = map_a[k], map_b[k]
        for field in ("scene_hash", "capability", "traffic_hash"):
            if field in ra and field in rb and ra[field] != rb[field]:
                raise ValueError(f"Mismatched {field} at {k}")
        by_c[ra[cluster_key]].append(float(metric_fn(ra)) - float(metric_fn(rb)))
    keys = sorted(by_c)
    means = np.array([np.mean(by_c[k]) for k in keys], dtype=float)
    counts = np.array([len(by_c[k]) for k in keys], dtype=float)
    point = float(np.sum(means * counts) / np.sum(counts))
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = np.sum(means[idx] * counts[idx], axis=1) / np.sum(counts[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        n_pairs=len(common),
        n_clusters=len(keys),
        delta=point,
        lo=float(lo),
        hi=float(hi),
    )


def summarize_irsim(rows):
    n = len(rows)
    succ, slo, shi = cluster_rate_ci(rows, lambda r: r["outcome"] == "success")
    coll, clo, chi = cluster_rate_ci(rows, lambda r: r["outcome"] == "collision")
    tout = sum(r["outcome"] == "timeout" for r in rows) / n
    succ_t = [r["time_star"] for r in rows if r["outcome"] == "success"]
    all_t = [r["time_star"] for r in rows]
    tot_steps = max(1, sum(r["steps"] for r in rows))
    s2 = sum(r.get("s2_steps", 0) for r in rows) / tot_steps
    iv = sum(r.get("interventions", 0) for r in rows) / tot_steps
    return dict(
        n=n,
        succ=succ,
        succ_ci=(slo, shi),
        coll=coll,
        coll_ci=(clo, chi),
        tout=tout,
        t_succ=float(np.mean(succ_t)) if succ_t else float("nan"),
        t_all=float(np.mean(all_t)),
        s2=s2,
        iv=iv,
    )


def fmt_pct(x, ci=None):
    if ci is None:
        return f"{x * 100:5.1f}%"
    return f"{x * 100:5.1f}% [{ci[0] * 100:4.1f}, {ci[1] * 100:4.1f}]"


def fmt_delta(d):
    if d is None:
        return "N/A"
    return f"{d['delta'] * 100:+5.1f}pp [{d['lo'] * 100:+5.1f}, {d['hi'] * 100:+5.1f}] (n={d['n_pairs']})"


def filt(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def main():
    summary = {}
    print("================================================================")
    print("1. INTEGRITY & COMPLETENESS AUDIT")
    print("================================================================")
    complete = {}
    incomplete = []
    for p in sorted(STUDY.glob("*/episodes.jsonl")):
        name = p.parent.name
        cfg_p = p.parent / "config.json"
        if not cfg_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text())
        want = cfg.get("count")
        got = sum(row.endswith(b"\n") for row in p.open("rb"))
        if want is not None and got == want:
            complete[name] = [
                json.loads(line) for line in p.open() if line.endswith("\n")
            ]
        else:
            incomplete.append((name, got, want))
    print(f"Complete runs: {len(complete)} | Incomplete/data dirs: {incomplete}")

    # Cross-machine reproducibility check
    if "nn_bc_31" in complete and "paircheck" in complete:
        a, b = complete["nn_bc_31"], complete["paircheck"]
        same_o = sum(x["outcome"] == y["outcome"] for x, y in zip(a, b))
        same_s = sum(x["steps"] == y["steps"] for x, y in zip(a, b))
        print(
            f"Cross-machine paircheck vs nn_bc_31: {same_o}/{len(a)} outcomes, {same_s}/{len(a)} steps identical"
        )
        summary["paircheck"] = dict(n=len(a), same_outcome=same_o, same_steps=same_s)

    # 2. MAIN NN & ABLATIONS (810000, 9 crossing courses, 3 seeds 31/47/83)
    print("\n================================================================")
    print("2. MAIN NN, REPRESENTATION & NON-LEARNING BASELINES (810000, 9 CROSSINGS)")
    print("================================================================")
    groups_81 = [
        ("v4_flow (s4)", ["nn_v4_4"], None),
        ("ft_target (Flow)", ["nn_target_31", "nn_target_47", "nn_target_83"], None),
        ("ft_mix (Flow)", ["nn_mix_31", "nn_mix_47", "nn_mix_83"], None),
        ("ft_brake (Flow)", ["nn_brake_31", "nn_brake_47", "nn_brake_83"], None),
        ("ft_bc (BC target)", ["nn_bc_31", "nn_bc_47", "nn_bc_83"], None),
        ("ft_bcmix (BC mix)", ["nn_bcmix_31", "nn_bcmix_47", "nn_bcmix_83"], None),
        (
            "ft_bcfocus (BC brake)",
            ["nn_bcfocus_31", "nn_bcfocus_47", "nn_bcfocus_83"],
            None,
        ),
        (
            "ft_scratch (BC scratch)",
            ["nn_scratch_31", "nn_scratch_47", "nn_scratch_83"],
            None,
        ),
        (
            "ft_nofield (BC -field)",
            ["nn_nofield_31", "nn_nofield_47", "nn_nofield_83"],
            None,
        ),
        (
            "ft_nopolar (BC -polar)",
            ["nn_nopolar_31", "nn_nopolar_47", "nn_nopolar_83"],
            None,
        ),
        ("ft_nopi (BC -pi)", ["nn_nopi_31", "nn_nopi_47", "nn_nopi_83"], None),
    ]
    base_81 = [
        ("field (no-learn)", "base_cross", "field"),
        ("dwa (no-learn)", "base_cross", "dwa"),
        ("mode (Flow z=0)", "base_cross", "mode"),
        ("mean16 (Flow avg16)", "base_cross", "mean16"),
        ("field_gate (64x2)", "base_cross_gate_flow", "field_gate"),
        ("s1_gate Flow (64x2)", "base_cross_gate_flow", "s1_gate"),
        ("s1_gate BC (64x2)", "base_cross_gate_bc", "s1_gate"),
    ]
    for sensor in ("visible", "tracked"):
        print(f"\n--- Sensor: {sensor} ---")
        for label, names, _ in groups_81:
            present = [complete[n] for n in names if n in complete]
            if not present:
                continue
            per_seed = [summarize_irsim(filt(rows, sensor=sensor)) for rows in present]
            pooled = summarize_irsim(
                [r for rows in present for r in filt(rows, sensor=sensor)]
            )
            spread = ""
            if len(per_seed) > 1:
                vals = [s["succ"] * 100 for s in per_seed]
                spread = f" seeds=[{', '.join(f'{v:.1f}' for v in vals)}]"
            print(
                f"  {label:24s} succ={fmt_pct(pooled['succ'], pooled['succ_ci'])} "
                f"coll={pooled['coll'] * 100:5.1f}% t*={pooled['t_succ']:5.2f}{spread}"
            )
        for label, dname, pol in base_81:
            if dname not in complete:
                continue
            rows = filt(complete[dname], sensor=sensor, policy=pol)
            if not rows:
                continue
            st = summarize_irsim(rows)
            print(
                f"  {label:24s} succ={fmt_pct(st['succ'], st['succ_ci'])} "
                f"coll={st['coll'] * 100:5.1f}% t*={st['t_succ']:5.2f} s2={st['s2'] * 100:5.1f}%"
            )

    # Key paired deltas on 810000
    print("\n--- Key Paired Deltas on 810000 (tracked) ---")
    kf81 = ("seed", "course", "split")
    pairs_81 = [
        ("BC_s31 - Flow_v4 (tracked)", "nn_bc_31", "s1", "nn_v4_4", "s1"),
        ("BC_s31 - BC_nofield_s31 (tracked)", "nn_bc_31", "s1", "nn_nofield_31", "s1"),
        ("BC_nopolar_s31 - BC_s31 (tracked)", "nn_nopolar_31", "s1", "nn_bc_31", "s1"),
        ("BC_nopi_s31 - BC_s31 (tracked)", "nn_nopi_31", "s1", "nn_bc_31", "s1"),
        ("BC_scratch_s31 - BC_s31 (tracked)", "nn_scratch_31", "s1", "nn_bc_31", "s1"),
        ("BCmix_s31 - BC_s31 (tracked)", "nn_bcmix_31", "s1", "nn_bc_31", "s1"),
        ("field - BC_s31 (tracked)", "base_cross", "field", "nn_bc_31", "s1"),
        ("field - Flow_v4 (tracked)", "base_cross", "field", "nn_v4_4", "s1"),
        ("field - dwa (tracked)", "base_cross", "field", "base_cross", "dwa"),
    ]
    for label, da, pa, db, pb in pairs_81:
        if da in complete and db in complete:
            ra = filt(complete[da], sensor="tracked", policy=pa)
            rb = filt(complete[db], sensor="tracked", policy=pb)
            d = paired_delta_ci(ra, rb, kf81, lambda r: r["outcome"] == "success")
            print(f"  {label:38s}: {fmt_delta(d)}")

    # 3. SENSING FACTORIZATION, PACKET DELAY/NOISE & RISK CONTROLS (820000)
    print("\n================================================================")
    print("3. SENSING FACTORIZATION, PACKET AGE/NOISE & RISK GUARDS (820000)")
    print("================================================================")
    sens_sources = [
        (
            "BC s1",
            "sense_controls",
            "s1",
            ["ray_pos", "track_pos", "disc_hit"],
            "none",
            0,
        ),
        ("BC s1", "control_blind", "s1", ["visible"], "none", 0),
        ("BC s1", "bc_safety", "s1", ["tracked"], "none", 0),
        (
            "Flow s1",
            "sense_flow",
            "s1",
            ["ray_pos", "track_pos", "visible", "disc_hit", "tracked"],
            "none",
            0,
        ),
        ("BC -field", "sense_nofield", "s1", ["visible", "tracked"], "none", 0),
    ]
    print("--- 2x2 Velocity x Visibility x Surface Factorization ---")
    for model_lbl, dname, pol, sensors, guard, delay in sens_sources:
        if dname not in complete:
            continue
        for s in sensors:
            rs = filt(complete[dname], policy=pol, sensor=s, guard=guard, delay=delay)
            if not rs:
                continue
            st = summarize_irsim(rs)
            print(
                f"  {model_lbl:10s} {s:10s} succ={fmt_pct(st['succ'], st['succ_ci'])} coll={st['coll'] * 100:5.1f}% t*={st['t_succ']:5.2f}"
            )

    print("\n--- Risk Guards & MPPI on 820000 ---")
    risk_rows = [
        (
            "reflex tracked none",
            "control_reflex",
            dict(policy="reflex", sensor="tracked", guard="none"),
        ),
        (
            "reflex tracked yield",
            "control_reflex",
            dict(policy="reflex", sensor="tracked", guard="yield"),
        ),
        (
            "BC s1 tracked none",
            "bc_safety",
            dict(policy="s1", sensor="tracked", guard="none"),
        ),
        (
            "BC s1 tracked yield",
            "bc_safety",
            dict(policy="s1", sensor="tracked", guard="yield"),
        ),
        (
            "Flow s1 tracked yield",
            "risk_broad",
            dict(policy="s1", sensor="tracked", guard="yield"),
        ),
        (
            "cold tracked none",
            "risk_mppi",
            dict(policy="cold", sensor="tracked", guard="none"),
        ),
        (
            "hybrid tracked none",
            "risk_mppi",
            dict(policy="hybrid", sensor="tracked", guard="none"),
        ),
        (
            "cold tracked yield",
            "risk_mppi_guard",
            dict(policy="cold", sensor="tracked", guard="yield"),
        ),
        (
            "hybrid tracked yield",
            "risk_mppi_guard",
            dict(policy="hybrid", sensor="tracked", guard="yield"),
        ),
        (
            "BC s1 visible none",
            "control_blind",
            dict(policy="s1", sensor="visible", guard="none"),
        ),
        (
            "BC s1 visible yield",
            "risk_extra",
            dict(policy="s1", sensor="visible", guard="yield"),
        ),
        (
            "BC s1 visible blind",
            "risk_extra",
            dict(policy="s1", sensor="visible", guard="blind"),
        ),
        (
            "BC s1 visible slow",
            "control_blind",
            dict(policy="s1", sensor="visible", guard="slow"),
        ),
        (
            "BC s1 visible both",
            "control_blind",
            dict(policy="s1", sensor="visible", guard="both"),
        ),
        (
            "cold visible none",
            "risk_mppi",
            dict(policy="cold", sensor="visible", guard="none"),
        ),
        (
            "hybrid visible none",
            "risk_mppi",
            dict(policy="hybrid", sensor="visible", guard="none"),
        ),
    ]
    for lbl, dname, kw in risk_rows:
        if dname not in complete:
            continue
        rs = filt(complete[dname], **kw)
        if not rs:
            continue
        st = summarize_irsim(rs)
        empty_rs = filt(rs, course="gate_empty")
        empty_t = (
            np.mean([r["time_star"] for r in empty_rs if r["outcome"] == "success"])
            if empty_rs
            else float("nan")
        )
        print(
            f"  {lbl:24s} succ={fmt_pct(st['succ'], st['succ_ci'])} "
            f"t*={st['t_succ']:5.2f} empty_t*={empty_t:5.2f} iv={st['iv'] * 100:4.1f}% s2={st['s2'] * 100:5.1f}%"
        )

    print("\n--- Packet Delay, Extrapolation, Noise & 20% Loss (820000, BC s1) ---")
    for dname in ("age1", "age2", "age4"):
        if dname not in complete:
            continue
        rows = complete[dname]
        combos = sorted({(r["delay"], r["guard"], r["sensor"]) for r in rows})
        for delay, guard, sens in combos:
            rs = filt(rows, delay=delay, guard=guard, sensor=sens)
            st = summarize_irsim(rs)
            print(
                f"  d={delay} {guard:5s} {sens:10s} succ={fmt_pct(st['succ'], st['succ_ci'])} coll={st['coll'] * 100:5.1f}% t*={st['t_succ']:5.2f} iv={st['iv'] * 100:4.1f}%"
            )

    # 4. EIGHT STANDARD ROUTES (820100)
    print("\n================================================================")
    print("4. EIGHT STANDARD ROUTES & COMPUTE BUDGET (820100, visible, n=864)")
    print("================================================================")
    route_items = [
        ("cold 64x2", "route_std", "cold"),
        ("warm Flow 64x2", "route_std", "warm"),
        ("hybrid Flow 64x2", "route_std", "hybrid"),
        ("s1 Flow", "route_std", "s1"),
        ("cold 24x1", "route_low", "cold"),
        ("warm Flow 24x1", "route_low", "warm"),
        ("hybrid Flow 24x1", "route_low", "hybrid"),
        ("s1 BC s31", "route_bc", "s1"),
        ("hybrid BC s31 64x2", "route_bc", "hybrid"),
        ("warm BC s31 24x1", "route_bc_low", "warm"),
        ("hybrid BC s31 24x1", "route_bc_low", "hybrid"),
        ("s1 BC s47", "route_bc_47", "s1"),
        ("hybrid BC s47 64x2", "route_bc_47", "hybrid"),
        ("s1 BC s83", "route_bc_83", "s1"),
        ("hybrid BC s83 64x2", "route_bc_83", "hybrid"),
        ("s1 BCmix s31", "route_bcmix_31", "s1"),
        ("hybrid BCmix s31 64x2", "route_bcmix_31", "hybrid"),
        ("field (no-learn)", "route_base", "field"),
        ("dwa (no-learn)", "route_base", "dwa"),
        ("mode Flow", "route_base", "mode"),
        ("mean16 Flow", "route_base", "mean16"),
        ("field_gate 64x2", "route_gate_std", "field_gate"),
        ("s1_gate Flow 64x2", "route_gate_std", "s1_gate"),
        ("field_gate 24x1", "route_gate_low", "field_gate"),
        ("s1_gate Flow 24x1", "route_gate_low", "s1_gate"),
        ("s1_gate BC 64x2", "route_bc_gate_std", "s1_gate"),
        ("s1_gate BC 24x1", "route_bc_gate_low", "s1_gate"),
    ]
    for lbl, dname, pol in route_items:
        if dname not in complete:
            continue
        rs = filt(complete[dname], policy=pol)
        if not rs:
            continue
        st = summarize_irsim(rs)
        print(
            f"  {lbl:24s} succ={fmt_pct(st['succ'], st['succ_ci'])} coll={st['coll'] * 100:5.1f}% tout={st['tout'] * 100:4.1f}% t*={st['t_succ']:5.2f} s2={st['s2'] * 100:5.1f}%"
        )

    # Paired deltas on 820100
    print("\n--- Key Paired Deltas on 820100 (8 routes) ---")
    pairs_route = [
        ("hybrid_64x2 - cold_64x2", "route_std", "hybrid", "route_std", "cold"),
        ("warm_24x1 - cold_24x1", "route_low", "warm", "route_low", "cold"),
        ("hybrid_24x1 - cold_24x1", "route_low", "hybrid", "route_low", "cold"),
        ("field - cold_64x2", "route_base", "field", "route_std", "cold"),
        ("field - hybrid_64x2", "route_base", "field", "route_std", "hybrid"),
        ("field - s1_Flow", "route_base", "field", "route_std", "s1"),
        ("field - dwa", "route_base", "field", "route_base", "dwa"),
        (
            "s1_gate_Flow_64x2 - hybrid_64x2",
            "route_gate_std",
            "s1_gate",
            "route_std",
            "hybrid",
        ),
        ("s1_BC_s31 - s1_Flow", "route_bc", "s1", "route_std", "s1"),
        ("hybrid_BC_s31 - hybrid_Flow", "route_bc", "hybrid", "route_std", "hybrid"),
    ]
    for lbl, da, pa, db, pb in pairs_route:
        if da in complete and db in complete:
            d = paired_delta_ci(
                filt(complete[da], policy=pa),
                filt(complete[db], policy=pb),
                kf81,
                lambda r: r["outcome"] == "success",
            )
            print(f"  {lbl:34s}: {fmt_delta(d)}")

    # Per-course breakdown for key policies on 820100
    if "route_std" in complete and "route_base" in complete:
        print("\n--- 820100 Per-Course Success Rate (%) ---")
        courses_r = sorted({r["course"] for r in complete["route_std"]})
        print(f"  {'policy':18s} " + " ".join(f"{c[:10]:>10s}" for c in courses_r))
        for lbl, dname, pol in [
            ("cold_64x2", "route_std", "cold"),
            ("hybrid_64x2", "route_std", "hybrid"),
            ("cold_24x1", "route_low", "cold"),
            ("hybrid_24x1", "route_low", "hybrid"),
            ("s1_Flow", "route_std", "s1"),
            ("s1_BC_s31", "route_bc", "s1"),
            ("field", "route_base", "field"),
            ("dwa", "route_base", "dwa"),
            ("field_gate_64", "route_gate_std", "field_gate"),
            ("s1_gate_64", "route_gate_std", "s1_gate"),
        ]:
            if dname not in complete:
                continue
            rs = filt(complete[dname], policy=pol)
            vals = []
            for c in courses_r:
                sub = filt(rs, course=c)
                vals.append(
                    f"{sum(r['outcome'] == 'success' for r in sub) / len(sub) * 100:9.1f}%"
                )
            print(f"  {lbl:18s} " + " ".join(vals))

    # 5. COMPOSITIONAL TURNS (820200)
    print("\n================================================================")
    print("5. COMPOSITIONAL TURNS (820200, gate_bend/split/slalom, tracked, n=288)")
    print("================================================================")
    turn_items = [
        ("reflex", "turn_reflex", "reflex"),
        ("dwa", "turn_base", "dwa"),
        ("field", "turn_base", "field"),
        ("mode Flow", "turn_base", "mode"),
        ("s1 Flow", "turn_standard", "s1"),
        ("cold 64x2", "turn_standard", "cold"),
        ("hybrid Flow 64x2", "turn_standard", "hybrid"),
        ("s1 BC s31", "turn_bc", "s1"),
        ("hybrid BC s31 64x2", "turn_bc", "hybrid"),
        ("s1 BC s47", "turn_bc_47", "s1"),
        ("hybrid BC s47", "turn_bc_47", "hybrid"),
        ("s1 BC s83", "turn_bc_83", "s1"),
        ("hybrid BC s83", "turn_bc_83", "hybrid"),
        ("s1 BCmix s31", "turn_bcmix_31", "s1"),
        ("hybrid BCmix s31", "turn_bcmix_31", "hybrid"),
        ("field_gate 64x2", "turn_gate", "field_gate"),
        ("s1_gate Flow 64x2", "turn_gate", "s1_gate"),
        ("s1_gate BC 64x2", "turn_bc_gate", "s1_gate"),
    ]
    for guard in ("none", "yield"):
        print(f"\n--- Guard: {guard} ---")
        for lbl, dname, pol in turn_items:
            if dname not in complete:
                continue
            rs = filt(complete[dname], policy=pol, guard=guard)
            if not rs:
                continue
            st = summarize_irsim(rs)
            by_c = {
                c: sum(r["outcome"] == "success" for r in filt(rs, course=c))
                / len(filt(rs, course=c))
                * 100
                for c in ("gate_bend", "gate_split", "gate_slalom")
            }
            print(
                f"  {lbl:20s} succ={fmt_pct(st['succ'], st['succ_ci'])} "
                f"bend={by_c['gate_bend']:5.1f}% split={by_c['gate_split']:5.1f}% slalom={by_c['gate_slalom']:5.1f}% "
                f"t*={st['t_succ']:5.2f} s2={st['s2'] * 100:5.1f}% iv={st['iv'] * 100:4.1f}%"
            )

    # 6. ONLINE SYSTEM ID (OFFLINE 835000 + CLOSED-LOOP 830000)
    print("\n================================================================")
    print("6. ONLINE SYSTEM IDENTIFICATION (OFFLINE 835000 & CLOSED-LOOP 830000)")
    print("================================================================")
    if "id_probe" in complete:
        rows = complete["id_probe"]
        for noise in (0.012, 0.035):
            print(f"--- Offline id_probe (noise={noise}, step=48 & step=96) ---")
            for prof in ("steady", "pulse", "change"):
                sub = [r for r in rows if r["noise"] == noise and r["profile"] == prof]
                for step_k in ("48", "96"):
                    acc = (
                        sum(
                            r["estimates"][step_k]["delay_est"] == r["delay"]
                            for r in sub
                        )
                        / len(sub)
                        * 100
                    )
                    nom_d = np.mean(
                        [
                            r["estimates"][step_k]["methods"]["nominal"][
                                "distance_error_abs"
                            ]
                            for r in sub
                        ]
                    )
                    fix_d = np.mean(
                        [
                            r["estimates"][step_k]["methods"]["fixed_id"][
                                "distance_error_abs"
                            ]
                            for r in sub
                        ]
                    )
                    jnt_d = np.mean(
                        [
                            r["estimates"][step_k]["methods"]["joint"][
                                "distance_error_abs"
                            ]
                            for r in sub
                        ]
                    )
                    cau_u = (
                        np.mean(
                            [
                                r["estimates"][step_k]["methods"]["cautious"][
                                    "distance_error"
                                ]
                                < 0
                                for r in sub
                            ]
                        )
                        * 100
                    )
                    nom_u = (
                        np.mean(
                            [
                                r["estimates"][step_k]["methods"]["nominal"][
                                    "distance_error"
                                ]
                                < 0
                                for r in sub
                            ]
                        )
                        * 100
                    )
                    print(
                        f"  {prof:6s} k={step_k:2s}: delay_acc={acc:5.1f}% "
                        f"d_mae(nom/fix/jnt)={nom_d:.4f}/{fix_d:.4f}/{jnt_d:.4f}L "
                        f"underest(nom/caut)={nom_u:4.1f}%/{cau_u:4.1f}%"
                    )

    for dname in ("id_bc", "id_flow"):
        if dname not in complete:
            continue
        rows = complete[dname]
        print(f"\n--- Closed-loop {dname} (n={len(rows)}) ---")
        for drift in ("none", "load", "step"):
            print(f"  [drift={drift}]")
            for est in ("stale", "prior", "mean", "quantile", "probe", "true"):
                rs = filt(rows, drift=drift, estimator=est)
                if not rs:
                    continue
                st = summarize_irsim(rs)
                bm = np.mean([r["brake_mape"] for r in rs]) * 100
                lm = np.mean([r["lag_mape"] for r in rs]) * 100
                fb = np.mean([r["final_brake_error"] for r in rs]) * 100
                print(
                    f"    {est:9s} succ={fmt_pct(st['succ'], st['succ_ci'])} "
                    f"coll={st['coll'] * 100:5.1f}% t*={st['t_succ']:5.2f} "
                    f"brk_mape={bm:4.1f}% (end={fb:4.1f}%) lag_mape={lm:4.1f}%"
                )
            # Paired deltas vs stale for load/step
            if drift in ("load", "step"):
                stale_rs = filt(rows, drift=drift, estimator="stale")
                for est in ("mean", "quantile", "probe", "true"):
                    d = paired_delta_ci(
                        filt(rows, drift=drift, estimator=est),
                        stale_rs,
                        kf81,
                        lambda r: r["outcome"] == "success",
                    )
                    print(f"    delta({est} - stale): {fmt_delta(d)}")

    # 7. MAGROBOT (840000)
    print("\n================================================================")
    print("7. MAGROBOT CROSS-SCALE TRANSFER (840000, 6mm MICROROBOT)")
    print("================================================================")
    mag_runs = [
        n for n in ("mag_v4", "mag_bc", "mag_sense", "mag_baselines") if n in complete
    ]
    if mag_runs:
        # Check global scene_hash pairing across all mag runs for shared (course, seed)
        by_cs = defaultdict(set)
        for n in mag_runs:
            for r in complete[n]:
                by_cs[(r["course"], r["seed"])].add(r["scene_hash"])
        bad = sum(len(v) != 1 for v in by_cs.values())
        print(
            f"Global MagRobot scene_hash mismatches across {mag_runs}: {bad} / {len(by_cs)}"
        )
        for n in mag_runs:
            rows = complete[n]
            print(f"--- {n} (n={len(rows)}) ---")
            combos = sorted({(r["course"], r["sensor"], r["policy"]) for r in rows})
            for c, s, pol in combos:
                rs = filt(rows, course=c, sensor=s, policy=pol)
                succ, slo, shi = cluster_rate_ci(
                    rs, lambda r: r["outcome"] == "success"
                )
                coll = sum(r["outcome"] == "collision" for r in rs) / len(rs) * 100
                tout = sum(r["outcome"] == "timeout" for r in rs) / len(rs) * 100
                ts = [r["time_s"] for r in rs if r["outcome"] == "success"]
                mt = np.mean(ts) if ts else float("nan")
                s2 = (
                    sum(r["s2_steps"] for r in rs)
                    / max(1, sum(r["steps"] for r in rs))
                    * 100
                )
                print(
                    f"  {c:13s} {s:9s} {pol:7s} succ={fmt_pct(succ, (slo, shi))} coll={coll:4.1f}% tout={tout:4.1f}% t={mt:5.2f}s s2={s2:5.1f}%"
                )

        if "mag_v4" in complete:
            print("--- MagRobot Paired Deltas (all 5 courses, n=300 pairs) ---")
            kf_mag = ("seed", "course")
            for lbl, da, pa, db, pb in [
                ("hybrid_v4 - cold (known)", "mag_v4", "hybrid", "mag_v4", "cold"),
                ("s1_v4 - cold (known)", "mag_v4", "s1", "mag_v4", "cold"),
                (
                    "hybrid_bc - hybrid_v4 (known)",
                    "mag_bc",
                    "hybrid",
                    "mag_v4",
                    "hybrid",
                ),
                ("s1_bc - s1_v4 (known)", "mag_bc", "s1", "mag_v4", "s1"),
                ("field - cold (known)", "mag_baselines", "field", "mag_v4", "cold"),
                (
                    "field - hybrid_v4 (known)",
                    "mag_baselines",
                    "field",
                    "mag_v4",
                    "hybrid",
                ),
                ("dwa - cold (known)", "mag_baselines", "dwa", "mag_v4", "cold"),
            ]:
                if da in complete and db in complete:
                    ra = filt(complete[da], sensor="known", policy=pa)
                    rb = filt(complete[db], sensor="known", policy=pb)
                    d = paired_delta_ci(
                        ra, rb, kf_mag, lambda r: r["outcome"] == "success"
                    )
                    print(f"  {lbl:32s}: {fmt_delta(d)}")

    # 8. DYNABARN (850000)
    print("\n================================================================")
    print("8. DYNABARN 15 VALIDATION WORLDS AUDIT (850000)")
    print("================================================================")
    for n in ("dyna_bound", "dyna_main", "dyna_bc", "dyna_bc_s1"):
        if n not in complete:
            continue
        rows = complete[n]
        for pol, sens in sorted({(r["policy"], r["sensor"]) for r in rows}):
            rs = filt(rows, policy=pol, sensor=sens)
            # Cluster over independent worlds (15 worlds), NOT repeated seeds!
            succ, slo, shi = cluster_rate_ci(
                rs, lambda r: r["strict_arrival"], cluster_key="world"
            )
            coll = np.mean([r["collision"] for r in rs]) * 100
            s2 = np.mean([r["s2_trigger_rate"] for r in rs]) * 100
            ts = [r["elapsed_s"] for r in rs if r["strict_arrival"]]
            mt = np.mean(ts) if ts else float("nan")
            print(
                f"  {n:12s} {pol:7s} {sens:10s} strict={fmt_pct(succ, (slo, shi))} coll={coll:4.1f}% t={mt:5.2f}s s2={s2:5.1f}% (15 worlds)"
            )

    # 9. ISOLATED LATENCY
    lat_p = STUDY / "latency_iso" / "summary.json"
    if lat_p.exists():
        print("\n================================================================")
        print("9. ISOLATED SINGLE-THREAD LATENCY BENCHMARK")
        print("================================================================")
        lat = json.loads(lat_p.read_text())
        print("Meta:", lat["meta"])
        for k, v in lat["end_to_end"].items():
            print(
                f"  {k:20s} p50={v['p50_ms']:6.2f}ms p95={v['p95_ms']:6.2f}ms mean={v['mean_ms']:6.2f}ms s2={v['s2_rate'] * 100:5.1f}%"
            )
        print("  Components:")
        for k, v in lat["components"].items():
            print(f"    {k:24s} p50={v['p50_ms']:6.3f}ms p95={v['p95_ms']:6.3f}ms")


if __name__ == "__main__":
    main()
