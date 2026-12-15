"""Aggregate all locked-seed Zhou STTRL-DVO vs. Scale-Free Meta-FT (Safe-PPO) results.

Combines:
  - Full 11,204-ep locked baseline (`runs/zhou_locked_baseline/episodes.jsonl`)
  - 3-seed Safe-PPO (`s31`, `s47`, `s83`) on Schema-3 (`eval_ft_s*_schema3_v2`) &
    stabilized 9-Scenario Stress + Schema-3 cross-eval (`eval_ft_s*_all9_v3`)
  - Equal-budget STTRL-FT (`15k/30k/60k/100k`) on 9-Scenario Stress & Schema-3 (`eval_sttrl_ft_all9`)
  - Ablations: Ungated Meta-PPO, Scratch DCSVF-PPO, and cost logs

Verifies ZERO `scene_hash` mismatches across all merged files, averages across training seeds
per (scenario, seed) layout first, and computes 10,000-draw paired bootstrap 95% CIs.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "runs"

STRESS_ALL9 = ("static", "dynamic", "dynamic_goal", "delay02_dyn", "large_dyn", "scale_9.75mm", "square", "vessel", "maze")
STRESS_DYN4 = ("dynamic", "dynamic_goal", "delay02_dyn", "large_dyn")
STRESS_STAT5 = ("static", "scale_9.75mm", "square", "vessel", "maze")


def _load_jsonl(path: Path, rename_group: dict[str, str] | None = None, seed_tag: str | None = None) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.open():
        r = json.loads(line)
        if rename_group and r["group"] in rename_group:
            r["group"] = rename_group[r["group"]]
        if seed_tag:
            r["method_id"] = f"{r['group']}_{seed_tag}"
        out.append(r)
    return out


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    rows: list[dict] = []
    # 1. Baseline
    rows.extend(_load_jsonl(RUNS / "zhou_locked_baseline" / "episodes.jsonl"))

    # 2. 3-seed Safe-PPO v2 (Schema-3)
    for sd, prefix, fn in [
        ("s31", "sppo2_", RUNS / "eval_ft_s31_schema3_v2" / "episodes.jsonl"),
        ("s47", "s47_", RUNS / "eval_ft_s47_schema3_v2" / "episodes.jsonl"),
        ("s83", "s83_", RUNS / "eval_ft_s83_schema3_v2" / "episodes.jsonl"),
    ]:
        rmap = {
            f"{prefix}15k_s1": "safeppo_15k_s1",
            f"{prefix}30k_s1": "safeppo_30k_s1",
            f"{prefix}60k_s1": "safeppo_60k_s1",
            f"{prefix}100k_s1": "safeppo_100k_s1",
            f"{prefix}15k_vfg": "safeppo_15k_vfg",
            f"{prefix}30k_vfg": "safeppo_30k_vfg",
            f"{prefix}60k_vfg": "safeppo_60k_vfg",
            f"{prefix}100k_vfg": "safeppo_100k_vfg",
        }
        rows.extend(_load_jsonl(fn, rmap, seed_tag=sd))

    # 3. 3-seed Stabilized Safe-PPO (All-9 Stress + Cross-Eval on Schema-3)
    for sd in ("s31", "s47", "s83"):
        fn = RUNS / f"eval_ft_{sd}_all9_v3" / "episodes.jsonl"
        rmap = {
            f"v3_{sd}_15k_s1": "safeppo_all9_15k_s1",
            f"v3_{sd}_30k_s1": "safeppo_all9_30k_s1",
            f"v3_{sd}_60k_s1": "safeppo_all9_60k_s1",
            f"v3_{sd}_100k_s1": "safeppo_all9_100k_s1",
            f"v3_{sd}_15k_vfg": "safeppo_all9_15k_vfg",
            f"v3_{sd}_30k_vfg": "safeppo_all9_30k_vfg",
            f"v3_{sd}_60k_vfg": "safeppo_all9_60k_vfg",
            f"v3_{sd}_100k_vfg": "safeppo_all9_100k_vfg",
        }
        rows.extend(_load_jsonl(fn, rmap, seed_tag=sd))

    # 4. Equal-budget STTRL-FT (Stress + Schema-3)
    rows.extend(_load_jsonl(RUNS / "eval_sttrl_ft_all9" / "episodes.jsonl"))

    # 5. Ablations (Ungated Meta-PPO & Scratch DCSVF-PPO)
    rows.extend(_load_jsonl(RUNS / "eval_ablation_all9" / "episodes.jsonl"))

    # Scene-hash integrity check across ALL merged runs
    hashes = defaultdict(set)
    for r in rows:
        hashes[(r["suite"], r["scenario"], r["seed"])].add(r["scene_hash"])
    mismatches = [k for k, v in hashes.items() if len(v) > 1]

    # Bucket by (suite, scenario, group)[seed]
    by_b = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_b[(r["suite"], r["scenario"], r["group"])][r["seed"]].append(r)

    def _agg_schema3(grp: str) -> dict | None:
        key = ("schema3", "orig100", grp)
        if key not in by_b:
            return None
        by_s = by_b[key]
        ss = sorted(by_s.keys())
        all_eps = [x for s in ss for x in by_s[s]]
        succ_eps = [x for x in all_eps if x["success"] == 1]
        sr_vec = np.array([np.mean([x["success"] for x in by_s[s]]) for s in ss])
        cr_vec = np.array([np.mean([x["collision"] for x in by_s[s]]) for s in ss])
        to_vec = np.array([np.mean([x["timeout"] for x in by_s[s]]) for s in ss])
        br_vec = np.array([np.mean([x["clearance_breach"] for x in by_s[s]]) for s in ss])
        ov_vec = np.array([np.mean([x["overlap"] for x in by_s[s]]) for s in ss])
        return dict(
            n_models=len(set(x["method_id"] for x in all_eps)),
            sr=round(float(sr_vec.mean()) * 100, 2),
            cr=round(float(cr_vec.mean()) * 100, 2),
            to=round(float(to_vec.mean()) * 100, 2),
            breach=round(float(br_vec.mean()) * 100, 2),
            overlap=round(float(ov_vec.mean()) * 100, 2),
            s2=round(float(np.mean([x["s2_rate"] for x in all_eps])) * 100, 1),
            p50_ms=round(float(np.median([x["p50_ms"] for x in all_eps])), 2),
            time_s=round(float(np.mean([x["time_s"] for x in succ_eps])) if succ_eps else float("nan"), 2),
            sr_vec=sr_vec,
        )

    def _agg_stress(grp: str) -> dict | None:
        if not all((("stress", sc, grp) in by_b) for sc in STRESS_ALL9):
            return None
        per_sc = {}
        seeds_ref = sorted(by_b[("stress", STRESS_ALL9[0], grp)].keys())
        n_models = len(set(x["method_id"] for s in seeds_ref for x in by_b[("stress", STRESS_ALL9[0], grp)][s]))
        for sc in STRESS_ALL9:
            by_s = by_b[("stress", sc, grp)]
            sr_v = np.array([np.mean([x["success"] for x in by_s[s]]) for s in seeds_ref])
            cr_v = np.array([np.mean([x["collision"] for x in by_s[s]]) for s in seeds_ref])
            all_e = [x for s in seeds_ref for x in by_s[s]]
            per_sc[sc] = dict(
                sr=round(float(sr_v.mean()) * 100, 1),
                cr=round(float(cr_v.mean()) * 100, 1),
                s2=round(float(np.mean([x["s2_rate"] for x in all_e])) * 100, 1),
                p50=round(float(np.median([x["p50_ms"] for x in all_e])), 2),
                sr_vec=sr_v,
            )
        all9_cluster = np.mean([per_sc[sc]["sr_vec"] for sc in STRESS_ALL9], axis=0)
        dyn4_cluster = np.mean([per_sc[sc]["sr_vec"] for sc in STRESS_DYN4], axis=0)
        stat5_cluster = np.mean([per_sc[sc]["sr_vec"] for sc in STRESS_STAT5], axis=0)
        return dict(
            n_models=n_models,
            all9_sr=round(float(all9_cluster.mean()) * 100, 2),
            all9_cr=round(float(np.mean([per_sc[sc]["cr"] for sc in STRESS_ALL9])), 2),
            dyn4_sr=round(float(dyn4_cluster.mean()) * 100, 2),
            dyn4_cr=round(float(np.mean([per_sc[sc]["cr"] for sc in STRESS_DYN4])), 2),
            stat5_sr=round(float(stat5_cluster.mean()) * 100, 2),
            stat5_cr=round(float(np.mean([per_sc[sc]["cr"] for sc in STRESS_STAT5])), 2),
            s2=round(float(np.mean([per_sc[sc]["s2"] for sc in STRESS_ALL9])), 1),
            p50_ms=round(float(np.median([per_sc[sc]["p50"] for sc in STRESS_ALL9])), 2),
            per_sc=per_sc,
            all9_vec=all9_cluster,
            dyn4_vec=dyn4_cluster,
            stat5_vec=stat5_cluster,
        )

    # Load cost logs
    cost_summary = {}
    for label, p in [
        ("safeppo_schema3_s31", RUNS / "ft_s31_schema3_safeppo_v2" / "cost_log.json"),
        ("safeppo_schema3_s47", RUNS / "ft_s47_schema3_safeppo_v2" / "cost_log.json"),
        ("safeppo_schema3_s83", RUNS / "ft_s83_schema3_safeppo_v2" / "cost_log.json"),
        ("safeppo_all9_s31", RUNS / "ft_s31_all9_safeppo_v3" / "cost_log.json"),
        ("safeppo_all9_s47", RUNS / "ft_s47_all9_safeppo_v3" / "cost_log.json"),
        ("safeppo_all9_s83", RUNS / "ft_s83_all9_safeppo_v3" / "cost_log.json"),
        ("ungated_all9_s31", RUNS / "ft_s31_all9_ungatedppo" / "cost_log.json"),
        ("scratch_all9_s31", RUNS / "ft_s31_all9_scratchppo" / "cost_log.json"),
        ("sttrl_ft_all9", RUNS / "sttrl_ft_all9" / "cost_log.json"),
    ]:
        if p.is_file():
            cost_summary[label] = json.loads(p.read_text())

    out_dir = RUNS / "zhou_meta_ft_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    md = ["# 周老师 6 mm 磁机器人锁定种子总评测：无量纲元先验 + 超快安全微调 vs. 原版 `STTRL-DVO`\n"]
    md.append(f"- 跨全部方法与全部运行目录的 `scene_hash` 不一致数：**{len(mismatches)}**\n")

    # Table 1: Schema-3
    s3_order = [
        "pid_dvo", "sttrl_orig_328k", "sttrl_orig_623k", "sttrl_orig_1M", "sttrl_orig_static_3M",
        "sttrl_zhou_dyn_3M", "sttrl_ft_30k", "sttrl_ft_100k", "cold_mppi_64x2", "cold_guided_64x2",
        "vfg_s1_only_0shot", "dcsvf_vfg_0shot",
        "safeppo_30k_s1", "safeppo_60k_s1", "safeppo_100k_s1",
        "safeppo_30k_vfg", "safeppo_100k_vfg",
        "safeppo_all9_30k_s1", "safeppo_all9_60k_s1", "safeppo_all9_100k_s1",
        "safeppo_all9_30k_vfg", "safeppo_all9_60k_vfg", "safeppo_all9_100k_vfg",
    ]
    md.append("## 一、官方 Schema-3 静态锁定测试（`20000–20099`，`n=100`，纯原版外接圆 `STTRL-DVO`）\n")
    md.append("| 方法 | 种子数 | SR (%) | CR (%) | TO (%) | 精确净空违约 (%) | 重叠 (%) | S2 (%) | p50 (ms) | 到达时间 (s) | 相对 3M 静态 STTRL 配对差 (95% CI) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ref_s3 = _agg_schema3("sttrl_orig_static_3M")
    for g in s3_order:
        e = _agg_schema3(g)
        if not e:
            continue
        if ref_s3 and g != "sttrl_orig_static_3M":
            d, lo, hi = paired_boot(e["sr_vec"], ref_s3["sr_vec"])
            cstr = f"**{d:+.2f}** `[{lo:+.2f}, {hi:+.2f}]`"
        else:
            cstr = "—"
        md.append(
            f"| `{g}` | {e['n_models']} | **{e['sr']:.2f}** | {e['cr']:.2f} | {e['to']:.2f} | "
            f"{e['breach']:.2f} | {e['overlap']:.2f} | {e['s2']:.1f} | {e['p50_ms']:.2f} | {e['time_s']:.2f} | {cstr} |"
        )
    md.append("")

    # Table 2: All-9 Stress
    st_order = [
        "pid_dvo", "sttrl_orig_static_3M", "sttrl_zhou_dyn_3M",
        "sttrl_ft_15k", "sttrl_ft_30k", "sttrl_ft_60k", "sttrl_ft_100k",
        "cold_mppi_64x2", "cold_guided_64x2",
        "vfg_s1_only_0shot", "dcsvf_vfg_0shot", "vfg_gru_0shot",
        "scratch_30k_s1", "scratch_100k_s1", "scratch_100k_vfg",
        "ungated_30k_s1", "ungated_60k_s1", "ungated_100k_s1", "ungated_30k_vfg", "ungated_60k_vfg",
        "safeppo_all9_15k_s1", "safeppo_all9_30k_s1", "safeppo_all9_60k_s1", "safeppo_all9_100k_s1",
        "safeppo_all9_15k_vfg", "safeppo_all9_30k_vfg", "safeppo_all9_60k_vfg", "safeppo_all9_100k_vfg",
    ]
    md.append("## 二、9 项泛化与动态压力锁定测试（`930000–930063`，每项 `n=64` 共 576 局，纯局部感知）\n")
    md.append(
        "| 方法 | 种子 | All-9 SR (CR) | Dyn-4 SR (CR) | Stat-5 SR (CR) | 相对 3M 动态 STTRL (95% CI) | S2 (%) | p50 ms | "
        + " | ".join(STRESS_ALL9)
        + " |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|" + "|".join(["---:"] * len(STRESS_ALL9)) + "|")
    ref_st = _agg_stress("sttrl_zhou_dyn_3M")
    for g in st_order:
        e = _agg_stress(g)
        if not e:
            continue
        if ref_st and g != "sttrl_zhou_dyn_3M":
            d, lo, hi = paired_boot(e["all9_vec"], ref_st["all9_vec"])
            cstr = f"**{d:+.2f}** `[{lo:+.2f}, {hi:+.2f}]`"
        else:
            cstr = "—"
        sc_cells = [f"{e['per_sc'][sc]['sr']:.1f} ({e['per_sc'][sc]['cr']:.0f})" for sc in STRESS_ALL9]
        md.append(
            f"| `{g}` | {e['n_models']} | **{e['all9_sr']:.2f}** ({e['all9_cr']:.1f}) | "
            f"**{e['dyn4_sr']:.2f}** ({e['dyn4_cr']:.1f}) | **{e['stat5_sr']:.2f}** ({e['stat5_cr']:.1f}) | "
            f"{cstr} | {e['s2']:.1f} | {e['p50_ms']:.2f} | " + " | ".join(sc_cells) + " |"
        )
    md.append("")

    # Table 3: Key Paired Contrasts vs STTRL-FT 100k and Cold Guided 64x2
    md.append("## 三、关键配对 Bootstrap 检验（10,000 次聚类抽样，百分点）\n")
    pairs = [
        ("safeppo_all9_60k_vfg", "sttrl_zhou_dyn_3M", "all9"),
        ("safeppo_all9_60k_vfg", "sttrl_ft_100k", "all9"),
        ("safeppo_all9_60k_vfg", "cold_guided_64x2", "all9"),
        ("safeppo_all9_60k_vfg", "cold_mppi_64x2", "all9"),
        ("safeppo_all9_60k_vfg", "dcsvf_vfg_0shot", "all9"),
        ("safeppo_all9_60k_vfg", "sttrl_zhou_dyn_3M", "dyn4"),
        ("safeppo_all9_60k_vfg", "sttrl_ft_100k", "dyn4"),
        ("safeppo_all9_60k_vfg", "dcsvf_vfg_0shot", "dyn4"),
        ("safeppo_all9_100k_s1", "sttrl_zhou_dyn_3M", "all9"),
        ("safeppo_all9_100k_s1", "sttrl_ft_100k", "all9"),
        ("safeppo_all9_100k_s1", "vfg_s1_only_0shot", "all9"),
        ("safeppo_all9_100k_s1", "scratch_100k_s1", "all9"),
        ("safeppo_all9_100k_s1", "ungated_100k_s1", "all9"),
        ("safeppo_all9_60k_s1", "sttrl_zhou_dyn_3M", "all9"),
        ("safeppo_all9_60k_s1", "sttrl_ft_100k", "all9"),
        ("safeppo_all9_60k_s1", "ungated_60k_s1", "all9"),
        ("safeppo_all9_30k_vfg", "sttrl_zhou_dyn_3M", "all9"),
        ("safeppo_all9_30k_vfg", "sttrl_ft_100k", "all9"),
        ("safeppo_all9_30k_vfg", "dcsvf_vfg_0shot", "dyn4"),
    ]
    for a_name, b_name, scope in pairs:
        ea, eb = _agg_stress(a_name), _agg_stress(b_name)
        if ea and eb:
            d, lo, hi = paired_boot(ea[f"{scope}_vec"], eb[f"{scope}_vec"])
            md.append(f"- `{scope}: {a_name} - {b_name}`: **{d:+.2f} pp** `[{lo:+.2f}, {hi:+.2f}]`")
    md.append("")

    # Table 4: Adaptation Cost & Safety-During-Adaptation Ledger
    md.append("## 四、微调成本与适应期安全性透明账单\n")
    md.append("| 实验组 | 里程碑 | 环境步数 | 占 STTRL 3M | 完成局数 | 适应期失败/碰撞 | 总墙钟耗时 (s) |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    md.append("| `STTRL-DVO` (原版从头 3M, 3 种子) | 3.01M | 3,014,656 | 100.0% | ~28,800 | ~3,443–4,993 | ~5,400 s (90 min) |")
    for lbl, clog in cost_summary.items():
        for tag in ("15k", "30k", "60k", "100k"):
            r = clog.get("runs", {}).get(tag)
            if not r:
                continue
            eps = r.get("env_episodes", 0)
            # For STTRL-FT SB3 DummyVecEnv, collision sets truncated=True which SB3 tags as TimeLimit.truncated
            fails = r.get("adapt_collisions", 0) + (r.get("adapt_timeouts", 0) if "sttrl_ft" in lbl else 0)
            md.append(
                f"| `{lbl}` | {tag} | {r['env_steps']:,} | {r['pct_of_sttrl_3M']:.2f}% | {eps} | {fails} ({100*fails/max(1,eps):.1f}%) | {r['total_wall_s']:.1f} s |"
            )

    report = "\n".join(md) + "\n"
    (out_dir / "SUMMARY_ZH.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
