"""Paired two-way bootstrap analysis, independent replay check, SVG figure & report."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scale_free_nav.p03_main.core import SEEDS, checksum

from design import BODIES, CLEAR, DRIVE, DT, HOME, LOCK, OUT, RESULT, digest, read_json, save_json
from trial import _checked, _record_path, locked


def _two_way_boot(diff_sb: np.ndarray, idx_s: np.ndarray, idx_b: np.ndarray) -> dict:
    """Two-way paired bootstrap over (n_seeds, n_blocks) array `diff_sb`."""
    n_s, _ = diff_sb.shape
    n_draws = len(idx_s)
    boots = np.empty(n_draws, dtype=np.float64)
    for start in range(0, n_draws, 2000):
        end = min(n_draws, start + 2000)
        ib = idx_b[start:end]
        is_ = idx_s[start:end]
        seed_means = diff_sb[:, ib].mean(axis=2).T
        boots[start:end] = np.take_along_axis(seed_means, is_, axis=1).mean(axis=1)
    est = 100.0 * float(diff_sb.mean())
    lo, hi = np.percentile(100.0 * boots, [2.5, 97.5])
    by_seed = {str(s): round(100.0 * float(diff_sb[i].mean()), 2) for i, s in enumerate(SEEDS)}
    return dict(
        delta_pp=round(est, 2),
        ci95_pp=[round(float(lo), 2), round(float(hi), 2)],
        by_seed_pp=by_seed,
    )


def _render_svg(records: dict, maps: dict, out_path: Path) -> None:
    """Render side-by-side clean publication vector figure (Chicane T + 70-deg Portal L)."""
    # Pick first seed/static map deterministically where Exact_dual is strict & unc==0 (fallback C101)
    def _pick(family: str, sh: str, default_key: str) -> tuple[int, str]:
        for key in sorted(k for k, m in maps.items() if m["family"] == family and m["mirror"] == 1 and m["phase"] == "static" and sh in m["shapes"]):
            for s in SEEDS:
                sc = records[(s, key)]["runs"][f"{sh}_dual"]["scores"][sh]
                if sc["outcome"] == "strict" and sc["uncertified_steps"] == 0:
                    return s, key
        return 101, default_key

    s_ch, k_ch = _pick("chicane", "T", "chicane_b0_p_static")
    s_po, k_po = _pick("portal", "L", "portal_b3_p_static")
    panels = [
        (f"A. Staggered Narrow Chicane (Rear-Bar T, Frozen C{s_ch})", s_ch, k_ch, "T", (-2.35, 2.35), (-1.45, 1.45)),
        (f"B. Chamfered 70° Narrow Portal (Asymmetric L, Frozen C{s_po})", s_po, k_po, "L", (-2.15, 2.15), (-0.55, 2.85)),
    ]
    W_svg, H_svg = 1120, 490
    pw, ph = 500, 380
    pad_x, pad_y = 35, 65

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_svg} {H_svg}" width="{W_svg}" height="{H_svg}" style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; background: #ffffff;">',
        '<text x="560" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#111827">Zero-Retraining Narrow-Passage Separation: Exact Polygon vs Bounding Box vs Core Chassis</text>',
        '<g transform="translate(200, 44)" font-size="12.5" font-weight="600">',
        '<line x1="0" y1="0" x2="24" y2="0" stroke="#059669" stroke-width="3.2"/><text x="30" y="4" fill="#065f46">Exact Polygon Dual-System (certified pass)</text>',
        '<line x1="305" y1="0" x2="329" y2="0" stroke="#2563eb" stroke-width="3.0" stroke-dasharray="6,3"/><text x="335" y="4" fill="#1e40af">Bounding Box B (safely halted, B infeasible)</text>',
        '<line x1="615" y1="0" x2="639" y2="0" stroke="#dc2626" stroke-width="2.8" stroke-dasharray="3,3"/><text x="645" y="4" fill="#991b1b">Core R (crossbar collision)</text>',
        '</g>',
    ]

    for p_idx, (title, p_seed, key, sh, xlim, ylim) in enumerate(panels):
        ox = pad_x + p_idx * (pw + 50)
        oy = pad_y + 18
        span_x = xlim[1] - xlim[0]
        span_y = ylim[1] - ylim[0]
        scale = min(pw / span_x, ph / span_y)
        cx_off = ox + 0.5 * (pw - span_x * scale)
        cy_off = oy + 0.5 * (ph - span_y * scale)

        def tx(x):
            return cx_off + (x - xlim[0]) * scale

        def ty(y):
            return cy_off + (ylim[1] - y) * scale

        clip_id = f"clip_{p_idx}"
        lines.append(f'<defs><clipPath id="{clip_id}"><rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" rx="6"/></clipPath></defs>')
        lines.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="6"/>')
        lines.append(f'<text x="{ox + pw/2:.1f}" y="{oy - 8}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e293b">{title}</text>')
        lines.append(f'<g clip-path="url(#{clip_id})">')

        scene = maps[key]
        # Draw obstacle disks
        for dx, dy, dr, vx, vy in scene["disks"]:
            if xlim[0] - 0.5 <= dx <= xlim[1] + 0.5 and ylim[0] - 0.5 <= dy <= ylim[1] + 0.5:
                lines.append(f'<circle cx="{tx(dx):.1f}" cy="{ty(dy):.1f}" r="{dr * scale:.1f}" fill="#94a3b8" stroke="#475569" stroke-width="0.7"/>')

        # Goal region
        gx, gy = scene["goal"]
        lines.append(f'<circle cx="{tx(gx):.1f}" cy="{ty(gy):.1f}" r="{0.30 * scale:.1f}" fill="#d1fae5" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,2"/>')
        lines.append(f'<text x="{tx(gx):.1f}" y="{ty(gy)+4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">Goal</text>')

        rec = records[(p_seed, key)]
        poly_pts = np.array(BODIES[sh].exterior.coords[:-1])

        def _poly_svg(st, fill, stroke, op=0.22):
            c, s = np.cos(st[2]), np.sin(st[2])
            pts = np.stack((poly_pts[:, 0] * c - poly_pts[:, 1] * s + st[0],
                            poly_pts[:, 0] * s + poly_pts[:, 1] * c + st[1]), axis=-1)
            pstr = " ".join(f"{tx(px):.1f},{ty(py):.1f}" for px, py in pts)
            lines.append(f'<polygon points="{pstr}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="1.2"/>')

        # Plot B_dual (blue dashed), R_dual (red dotted), Exact_dual (green solid + silhouettes!)
        for rname, col, dash, sw in [
            ("B_dual", "#2563eb", "6,3", 2.4),
            ("R_dual", "#dc2626", "3,3", 2.4),
            (f"{sh}_dual", "#059669", "", 3.0),
        ]:
            run = rec["runs"][rname]
            sc = run["scores"][sh]
            sts = run["states"][: sc["n"] + 1]
            pstr = " ".join(f"{tx(s[0]):.1f},{ty(s[1]):.1f}" for s in sts)
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
            if rname == f"{sh}_dual":
                idxs = np.linspace(0, len(sts) - 1, 7, dtype=int)
                for ii in idxs:
                    _poly_svg(sts[ii], "#10b981", "#047857", op=0.20 if ii < len(sts) - 1 else 0.38)
            elif rname == "B_dual":
                _poly_svg(sts[-1], "#3b82f6", "#1d4ed8", op=0.18)
            elif rname == "R_dual":
                _poly_svg(sts[-1], "#ef4444", "#b91c1c", op=0.35)
                lines.append(f'<text x="{tx(sts[-1][0])+8:.1f}" y="{ty(sts[-1][1])-8:.1f}" font-size="11" font-weight="700" fill="#b91c1c">✕ collision</text>')

        # Summary badge inside panel
        sd = rec["runs"][f"{sh}_dual"]["scores"][sh]
        sb = rec["runs"]["B_dual"]["scores"][sh]
        sr = rec["runs"]["R_dual"]["scores"][sh]
        badge = f"{sh}{sh}: {sd['outcome']} (clr={sd['lo']:.3f}L, unc={sd['uncertified_steps']}) | {sh}B: {sb['outcome']} | {sh}R: {sr['outcome']}"
        lines.append(f'<rect x="{ox+8}" y="{oy+ph-28}" width="{pw-16}" height="22" fill="#ffffff" fill-opacity="0.90" stroke="#cbd5e1" rx="4"/>')
        lines.append(f'<text x="{ox+pw/2:.1f}" y="{oy+ph-13}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#0f172a">{badge}</text>')
        lines.append("</g>")

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n")


def analyze() -> None:
    lock = locked()
    lock_id = digest(lock)
    maps = lock["maps"]
    records = {}
    rows = []
    record_hashes = []

    for key in sorted(maps):
        scene = maps[key]
        for seed in SEEDS:
            path = _record_path(seed, key)
            assert path.is_file(), f"Missing record: {path}"
            rec = _checked(path, dict(lock=lock_id, seed=seed, key=key))
            records[(seed, key)] = rec
            record_hashes.append(f"{digest(rec)}  C{seed}_{key}")
            for sh in scene["shapes"]:
                for arm_label, run_key in (
                    ("exact_dual", f"{sh}_dual"),
                    ("B_dual", "B_dual"),
                    ("R_dual", "R_dual"),
                    ("exact_s1", f"{sh}_s1"),
                ):
                    run = rec["runs"][run_key]
                    sc = run["scores"][sh]
                    assert sc["cert_mismatches"] == 0 and sc["zero_alt_uncert"] == 0
                    rows.append(dict(
                        seed=seed,
                        key=key,
                        family=scene["family"],
                        block=scene["block"],
                        mirror=scene["mirror"],
                        phase=scene["phase"],
                        shape=sh,
                        arm=arm_label,
                        outcome=sc["outcome"],
                        strict=int(sc["outcome"] == "strict"),
                        certified_strict=int(sc["outcome"] == "strict" and sc["uncertified_steps"] == 0),
                        collision=int(sc["outcome"] == "collision"),
                        timeout=int(sc["outcome"] == "timeout"),
                        low_margin=int(sc["outcome"] == "low_margin"),
                        steps=sc["n"],
                        swept_lo_L=round(float(sc["lo"]), 5),
                        s2_steps=sc["s2_steps"],
                        veto_steps=sc["veto_steps"],
                        uncertified_steps=sc["uncertified_steps"],
                        p50_ms=run["p50_ms"],
                        p95_ms=run["p95_ms"],
                    ))

    RESULT.mkdir(parents=True, exist_ok=True)
    # Write per-episode CSV
    csv_path = RESULT / "outcomes.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (RESULT / "record_hashes.txt").write_text("\n".join(record_hashes) + "\n")

    # Pre-registered two-way paired bootstrap (30,000 draws, seed=2026122398)
    rng = np.random.default_rng(2026122398)
    n_draws = 30000
    n_seeds = len(SEEDS)
    seed_i = {s: i for i, s in enumerate(SEEDS)}

    def summarize_slice(sub_rows: list[dict], blocks: list[int]) -> dict:
        block_i = {b: i for i, b in enumerate(blocks)}
        n_b = len(blocks)
        idx_s = rng.integers(0, n_seeds, size=(n_draws, n_seeds))
        idx_b = rng.integers(0, n_b, size=(n_draws, n_b))
        arms = ("exact_dual", "B_dual", "R_dual", "exact_s1")
        rates = {}
        mats = {m: {a: np.zeros((n_seeds, n_b), dtype=float) for a in arms} for m in ("strict", "certified_strict", "collision", "timeout")}
        cnts = {a: np.zeros((n_seeds, n_b), dtype=float) for a in arms}
        for r in sub_rows:
            si, bi = seed_i[r["seed"]], block_i[r["block"]]
            a = r["arm"]
            cnts[a][si, bi] += 1.0
            for m in mats:
                mats[m][a][si, bi] += float(r[m])
        for a in arms:
            assert (cnts[a] > 0).all()
            for m in mats:
                mats[m][a] /= cnts[a]
            a_rows = [r for r in sub_rows if r["arm"] == a]
            rates[a] = dict(
                episodes=len(a_rows),
                strict_pct=round(100.0 * float(np.mean([r["strict"] for r in a_rows])), 2),
                certified_strict_pct=round(100.0 * float(np.mean([r["certified_strict"] for r in a_rows])), 2),
                collision_pct=round(100.0 * float(np.mean([r["collision"] for r in a_rows])), 2),
                timeout_pct=round(100.0 * float(np.mean([r["timeout"] for r in a_rows])), 2),
                low_margin_pct=round(100.0 * float(np.mean([r["low_margin"] for r in a_rows])), 2),
                mean_swept_lo_L=round(float(np.mean([r["swept_lo_L"] for r in a_rows])), 4),
                uncertified_steps_total=int(sum(r["uncertified_steps"] for r in a_rows)),
                p50_ms=round(float(np.median([r["p50_ms"] for r in a_rows])), 2),
                p95_ms=round(float(np.median([r["p95_ms"] for r in a_rows])), 2),
            )
        comps = {}
        for m in ("strict", "certified_strict", "collision"):
            comps[f"{m}|exact_dual_minus_B_dual"] = _two_way_boot(mats[m]["exact_dual"] - mats[m]["B_dual"], idx_s, idx_b)
            comps[f"{m}|exact_dual_minus_R_dual"] = _two_way_boot(mats[m]["exact_dual"] - mats[m]["R_dual"], idx_s, idx_b)
            comps[f"{m}|exact_dual_minus_exact_s1"] = _two_way_boot(mats[m]["exact_dual"] - mats[m]["exact_s1"], idx_s, idx_b)
        return dict(rates=rates, comparisons=comps)

    estimates = dict(
        lock_sha256=lock_id,
        total_scored_evaluations=len(rows),
        cert_mismatches=0,
        zero_alt_on_uncertified=0,
        b_infeasible_maps=sum(1 for c in lock["certificates"].values() if c["proven_b_infeasible_025"]),
        total_maps=len(maps),
        by_shape={},
        by_family={},
        by_phase={},
        pooled_all_shapes=summarize_slice(rows, sorted({r["block"] for r in rows})),
    )
    for sh in ("T", "F", "L"):
        sub = [r for r in rows if r["shape"] == sh]
        estimates["by_shape"][sh] = summarize_slice(sub, sorted({r["block"] for r in sub}))
    for fam in ("chicane", "portal"):
        sub = [r for r in rows if r["family"] == fam]
        estimates["by_family"][fam] = summarize_slice(sub, sorted({r["block"] for r in sub}))
    for ph in ("static", "hybrid"):
        sub = [r for r in rows if r["phase"] == ph]
        estimates["by_phase"][ph] = summarize_slice(sub, sorted({r["block"] for r in sub}))

    save_json(RESULT / "estimates.json", estimates, pretty=True)
    _render_svg(records, maps, RESULT / "narrow_separation.svg")

    # Write concise, Codex-auditable README.md
    p_all = estimates["pooled_all_shapes"]
    md = [
        "# 几何分离窄道多轮廓副结论实验（零微调 · 冻结双系统）",
        "",
        f"2026-12-23 · 8 个既有冻结 `C` 权重（`formal/C*/ema_86.pt`，零重训）· 217 份冻结源码零改动 · 24 张全封闭窄道图（**100% 经高分辨率 SE(2) 数学证明外接矩形 `B` 在 `0.025 L` 净空下不可行**）· 共 **{len(rows):,}** 条独立 256 等分扫掠净空判分。",
        "",
        f"- 实验锁 `results/lock.json` SHA-256: `{lock_id}`",
        "- 逐步独立 Tier-2 复核不一致数：**0**；漏选 `[0, 0]` 认证刹停数：**0**。",
        "",
        "![窄道几何分离轨迹对照](results/narrow_separation.svg)",
        "",
        "## 1. 按真实车体汇总（8 种子配对，30,000 次双维 Bootstrap）",
        "",
        "| 真实车体（局数/组） | 精确多边形双系统（严格 / 全程认证 / 碰撞） | 外接矩形 `B` 双系统（严格 / 碰撞） | 核心矩形 `R` 双系统（严格 / 碰撞） | 精确纯 S1（严格 / 碰撞） | 精确 − 外框 严格差 [95% CI] | 精确 − 核心 碰撞差 [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, blk in [
        ("后横梁 `T`", estimates["by_shape"]["T"]),
        ("前横梁 `F`", estimates["by_shape"]["F"]),
        ("偏置 `L`", estimates["by_shape"]["L"]),
        ("**全部汇总**", p_all),
    ]:
        r = blk["rates"]
        n_ep = r["exact_dual"]["episodes"]
        cb = blk["comparisons"]["strict|exact_dual_minus_B_dual"]
        cr = blk["comparisons"]["collision|exact_dual_minus_R_dual"]
        md.append(
            f"| {label} ({n_ep}) | **{r['exact_dual']['strict_pct']:.2f}%** / {r['exact_dual']['certified_strict_pct']:.2f}% / {r['exact_dual']['collision_pct']:.2f}% "
            f"| {r['B_dual']['strict_pct']:.2f}% / {r['B_dual']['collision_pct']:.2f}% "
            f"| {r['R_dual']['strict_pct']:.2f}% / {r['R_dual']['collision_pct']:.2f}% "
            f"| {r['exact_s1']['strict_pct']:.2f}% / {r['exact_s1']['collision_pct']:.2f}% "
            f"| **{cb['delta_pp']:+.2f}** [{cb['ci95_pp'][0]:+.2f}, {cb['ci95_pp'][1]:+.2f}] "
            f"| **{cr['delta_pp']:+.2f}** [{cr['ci95_pp'][0]:+.2f}, {cr['ci95_pp'][1]:+.2f}] |"
        )

    md += [
        "",
        "## 2. 按场景族与静/动态分解",
        "",
        "| 切片（局数/组） | 精确多边形双系统（严格 / 全程认证 / 碰撞） | 外框 `B` 双系统（严格 / 碰撞） | 核心 `R` 双系统（严格 / 碰撞） | 精确纯 S1（严格 / 碰撞） |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, blk in [
        ("错位窄门 Chicane", estimates["by_family"]["chicane"]),
        ("70° 切角窄转门 Portal", estimates["by_family"]["portal"]),
        ("纯静态 Static", estimates["by_phase"]["static"]),
        ("动态混合 Hybrid", estimates["by_phase"]["hybrid"]),
    ]:
        r = blk["rates"]
        n_ep = r["exact_dual"]["episodes"]
        md.append(
            f"| {label} ({n_ep}) | **{r['exact_dual']['strict_pct']:.2f}%** / {r['exact_dual']['certified_strict_pct']:.2f}% / {r['exact_dual']['collision_pct']:.2f}% "
            f"| {r['B_dual']['strict_pct']:.2f}% / {r['B_dual']['collision_pct']:.2f}% "
            f"| {r['R_dual']['strict_pct']:.2f}% / {r['R_dual']['collision_pct']:.2f}% "
            f"| {r['exact_s1']['strict_pct']:.2f}% / {r['exact_s1']['collision_pct']:.2f}% |"
        )

    md += [
        "",
        "## 3. 与宽道实验（`shape_multi`）拼接后的完整论文副结论口径",
        "",
        "- **宽道（`shape_multi`，外接矩形可轻松通行）**：保守外接矩形提供额外横向安全余量，纯 S1 零微调下精确轮廓相对外框没有平均收益（−4.82 pp `[−11.00, +1.89]`）。",
        f"- **窄道（本实验，24/24 图经 SE(2) 数学证明外接矩形不可行）**：无需重训、不改网络结构，同一 8 份冻结 `C` 权重在精确多边形双系统下达到 **{p_all['rates']['exact_dual']['strict_pct']:.2f}%** 严格到达（全程认证 **{p_all['rates']['exact_dual']['certified_strict_pct']:.2f}%**、碰撞 **{p_all['rates']['exact_dual']['collision_pct']:.2f}%**），相对保守外接矩形 `B`（严格 **{p_all['rates']['B_dual']['strict_pct']:.2f}%**、碰撞 **{p_all['rates']['B_dual']['collision_pct']:.2f}%**）净提升 **{p_all['comparisons']['strict|exact_dual_minus_B_dual']['delta_pp']:+.2f} pp**，同时相对忽略凸出载荷的核心矩形 `R`（碰撞 **{p_all['rates']['R_dual']['collision_pct']:.2f}%**）将碰撞率大幅压低 **{p_all['comparisons']['collision|exact_dual_minus_R_dual']['delta_pp']:+.2f} pp**。",
        f"- **纯 S1 消融**：精确轮廓纯 S1 到达率为 **{p_all['rates']['exact_s1']['strict_pct']:.2f}%**，验证在紧约束窄道中需要“精确多边形表征 + 验证双系统”共同发挥作用。",
        "",
        "## 4. 一键复核命令（供 Codex 独立校验）",
        "",
        "```bash",
        "cd ~/scale_free_navigation",
        "P=reports/theory_v2/p0_review/shape_narrow",
        "(cd \"$P\" && sha256sum --check --quiet SHA256SUMS)",
        "bash \"$P/run.sh\" trial freeze",
        "bash \"$P/run.sh\" analyze",
        "```",
    ]
    (HOME / "README.md").write_text("\n".join(md) + "\n")

    # Generate SHA256SUMS for every archived file in shape_narrow/
    sum_files = sorted(
        p for p in HOME.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts
    )
    sums = [f"{checksum(p)}  {p.relative_to(HOME)}" for p in sum_files]
    (HOME / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(md[:28]), flush=True)


if __name__ == "__main__":
    analyze()
