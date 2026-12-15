"""Generate publication-grade Zhou MagRobotNavGym figures (PNG + vector PDF)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "zhou_meta_ft_report"
FIG_DIR = REPO_ROOT / "reports" / "simulation_study" / "sr_next" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def make_fig1_sample_efficiency():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # --- Panel A: Schema-3 Static (log-x steps from 1k to 3.1M) ---
    ax = axes[0]
    sttrl_x = [328, 623, 1020, 3015]  # in k steps
    sttrl_y = [70.33, 87.33, 91.67, 94.33]
    ax.plot(sttrl_x, sttrl_y, "o-", color="#D55E00", lw=2.2, ms=6.5, label="STTRL-DVO (from scratch, 3 seeds)")

    # Zero-shot & Safe-PPO (trained on 9-scenario mix, evaluated on Schema-3) + Schema-3 Safe-PPO
    s3_vfg_x = [1, 32, 104]
    s3_vfg_y = [99.00, 100.00, 99.67]
    s1_x = [1, 31, 62, 101]
    s1_y = [68.67, 84.00, 89.67, 94.00]

    ax.plot(s3_vfg_x, s3_vfg_y, "s-", color="#0072B2", lw=2.4, ms=7, label="Ours Safe-FT + VFG (Schema-3, 3 seeds: 100.0% @ 30k)")
    ax.plot(s1_x, s1_y, "^-", color="#009E73", lw=2.2, ms=6.5, label="Ours Safe-FT Pure Neural (0% MPPI, 3 seeds: 94.0% @ 100k)")
    ax.axhline(94.33, color="#D55E00", ls=":", lw=1.2, alpha=0.65)
    ax.annotate("100.0% SR (0% CR)\nat 1.06% STTRL steps", xy=(32, 100.0), xytext=(58, 95.8),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2), fontsize=8.5, color="#0072B2", fontweight="bold")
    ax.annotate("Pure Neural (0% MPPI)\n94.0% SR, 2.0% CR (vs 5.7% STTRL)", xy=(101, 94.0), xytext=(125, 81.5),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2), fontsize=8.2, color="#009E73")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 30, 100, 300, 1000, 3000])
    ax.set_xticklabels(["0\n(0-shot)", "10k", "30k", "100k", "300k", "1M", "3M"])
    ax.set_ylim(55, 104)
    ax.set_xlabel("Target-Domain Environment Steps (log scale)")
    ax.set_ylabel("Success Rate on Schema-3 Static (%)")
    ax.set_title("A. Official Schema-3 Static (n=100, 3 seeds)")
    ax.grid(True, which="major", ls="--", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # --- Panel B: 9-Scenario Generalization & Dynamic Stress (0..100k) ---
    ax = axes[1]
    xs = [0, 15, 30, 60, 100]
    ax.plot(xs, [89.18, 88.89, 89.64, 90.22, 89.29], "s-", color="#0072B2", lw=2.4, ms=7,
            label="Ours Safe-FT + VFG (6.8 ms)")
    ax.plot(xs, [61.40, 65.16, 72.28, 78.88, 80.73], "^-", color="#009E73", lw=2.4, ms=7,
            label="Ours Safe-FT Pure Neural (0% MPPI, 4.4 ms)")
    ax.plot(xs, [72.92, 73.61, 74.48, 72.57, 75.00], "o--", color="#D55E00", lw=2.0, ms=6,
            label="STTRL-FT (3M pretrain + equal-budget FT)")
    ax.plot([0, 30, 60, 100], [61.40, 66.15, 62.15, 63.02], "v:", color="#CC79A7", lw=1.8, ms=6,
            label="Ablation: w/o Safe Gate (Pure Neural)")
    ax.plot([0, 30, 100], [0.0, 25.69, 15.62], "x:", color="#7F7F7F", lw=1.8, ms=6,
            label="Ablation: w/o Meta-Prior (Scratch)")
    ax.axhline(89.58, color="#333333", ls="-.", lw=1.3, alpha=0.8, label="Cold Guided MPPI 64×2 (100% S2, 16.4 ms)")

    ax.annotate("+17.3 pp vs 3M STTRL\n+15.2 pp vs STTRL-FT", xy=(60, 90.22), xytext=(48, 94.5),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2), fontsize=8.3, color="#0072B2", fontweight="bold")
    ax.annotate("Pure Neural (0% MPPI)\n+7.8 pp vs 3M STTRL\n+5.7 pp vs STTRL-FT", xy=(100, 80.73), xytext=(64, 41.0),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2), fontsize=8.0, color="#009E73", fontweight="bold")

    ax.set_xlim(-3, 106)
    ax.set_ylim(5, 105)
    ax.set_xlabel("Adaptation Environment Steps (×1,000)")
    ax.set_ylabel("All-9 Mean Success Rate (%)")
    ax.set_title("B. 9-Scenario Generalization & Dynamic Stress (576 eps)")
    ax.grid(True, ls="--", alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), fontsize=7.1, frameon=True, framealpha=0.94)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig1_zhou_sample_efficiency.{ext}", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"fig5_zhou_safe_adaptation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2_safety_and_scenarios():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.0, 1.45]})

    # --- Panel A: Safety During Adaptation (Cumulative Failures / Collisions over 100k steps) ---
    ax = axes[0]
    xs = [15, 30, 60, 100]
    # 3-seed mean for Safe-PPO v3 All-9 and Safe-PPO Schema-3
    sppo_v3_all9 = [np.mean([2, 4, 8]), np.mean([5, 6, 10]), np.mean([12, 16, 20]), np.mean([20, 22, 25])]
    sppo_s3 = [np.mean([0, 0, 1]), np.mean([0, 0, 1]), np.mean([0, 0, 1]), np.mean([0, 0, 1])]
    ungated = [33, 57, 83, 104]
    scratch = [53, 79, 114, 154]
    sttrl_ft = [28, 56, 125, 221]

    ax.plot(xs, sttrl_ft, "o--", color="#D55E00", lw=2.2, ms=6.5, label="STTRL-FT (221 fails, 26.4%)")
    ax.plot(xs, scratch, "x:", color="#7F7F7F", lw=2.0, ms=6.5, label="w/o Meta-Prior: Scratch (154 crashes, 79.0%)")
    ax.plot(xs, ungated, "v:", color="#CC79A7", lw=2.0, ms=6.5, label="w/o Safe Gate: Ungated (104 crashes, 23.5%)")
    ax.plot(xs, sppo_v3_all9, "s-", color="#0072B2", lw=2.4, ms=7, label="Ours Safe-FT: 9-Scenario Mix (22.3 avg, 6.5%)")
    ax.plot(xs, sppo_s3, "^-", color="#009E73", lw=2.4, ms=7, label="Ours Safe-FT: Schema-3 Static (0.3 avg, 0.06%)")

    ax.annotate("~10× fewer adapt\nfailures vs STTRL-FT", xy=(100, 22.3), xytext=(45, 42),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2), fontsize=8.5, color="#0072B2", fontweight="bold")
    ax.set_xlabel("Adaptation Environment Steps (×1,000)")
    ax.set_ylabel("Cumulative Training Collisions / Failures")
    ax.set_title("A. Safety During Online Adaptation (0–100k Steps)")
    ax.set_ylim(-6, 240)
    ax.grid(True, ls="--", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    # --- Panel B: Per-Scenario Bar Comparison across All 9 Stress + Schema-3 ---
    ax = axes[1]
    labels = ["Schema-3", "Static", "Dynamic", "DynGoal", "Delay0.2", "Large9mm", "9.75mm", "Square", "Vessel", "Maze"]
    sttrl_3m = [89.0, 93.8, 85.9, 84.4, 82.8, 68.8, 54.7, 68.8, 71.9, 45.3]
    sttrl_ft100 = [92.0, 90.6, 85.9, 84.4, 85.9, 56.2, 67.2, 73.4, 75.0, 56.2]
    v3_s1 = [94.0, 93.2, 89.6, 84.4, 89.6, 56.8, 54.7, 79.2, 89.6, 89.6]
    v3_vfg = [99.7, 99.0, 94.8, 94.3, 95.3, 66.1, 80.7, 98.4, 92.7, 90.6]

    x = np.arange(len(labels))
    w = 0.20
    ax.bar(x - 1.5 * w, sttrl_3m, w, color="#E69F00", label="STTRL-DVO 3M (Dyn)")
    ax.bar(x - 0.5 * w, sttrl_ft100, w, color="#D55E00", label="STTRL-FT 3.1M (+100k)")
    ax.bar(x + 0.5 * w, v3_s1, w, color="#009E73", label="Ours Safe-FT Pure Neural (0% MPPI)")
    ax.bar(x + 1.5 * w, v3_vfg, w, color="#0072B2", label="Ours Safe-FT + VFG (60k = 2% STTRL)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(30, 108)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("B. Per-Scenario Success Across All 10 Locked Zhou Suites")
    ax.grid(True, axis="y", ls="--", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig2_zhou_safety_and_scenarios.{ext}", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"fig6_zhou_safety_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_sample_efficiency()
    make_fig2_safety_and_scenarios()
    print("Saved Zhou figures ->", OUT_DIR)
