"""Render the manuscript figure from portable tables. No simulator needed."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("reports/simulation_study")
INK = "#1c3749"
FAINT = "#546f80"
GREEN = "#00796e"
AMBER = "#bf532c"
BLUE = "#4069a1"


def data(name, keys):
    with (ROOT / "tables" / (name + ".csv")).open() as f:
        return {tuple(row[k] for k in keys): row for row in csv.DictReader(f)}


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#aab9c3",
            "xtick.color": FAINT,
            "ytick.color": FAINT,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#dae3e6",
            "grid.linewidth": 0.6,
            "axes.labelpad": 6,
        }
    )
    cond = data("conditions", ("panel", "method"))
    times = data("timing", ("run", "method"))
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 7.65))
    fig.subplots_adjust(
        left=0.112, bottom=0.155, right=0.96, top=0.90, wspace=0.50, hspace=0.76
    )

    def panel(ax, letter, title):
        ax.text(-0.20, 1.105, letter, weight="bold", size=15, transform=ax.transAxes)
        ax.text(-0.07, 1.11, title, size=11.5, weight="bold", transform=ax.transAxes)
        ax.tick_params(length=0, pad=5)
        ax.grid(False, axis="x")

    rows = []

    def rate(p, m, key):
        r = cond[p, m]
        a = 100 * np.array([float(r[key + s]) for s in ("", "_lo", "_hi")])
        rows.append([p, m, key, *a, r["scenes"], r["clusters"], r["weights"]])
        return a

    ax = axes[0, 0]
    panel(ax, "a", "Learning to handle crossing traffic")
    levels = (32, 128, 512, 896)
    for m, label, c, marker in [
        ("polar", "Action field", GREEN, "o"),
        ("none", "Field + polar", INK, "s"),
        ("polar_cnn", "Polar CNN", BLUE, "D"),
        ("backup", "Joint without braking channel", AMBER, "^"),
    ]:
        vals = np.asarray(
            [rate(f"repx_exact_tracked_{n}_s1", m, "success") for n in levels]
        )
        x = np.arange(4)
        ax.plot(x, vals[:, 0], marker=marker, ms=5, lw=1.7, label=label, color=c)
        ax.fill_between(x, vals[:, 1], vals[:, 2], color=c, alpha=0.11, linewidth=0)
    ax.set(
        xticks=x,
        xticklabels=levels,
        ylim=(0, 105),
        ylabel="Arrival (%)",
        xlabel="Teacher attempts per distribution",
    )
    ax.legend(
        frameon=False,
        fontsize=7.7,
        loc="upper left",
        bbox_to_anchor=(-0.1, -0.255),
        ncols=2,
        columnspacing=1,
        handlelength=1.5,
    )
    ax = axes[0, 1]
    panel(ax, "b", "Isolating the braking channel")
    for j, (p, label, c) in enumerate(
        (("cut", "Cut-in", GREEN), ("turn", "Turning", BLUE))
    ):
        vals = np.array(
            [
                rate("route_" + p + "_s1", m, "swept_clear")
                for m in ("field", "local", "polar", "joint")
            ]
        )
        xs = np.arange(4) + (j - 0.5) * 0.37
        ax.bar(xs, vals[:, 0], width=0.34, color=c, label=label)
        ax.errorbar(
            xs,
            vals[:, 0],
            yerr=np.vstack([vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]]),
            color=INK,
            fmt="none",
            capsize=2,
            lw=0.9,
        )
    ax.set(
        ylim=(0, 109),
        xticks=np.arange(4),
        xticklabels=["Field", "Field minus\nbraking", "Polar", "Joint"],
        ylabel="Arrival with clearance (%)",
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
    )
    ax = axes[1, 0]
    panel(ax, "c", "Distillation and online planning")
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ordered = [
        ("Flow alone", "s1", FAINT),
        ("BC alone", "strict", BLUE),
        ("Cold 320", "320", FAINT),
        ("Analytic gate", "field_gate", FAINT),
        ("Flow gate", "teacher", INK),
        ("BC gate", "strict", GREEN),
    ]
    for i, (label, m, c) in enumerate(ordered):
        p = "distill_pooled_s1" if i < 2 else "distill_pooled_s1_gate"
        y, lo, hi = rate(p, m, "swept_clear")
        ax.plot([lo, hi], [i, i], c=c, lw=2)
        ax.plot([y], [i], marker="o", ms=6, c=c)
        ax.text(106, i, f"{y:.1f}", ha="right", va="center", size=9, color=c)
    ax.set(
        xlim=(0, 108),
        ylim=(5.5, -0.5),
        yticks=range(len(ordered)),
        yticklabels=[name for name, _, _ in ordered],
        xlabel="Arrival with clearance on turns (%)",
    )
    ax = axes[1, 1]
    panel(ax, "d", "Single-core controller time")
    names = ["student_s1", "cold64", "field_student", "student", "teacher", "cold320"]
    labels = ["BC alone", "Cold 64", "Field gate¹", "BC gate", "Flow gate", "Cold 320"]
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    for i, m in enumerate(names):
        rec = times["latency_student", m]
        avg, high = float(rec["mean_ms"]), float(rec["p95_ms"])
        c = (
            GREEN
            if m == "student"
            else INK
            if m == "teacher"
            else BLUE
            if m in ("field_student", "student_s1")
            else FAINT
        )
        ax.plot([avg, high], [i, i], lw=1.2, c=c)
        ax.plot(avg, i, "o", ms=6, c=c)
        ax.plot(high, i, "|", ms=10, c=c)
        rows.append(
            ["latency_student", m, "mean_ms", avg, "", "", rec["episodes"], 2, 1]
        )
        rows.append(
            ["latency_student", m, "p95_ms", high, "", "", rec["episodes"], 2, 1]
        )
    ax.set(
        xlim=(0, 13),
        ylim=(5.5, -0.5),
        yticks=range(6),
        yticklabels=labels,
        xlabel="Decision time (ms)     ● mean     | 95th percentile",
    )
    fig.text(
        0.02,
        0.053,
        "a–c   Paired simulation scenes. Bands and error bars show 95% seed-cluster bootstrap intervals conditional on the evaluated weights.",
        size=8.1,
        color=FAINT,
    )
    fig.text(
        0.02,
        0.026,
        "b–c   Clearance ≥ 0.025 body lengths throughout the interpolated trajectory.    d   36 episodes per method. ¹ Gated field-only student.",
        size=8.1,
        color=FAINT,
    )
    for ext in ("pdf", "svg", "png"):
        fig.savefig(folder / ("main_figure." + ext), dpi=240)
    plt.close(fig)
    with (folder / "figure_data.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "panel",
                "method",
                "metric_percent_or_ms",
                "estimate",
                "lower_95",
                "upper_95",
                "scenes",
                "seed_clusters",
                "replicas",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    main()
