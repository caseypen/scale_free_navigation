"""Plot paired simulation results without any pretrained weights or external assets."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TEAL, ORANGE, NAVY, INK = "#00776f", "#c25522", "#455b91", "#1a2c40"


def plot(folder):
    with (folder / "conditions.csv").open() as f:
        table = {(r["domain"], r["sensor"], r["method"]): r for r in csv.DictReader(f)}
    with (folder / "contrasts.csv").open() as f:
        diffs = {(r["domain"], r["sensor"], r["method"], r["reference"]): r
                 for r in csv.DictReader(f) if r["domain"] == r["reference_domain"]}
    with (folder / "scaling.csv").open() as f:
        scaling = list(csv.DictReader(f))
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#adbdc6", "pdf.fonttype": 42, "axes.titlepad": 14,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3))
    fig.subplots_adjust(left=.163, right=.97, top=.858, bottom=.125, hspace=.58, wspace=.69)
    fig.text(.025, .962, "What transfers across simulated robots?", fontsize=17, weight="bold")
    fig.text(.026, .928, "Paired simulations   /   95% cluster bootstrap intervals in A–C", fontsize=10)
    fig.legend(handles=[
        Line2D([], [], marker=marker, color=color, ls="none", label=label)
        for marker, color, label in [("o", TEAL, "DCSVF-VFG"), ("s", NAVY, "Analytic"),
                                      ("^", ORANGE, "Always MPPI")]
    ], loc="upper right", bbox_to_anchor=(.979, .969), frameon=False, ncol=3,
       handletextpad=.25, columnspacing=1)

    def setup(ax, title, labels, xlabel):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.grid(axis="x", color="#e0e7ec", lw=.7)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .5, -.5)
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel(xlabel, labelpad=7)

    def interval(ax, row, field, y, color, marker):
        x, lo, hi = (float(row[field + suffix]) for suffix in ("", "_lo", "_hi"))
        ax.plot([lo, hi], [y, y], lw=1.7, color=color, solid_capstyle="round")
        ax.plot(x, y, marker=marker, color=color, ms=5, mew=.5, mec="white")

    def sensors(ax, title, groups):
        setup(ax, title, [g[2] for g in groups], "Success under each simulator’s criterion (%)")
        for i, (domain, sensor, _) in enumerate(groups):
            for shift, policy, color, marker in [
                (-.2, "vfg_analytic", TEAL, "o"), (0, "analytic_guided", NAVY, "s"),
                (.2, "cold_guided", ORANGE, "^"),
            ]:
                interval(ax, table[domain, sensor, policy], "success", i + shift, color, marker)
        ax.set_xlim(-2, 102)
        ax.set_xticks(range(0, 101, 20))

    sensors(axes[0, 0], "A    IR-SIM turns by obstacle information", [
        ("turns", "exact_tracked", "All nearby discs"),
        ("turns", "exact_disc_hit", "Hit discs only"),
        ("turns", "exact_visible", "Hits + velocity"),
        ("turns", "exact_ray_pos", "Hits only"),
    ])
    sensors(axes[0, 1], "B    Jackal and magnetic robot", [
        ("barn", "positions", "BARN   Static"),
        ("dynabarn", "velocity", "Dyna   Hits + velocity"),
        ("dynabarn", "positions", "Dyna   Hits only"),
        ("magrobot", "known", "Mag   Matched velocity"),
        ("magrobot", "scan_arc", "Mag   Two scans"),
        ("magrobot", "none", "Mag   Hits only"),
    ])
    ax = axes[1, 0]
    groups = [
        ("replication", "exact_tracked", "All nearby discs"),
        ("replication", "exact_disc_hit", "Hit discs only"),
        ("replication", "exact_visible", "Hits + velocity"),
        ("replication", "exact_ray_pos", "Hits only"),
        ("cut_in_channels", "exact_visible", "Cut-in   Hits + velocity"),
        ("dynabarn_channels", "velocity", "Dyna   Hits + velocity"),
        ("magrobot_channels", "scan_arc", "Mag   Two scans"),
    ]
    setup(ax, "C    Hybrid after removing neural input F₂",
          [g[2] for g in groups], "Success change without F₂ (percentage points)")
    ax.axvline(0, color=INK, lw=.8)
    for i, (domain, sensor, _) in enumerate(groups):
        prefix = "vfg_analytic_" if domain == "magrobot_channels" else ""
        row = diffs[domain, sensor, prefix + "full", prefix + "drop2"]
        effect = {"gain": -float(row["gain_pp"]), "gain_lo": -float(row["gain_pp_hi"]),
                  "gain_hi": -float(row["gain_pp_lo"])}
        interval(ax, effect, "gain", i, TEAL, "o")
    ax.set_xlim(-12, 55)
    ax = axes[1, 1]
    setup(ax, "D    Cross-platform prediction error",
          ["Space and time", "Braking margin", "Free braking weight"],
          "Mean Brier score across directions (lower is better)")
    for i, m in enumerate(("space_time", "margin", "free_stop")):
        for k, (regime, label, color) in enumerate([
            ("independent", "Nominal timing", NAVY), ("phase_shift", "Shifted timing", ORANGE),
        ]):
            values = [float(r["brier"]) for r in scaling if r["regime"] == regime and r["model"] == m]
            y = i + (k - .5) * .33
            score = np.mean(values)
            ax.barh(y, score, height=.26, color=color, label=label if not i else None)
            ax.text(score + .004, y, f"{score:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, .255)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.05), frameon=False, fontsize=8)
    ax.set_ylim(2.55, -.87)
    fig.text(.025, .041, "A–B   Frozen model. IR-SIM requires swept clearance, Jackal requires strict arrival and MagRobot uses its native success flag.", fontsize=9)
    fig.text(.025, .019, "C   Matched retraining with the braking screen intact. The first four rows use fresh IR-SIM turns.    D   Two simulated platform proxies.", fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"transfer.{suffix}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.9), sharey=True)
    fig.subplots_adjust(left=.085, right=.982, top=.72, bottom=.20, wspace=.12)
    fig.text(.025, .93, "An early speed cap changes the effect of the braking input",
             fontsize=15, weight="bold")
    fig.text(.025, .87, "IR-SIM turns with visible hits and current velocities   /   216 paired layouts per condition",
             fontsize=10)
    for ax, (domain, title) in zip(axes, [("replication", "Original crossing"),
                                         ("rush", "Mover accelerates"), ("pause", "Mover pauses")]):
        ax.set_title(title, loc="center", fontsize=11, weight="bold", pad=10)
        ax.grid(axis="y", color="#e0e7ec", lw=.7)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 1], ["Uncapped", "Startup cap"])
        ax.set_xlim(-.21, 1.21)
        ax.set_ylim(0, 102)
        ax.tick_params(length=0, pad=6)
        for i, (method, label, color, marker) in enumerate([
            ("full", "All neural inputs", NAVY, "s"),
            ("drop2", "Neural input F₂ removed", TEAL, "o"),
            ("analytic_guided", "Analytic proposal", ORANGE, "^"),
        ]):
            names = [domain, "startup_cap" if domain == "replication" else domain + "_cap"]
            rows = [table[name, "exact_visible", method] for name in names]
            means = np.array([float(row["success"]) for row in rows])
            bounds = np.array([[float(row["success_" + k]) for row in rows] for k in ("lo", "hi")])
            ax.errorbar(np.arange(2) + (i - 1)*.09, means, yerr=np.abs(bounds - means),
                        color=color, marker=marker, label=label, markersize=6, lw=1.6,
                        elinewidth=1, capsize=3, markeredgewidth=.8)
    axes[0].set_ylabel("Swept-clear arrival (%)", labelpad=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .81),
               ncol=3, frameon=False)
    fig.text(.025, .079, "The cap limits the forward command to 0.30 for the first L / vmax seconds. The hybrid retains its full braking screen.", fontsize=9)
    fig.text(.025, .033, "Intervals resample 24 environment seeds. Paired differences and their 95% intervals are reported separately.", fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"timing.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/motion_transfer"))
    plot(parser.parse_args().out)
