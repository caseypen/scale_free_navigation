"""Generate the provisional schedule and schematic. No trial data are read or written."""
import argparse
import csv
from itertools import permutations
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
PLATFORMS = ("magnetic", "limo", "scout")
METHODS = ("frozen_31", "analytic", "guided_mppi")
TASKS = ("static_turn", "visible_crossing", "blind_turn")
PLAN = HERE / "hardware_plan_PROVISIONAL.csv"


def schedule(n, seed):
    """Block on platform and layout. Balance all six orders within each traffic stratum."""
    if n <= 0 or n % 12:
        raise ValueError("Use a positive multiple of 12 for exact order balance in both blind strata.")
    rng = Random(seed)
    for platform in PLATFORMS:
        blocks = []
        for task in TASKS:
            traffic = ("empty", "moving") if task == "blind_turn" else (
                "moving" if task == "visible_crossing" else "empty",
            )
            for stratum in traffic:
                orders = list(permutations(METHODS)) * (n // (6 * len(traffic)))
                rng.shuffle(orders)
                for j, order in enumerate(orders, 1):
                    layout = f"{task}_{stratum}_{j:03d}"
                    blocks.append((task, stratum, layout, order))
        rng.shuffle(blocks)
        for block, (task, traffic, layout, order) in enumerate(blocks, 1):
            for position, method in enumerate(order, 1):
                yield {
                    "assignment_id": f"{platform}_{layout}_{method}",
                    "status": "planned",
                    "platform": platform, "block": block, "layout_id": layout,
                    "task": task, "traffic": traffic, "order": position, "method": method,
                    "randomization_seed": seed,
                }


def draw_design():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    ink, teal, rust = "#192f45", "#00776f", "#bd591d"
    plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.65))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99, wspace=.08)
    names = ("A    Static turn", "B    Visible crossing", "C    Blind turn")
    notes = ("Vary opening width / L", "Vary crossing time / T", "Vary approach / L, include empty trials")
    for i, ax in enumerate(axes):
        ax.set(xlim=(0, 10), ylim=(0, 8))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(.1, 7.25, names[i], weight="bold", fontsize=11, color=ink)
        ax.text(.1, .1, notes[i], fontsize=8.7, color=ink)
        ax.add_patch(Rectangle((0, .85), 10, 5.85, facecolor="#f3f7f8", edgecolor="none"))
        for x, y, w, h in ((0, .85, 10, .55), (9.45, 1.4, .55, 5.3)):
            ax.add_patch(Rectangle((x, y), w, h, facecolor="#c6d1da"))
        if i != 1:
            ax.add_patch(Rectangle((0, 3.67), 5.9, 3.03, facecolor="#c6d1da"))
            ax.text(2.9, 5.15, "Occluder" if i == 2 else "Wall", ha="center", color=ink)
        ax.add_patch(Rectangle((.65, 2.03), 1.42, .9, facecolor=teal))
        ax.annotate("", xy=(3.6, 2.48), xytext=(2.14, 2.48),
                    arrowprops=dict(arrowstyle="-|>", color=teal, lw=1.8))
        ax.text(1.35, 3.15, "Start", ha="center", color=teal)
        ax.plot(8.5, 5.63, marker="*", markersize=14, color=teal)
        ax.text(8.5, 4.78, "Goal", ha="center", color=teal)
        if i:
            ax.add_patch(Circle((6.68, 5.88), .37, facecolor=rust))
            ax.annotate("", xy=(6.68, 1.75), xytext=(6.68, 5.48),
                        arrowprops=dict(arrowstyle="-|>", ls="--", color=rust, lw=1.55))
        else:
            ax.annotate("", xy=(5.89, 4.2), xytext=(9.43, 4.2),
                        arrowprops=dict(arrowstyle="<->", color=ink))
    for extension in ("png", "pdf"):
        fig.savefig(HERE / f"hardware_design.{extension}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", type=int, default=12, help="Per task and platform")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    plan = list(schedule(args.layouts, args.seed))
    with PLAN.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=plan[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(plan)
    print(f"{len(plan)} planned assignments in {PLAN.name}. No hardware observations.")
    draw_design()
