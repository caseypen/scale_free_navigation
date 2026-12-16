"""Rebuild the scale illustration and paired FleetWorld estimates for the English draft.

Run from the repository root. The default uses the two portable tables. Pass
--extract to recreate them from the local historical simulation ledgers.
"""
import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import box

from scale_free_nav import DriveParameters, Observation, PolygonFootprint, native
from scale_free_nav.representation import viability_field
from scale_free_nav.study.statistics import cluster_estimate

OUT = Path("reports/simulation_study/sr_next/manuscript")
FITS = (31, 47, 83)
ROBOTS = ("limo", "scout")
TASKS = ("cluttered_20", "chicane_trap", "dyn_crossing", "hw_mismatch")
LENGTHS = (.003, .006, .06, .6, 2.4)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def ledger(folder):
    with (Path("runs") / folder / "episodes.jsonl").open() as f:
        yield from map(json.loads, f)


def extract():
    rows = defaultdict(dict)
    hashes = {}
    sources = ["limo_scout_dcsvf_0shot_v2", "limo_scout_mppi_br"]
    sources += [f"eval_ft_{r}_s{s}_v2" for r, s in product(ROBOTS, FITS)]
    for source in sources:
        for ep in ledger(source):
            robot, scenario, seed = ep["robot_key"], ep["scenario"], ep["seed"]
            if robot not in ROBOTS or seed not in range(960000, 960016):
                continue
            names = {"cold_guided_64x2": "guided", "author_analytic": "br", "proposed": "exact"}
            for s in FITS:
                names[f"dcsvf_vfg_0shot_s{s}"] = f"frozen_{s}"
                names[f"{robot}_s{s}_30k_vfg"] = f"adapted_{s}"
            label = names.get(ep["group"])
            if label is None:
                continue
            key = robot, scenario, seed
            if hashes.setdefault(key, ep["scene_hash"]) != ep["scene_hash"] or label in rows[key]:
                raise ValueError(f"Duplicate or mismatched trial {key}, {label}")
            rows[key][label] = int(ep["strict_arrival"])
    write("fleet_pairs.csv", [
        dict(robot=r, task=t, seed=s, scene_hash=hashes[r,t,s], **rows[r,t,s])
        for r, t, s in sorted(rows)
    ])
    write("scale_pairs.csv", [dict(seed=e["seed"], course=e["course"], length_m=e["length_m"],
                                    outcome=e["outcome"], steps=e["steps"])
                              for e in ledger("study/sr_scale800")])


def fleet():
    rows = read("fleet_pairs.csv")
    grid = {(r["robot"], r["task"], int(r["seed"])) for r in rows}
    if grid != set(product(ROBOTS, TASKS, range(960000, 960016))) or len(rows) != len(grid):
        raise ValueError("Incomplete paired fleet data")
    result = []
    for robot in ROBOTS:
        block = [r for r in rows if r["robot"] == robot]
        ids = [int(r["seed"]) for r in block]

        def rate(name):
            cols = [f"{name}_{s}" for s in FITS] if name in ("frozen", "adapted") else [name]
            return 100 * np.mean([[int(r[k]) for k in cols] for r in block], axis=1)

        for a, b in (("frozen", "guided"), ("frozen", "exact"), ("frozen", "br"),
                     ("adapted", "frozen"), ("adapted", "guided"), ("adapted", "exact")):
            x, y = rate(a), rate(b)
            est = cluster_estimate(x - y, ids)
            result.append(dict(robot=robot, method=a, ref=b, method_pct=x.mean(), ref_pct=y.mean(),
                               delta_pp=est["point"], lo=est["lo"], hi=est["hi"], clusters=est["clusters"]))
    write("fleet_contrasts.csv", result)


def example(length, speed, braking):
    """Geometrically similar dimensionless scene, rightward goal and stationary returns."""
    T = length / speed
    turn = 1.5 / T
    drive = DriveParameters(length, speed, turn, 1.25 * speed / T, braking * speed / T,
                            3 * turn / T, .16 * T, .14 * T)
    points = np.array([[1.24, -.08], [1.24, .07], [1.24, .22], [1.24, .37]])
    obs = Observation.from_physical(drive, points * length, [.7 * speed, 0.],
                                    [4 * length, .5 * length], safety_clearance=.075 * length)
    return viability_field(drive.dimensionless(), PolygonFootprint(box(-.5, -.25, .5, .25)),
                           obs, steps_per_phase=12, terminal_hold=.5).channels


def illustration():
    rows = read("scale_pairs.csv")
    runs = {(int(r["seed"]), r["course"], float(r["length_m"])): r for r in rows}
    keys = sorted({k[:2] for k in runs})
    if len(rows) != 720 or len(runs) != 720 or len(keys) != 144:
        raise ValueError("Invalid rescaling series")
    counts = []
    for L in LENGTHS:
        a = [runs[k + (L,)] for k in keys]
        b = [runs[k + (.6,)] for k in keys]
        counts.append([sum(x["outcome"] == "success" for x in a),
                       sum(x["outcome"] == y["outcome"] for x, y in zip(a, b)),
                       sum(x["steps"] == y["steps"] for x, y in zip(a, b))])
    native.configure("reference")
    small = example(.003, .003, 1.5)
    large = example(2.4, 1.2, 1.5)
    weak = example(2.4, 1.2, .45)
    np.testing.assert_allclose(small, large, rtol=0, atol=1e-12)
    assert np.max(abs(large[2] - weak[2])) > .1
    print("Scale check", counts, "max field difference", np.max(abs(small - large)))

    ink, teal, blue, orange = "#182f42", "#00776f", "#455b91", "#c25522"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#c5cfd7",
                         "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10, 5.1))
    fig.text(.025, .934, "A    Predicted braking margin across candidate commands", weight="bold", fontsize=12)
    for i, (field, title) in enumerate([(small, "3 mm     b* = 1.50"), (large, "2.4 m     b* = 1.50"),
                                         (weak, "2.4 m     b* = 0.45")]):
        ax = fig.add_axes([.085 + i * .29, .495, .192, .351])
        im = ax.imshow(field[2], origin="lower", extent=(-1.1, 1.1, -1.1, 1.1),
                       cmap="BrBG", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([-1,0,1])
        ax.set_yticks([-1,0,1])
        ax.tick_params(length=0)
        ax.set_xlabel("Yaw command")
        if i == 0:
            ax.set_ylabel("Forward command")
    cb = fig.colorbar(im, cax=fig.add_axes([.9,.51,.014,.32]), ticks=[-1,0,1])
    cb.set_label("F₂")
    fig.text(.025, .328, "B    Matched simulations at five body lengths", weight="bold", fontsize=12)
    for i, label in enumerate(["Body length", "Arrivals", "Same outcome", "Same step count"]):
        y = .258 - .066 * i
        fig.text(.044, y, label, fontsize=10, weight="bold" if not i else "normal")
        for j, values in enumerate(counts):
            txt = ["3 mm", "6 mm", "60 mm", "600 mm", "2,400 mm"][j] if not i else f"{values[i-1]}/144"
            fig.text(.306 + .154*j, y, txt, ha="center", fontsize=10, weight="bold" if not i else "normal",
                     color=[ink, teal, blue, orange][i])
    fig.add_artist(plt.Line2D([.04,.975],[.234,.234], color="#bccbd0", lw=.8))
    for ext in ("pdf","png"):
        fig.savefig(OUT / ("scale_field." + ext), dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    fleet()
    illustration()
