"""Read archived training outlines. Never reset an environment or open test results."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scale_free_nav.p03_main.audit import keep_mask
from scale_free_nav.p03_main.core import DOMAINS, ROOT, SEEDS, checksum


def shoulder(vertices):
    """Detect centered two-width rectangles joined at one step along body x."""
    if len(vertices) != 8:
        return None
    by_x = {}
    for x, y in vertices:
        by_x.setdefault(round(x, 8), set()).add(round(y, 8))
    if len(by_x) != 3:
        return None
    left, split, right = sorted(by_x)
    a, b = by_x[left], by_x[right]
    if (left, right) != (-0.5, 0.5) or len(a) != 2 or len(b) != 2:
        return None
    if min(a) != -max(a) or min(b) != -max(b) or a == b or by_x[split] != a | b:
        return None
    ring = np.asarray(vertices)
    if not np.all(np.min(np.abs(ring - np.roll(ring, 1, axis=0)), axis=1) < 1e-8):
        return None
    front = max(b) > max(a)
    return ("front" if front else "rear", 0.5 - split if front else split + 0.5,
            min(max(a), max(b)) * 2, max(max(a), max(b)) * 2)


def summarize(entries):
    totals = Counter()
    widths = []
    for row in entries:
        totals["records"] += 1
        match = shoulder(row["vertices"])
        if match is None:
            continue
        side, depth, stem, span = match
        totals[side] += 1
        widths.append(depth)
        totals["depth_at_most_0.2L"] += depth <= 0.2 + 1e-8
        totals["span_at_most_1.5_stem"] += span <= 1.5 * stem + 1e-8
    return dict(totals, depth_range_L=[round(min(widths), 6), round(max(widths), 6)])


def retained():
    verified = json.loads((ROOT / "verified_data.json").read_text())
    for name in DOMAINS:
        data = ROOT / "data" / (name + ".npz")
        log = data.with_suffix(".jsonl")
        assert checksum(data) == verified[name]["sha256"]
        assert checksum(log) == verified[name]["attempt_log"]
        with np.load(data) as z:
            accepted = set(z["seed"][keep_mask(z["aux"], z["act"])].tolist())
        assert len(accepted) == verified[name]["kept_episodes"]
        for row in map(json.loads, log.read_text().splitlines()):
            if row["seed"] in accepted:
                yield row


def resets(run):
    for i in range(87):
        yield from json.loads((ROOT / "formal" / run / f"resets_{i}.json").read_text())


def main():
    runs = json.loads((ROOT / "weight_lock.json").read_text())["runs"]
    ppo = {}
    for seed in SEEDS:
        run = f"C{seed}"
        ppo[run] = summarize(resets(run))
        assert ppo[run]["records"] == sum(runs[run]["resets"].values())
    result = {"retained_bc_episodes": summarize(retained()), "ppo_c_by_run": ppo,
              "ppo_c_totals": {key: sum(row[key] for row in ppo.values())
                               for key in ppo["C101"] if key != "depth_range_L"}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
