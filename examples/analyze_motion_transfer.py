"""Check pairing and reproduce the motion-transfer supplement from episode records."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from examples import study_magrobot_combinations as combos
from examples import study_motion_transfer as motion
from examples import study_transfer_controls as controls
from examples.study_sim2real_scaling import _fit_logistic
from scale_free_nav.study.statistics import cluster_estimate, prefixed

REPORT = Path("reports/motion_transfer")
MODELS = ("raw_si", "length_only", "space_time", "margin", "free_stop")
DOMAINS = (*motion.SENSORS, *controls.CONTROL_SUITES, "combinations", "crossing", "replay")
PRIOR = {
    "original_crossing": ("sr_scaling_law", None),
    "original_analytic": ("sr_turn_base", "analytic_guided"),
    "original_s31": ("sr_turn_vfg_s31", "vfg_analytic"),
    "identification": ("sr_online_id", None),
}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pack(root, archive):
    """Store episode ledgers, including the historical rows needed for comparisons."""
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=9) as z:
        for name in DOMAINS:
            for f in ("episodes.jsonl", "config.json"):
                z.write(root / name / f, name + "/" + f)
        for path in sorted((root / "weights").glob("*.json")):
            z.write(path, "weights/" + path.name)
        for folder in [f"ft_s{s}_all9_safeppo_v3" for s in motion.SEEDS] + ["sttrl_ft_all9"]:
            log = json.loads((root.parent / folder / "cost_log.json").read_text())
            z.writestr("costs/" + folder + ".json", json.dumps(log["runs"], indent=2))
        z.write(root.parent / "study/sr_unified/backbone_field_s31.json", "original_s31/training.json")
        for name, (run, policy) in PRIOR.items():
            source = root.parent / "study" / run / "episodes.jsonl"
            lines = [s for s in source.read_bytes().splitlines(keepends=True)
                     if policy is None or json.loads(s)["policy"] == policy]
            z.writestr(name + "/episodes.jsonl", b"".join(lines))


def expected(name):
    if name in motion.SENSORS:
        return motion.grid(name)
    if name in controls.CONTROL_SUITES:
        return controls.channel_grid(name)
    if name == "combinations":
        return combos.grid()
    if name == "crossing":
        return controls.crossing_grid()
    if name == "replay":
        return [dict(seed=s, course=c, split=d, policy=p, sensor="exact_tracked")
                for s, c, d, p in product(range(920000, 920048), motion.IR_COURSES[:3],
                                          motion.HOLDOUTS, ("vfg_analytic", "analytic_guided"))]
    raise ValueError(name)


def check_grid(name, rows):
    for i, (row, identity) in enumerate(zip(rows, expected(name), strict=True)):
        if any(row[k] != v for k, v in identity.items()):
            raise ValueError(f"{name} row {i}: wrong trial identity")
        if row.get("guard") == "startup_cap" and row["first_u"] > 0.30 + 1e-7:
            raise ValueError(f"{name} row {i}: startup limit violated")


def scene(row):
    if "world" in row:
        return row["world"], row["seed"]
    return row["seed"], row.get("scenario", row.get("course")), row.get("split")


def check_pairing(rows):
    observed = {}
    traffic = {}
    for r in rows:
        if "world" in r:
            continue
        key = scene(r)
        signature = (r["scene_hash"], r.get("capability"), r.get("planner_seed"))
        if observed.setdefault(key, signature) != signature:
            raise ValueError(f"Unmatched scenes, capabilities or planner seeds at {key}")
        if r.get("profile") and traffic.setdefault((key, r["profile"]), r["traffic_hash"]) != r["traffic_hash"]:
            raise ValueError(f"Unmatched motion schedule at {key}")


def read(archive):
    with ZipFile(archive) as z:
        data = {}
        configs = {}
        for name in (*DOMAINS, *PRIOR):
            with z.open(name + "/episodes.jsonl") as f:
                rows = [json.loads(s) for s in f]
            if name in DOMAINS:
                cfg = json.loads(z.read(name + "/config.json"))
                configs[name] = cfg
                if cfg["count"] != len(rows):
                    raise ValueError(f"Incomplete run {name}")
                check_grid(name, rows)
            data[name] = rows
        for name in motion.SENSORS:
            if configs[name]["sha256"] != configs["barn"]["sha256"]:
                raise ValueError("Different frozen checkpoints")
        if configs["replay"]["sha256"] != configs["barn"]["sha256"]["31"]:
            raise ValueError("Unexpected replay checkpoint")
        reference = json.loads(z.read("original_s31/training.json"))
        for name in controls.CONTROL_SUITES:
            if configs[name]["sha256"] != configs["irsim_channels"]["sha256"]:
                raise ValueError("Different retrained checkpoints")
            for filename, digest in configs[name]["sha256"].items():
                meta = json.loads(z.read("weights/" + filename.replace(".pt", ".json")))
                if meta["checkpoint_sha256"] != digest:
                    raise ValueError(f"Checkpoint mismatch {filename}")
                for key in ("hashes", "steps", "lr", "domain_weights", "domain_frames", "batch"):
                    if meta[key] != reference[key]:
                        raise ValueError(f"Training mismatch {filename}, {key}")
        if configs["crossing"]["sha256"]["vfg_gru_s31.pt"] != configs["barn"]["sha256"]["31"]:
            raise ValueError("Unexpected scaling checkpoint")
        for s in motion.SEEDS:
            if configs["combinations"]["sha256"][f"frozen_{s}"] != configs["barn"]["sha256"][str(s)]:
                raise ValueError(f"Unexpected MagRobot checkpoint {s}")
    check_pairing(data["irsim"] + data["irsim_discs"] + data["irsim_channels"])
    check_pairing(data["magrobot"] + data["magrobot_channels"])
    check_pairing(data["replication"] + data["extension"] + data["timing"] + data["timing_cap"])
    check_pairing(data["combinations"])
    check_pairing(data["replay"] + data["original_analytic"] + data["original_s31"])
    return data


def metrics(r):
    if "world" in r:
        return [r["strict_arrival"], r["collision"], r["timeout"], r["s2_trigger_rate"]]
    if r["outcome"] not in ("success", "collision", "timeout"):
        raise ValueError("Missing terminal outcome")
    success = r["outcome"] == "success"
    if "split" in r:
        success &= r["swept_lo_L"] >= 0.025
    return [success, r["outcome"] == "collision", r["outcome"] == "timeout",
            r["s2_steps"] / r["steps"]]


def aggregate(rows):
    """Average model replicates inside each layout. The first scene index is the cluster."""
    by_scene, by_fit = defaultdict(list), defaultdict(list)
    for r in rows:
        values = metrics(r)
        by_scene[scene(r)].append(values)
        by_fit[r.get("training_seed")].append(values[0])
    if not rows or len({len(v) for v in by_scene.values()}) != 1:
        raise ValueError("Empty or unbalanced condition")
    ids = sorted(by_scene)
    arr = 100 * np.asarray([np.mean(by_scene[i], axis=0) for i in ids])
    cluster = [k[0] for k in ids]
    out = dict(layouts=len(ids), clusters=len(set(cluster)), trials=len(rows),
               passes=sum(sum(m[0] for m in v) for v in by_scene.values()))
    for fit in motion.SEEDS:
        out[f"sr_{fit}"] = 100 * np.mean(by_fit[fit]) if fit in by_fit else ""
    out.update(prefixed("success", cluster_estimate(arr[:, 0], cluster)))
    out.update(collision=arr[:, 1].mean(), timeout=arr[:, 2].mean(), s2=arr[:, 3].mean())
    out["mean_first_command"] = np.mean([r["first_u"] for r in rows]) if "first_u" in rows[0] else ""
    return ids, arr, out


def tables(data):
    summary, contrasts = [], []
    conditions = {}

    def add(domain, sensor, method, rows):
        key = domain, sensor, method
        ids, arr, out = aggregate(rows)
        conditions[key] = ids, arr
        summary.append(dict(domain=domain, sensor=sensor, method=method, **out))
        return key

    def compare(a, b):
        ids, x = conditions[a]
        keys, y = conditions[b]
        if ids != keys:
            raise ValueError(f"Unpaired contrast {a} vs {b}")
        diff = dict(domain=a[0], sensor=a[1], method=a[2], reference_domain=b[0],
                    reference_sensor=b[1], reference=b[2])
        for j, field in enumerate(("gain_pp", "collision_pp", "timeout_pp", "s2_pp")):
            diff.update(prefixed(field, cluster_estimate(x[:, j] - y[:, j], [k[0] for k in ids])))
        contrasts.append(diff)

    irsim = data["irsim"] + data["irsim_discs"]
    for domain, rows in (
        ("barn", data["barn"]), ("dynabarn", data["dynabarn"]),
        ("turns", [r for r in irsim if r["course"] != "fast_cut_in"]),
        ("cut_in", [r for r in irsim if r["course"] == "fast_cut_in"]),
        ("magrobot", data["magrobot"]),
    ):
        prev = None
        for sensor in dict.fromkeys(r["sensor"] for r in rows):
            methods = {}
            for name in ("vfg_analytic", "analytic_guided", "cold_guided"):
                subset = [r for r in rows if r["sensor"] == sensor and r["policy"] == name]
                methods[name] = add(domain, sensor, name, subset)
            ours = methods["vfg_analytic"]
            for baseline in ("analytic_guided", "cold_guided"):
                compare(ours, methods[baseline])
            if prev:
                compare(prev, ours)
            prev = ours
        if domain in ("turns", "cut_in"):
            compare((domain, "exact_tracked", "vfg_analytic"), (domain, "exact_disc_hit", "vfg_analytic"))
            compare((domain, "exact_disc_hit", "vfg_analytic"), (domain, "exact_visible", "vfg_analytic"))
        if domain == "magrobot":
            compare((domain, "known", "vfg_analytic"), (domain, "none", "vfg_analytic"))

    for domain in ("irsim_channels", "magrobot_channels"):
        for policy in controls.POLICIES:
            keys = {}
            for variant in controls.MASKS:
                rows = [r for r in data[domain] if r["policy"] == policy and r["variant"] == variant]
                keys[variant] = add(domain, rows[0]["sensor"], policy + "_" + variant, rows)
            for variant in ("drop1", "drop2"):
                compare(keys["full"], keys[variant])

    def control_group(domain, sensor, pool):
        keys = {}
        for method in ("full", "drop2", "analytic_guided", "cold_guided"):
            rows = [r for r in pool if r["sensor"] == sensor
                    and (r["variant"] == method or r["policy"] == method)]
            keys[method] = add(domain, sensor, method, rows)
        compare(keys["full"], keys["drop2"])
        for baseline in ("analytic_guided", "cold_guided"):
            compare(keys["drop2"], keys[baseline])
        return keys

    expanded = data["replication"] + data["extension"]
    for domain, group in (("replication", [r for r in expanded if r["course"] != "fast_cut_in"]),
                          ("cut_in_channels", [r for r in expanded if r["course"] == "fast_cut_in"])):
        for sensor in dict.fromkeys(r["sensor"] for r in group):
            control_group(domain, sensor, group)
    for profile in ("", "rush", "pause"):
        if profile:
            control_group(profile, "exact_visible", [r for r in data["timing"] if r["profile"] == profile])
        source = data["timing_cap"] if profile else data["timing"]
        capped = control_group((profile or "startup") + "_cap", "exact_visible",
                               [r for r in source if r["profile"] == profile])
        for method in capped:
            compare(capped[method], (profile or "replication", "exact_visible", method))
        compare(capped["full"], (profile or "replication", "exact_visible", "drop2"))
        compare(capped["analytic_guided"], (profile or "replication", "exact_visible", "drop2"))
    for sensor in ("velocity", "positions"):
        keys = {}
        for v in ("full", "drop2"):
            subset = [r for r in data["dynabarn_channels"] if r["sensor"] == sensor and r["variant"] == v]
            keys[v] = add("dynabarn_channels", sensor, v, subset)
        compare(keys["full"], keys["drop2"])

    for sc in ("pooled", *combos.COMBINATIONS):
        keys = {}
        for name in dict.fromkeys(m for m, _ in combos.METHODS):
            rows = [r for r in data["combinations"] if r["group"] == name
                    and (sc == "pooled" or r["scenario"] == sc)]
            keys[name] = add(sc, "native" if name.startswith("sttrl") else "scan_arc", name, rows)
        for name in ("frozen", "cold_guided", "sttrl", "sttrl_ft"):
            compare(keys["adapted"], keys[name])
        compare(keys["frozen"], keys["cold_guided"])

    for name, old in (("vfg_analytic", "original_s31"), ("analytic_guided", "original_analytic")):
        new = [r for r in data["replay"] if r["policy"] == name]
        compare(add("replay", "current", name, new), add("replay", "archived", name, data[old]))
    compare(("replay", "current", "vfg_analytic"), ("replay", "current", "analytic_guided"))
    return summary, contrasts


def features(rows, model):
    def one(r):
        d, t = r["d_avail_L"], r["tau_obs_star"]
        if model == "raw_si":
            return r["d_avail_m"], r["tau_obs_s"]
        if model == "length_only":
            return d, r["tau_obs_s"]
        if model == "space_time":
            return d, t
        if model == "free_stop":
            return d, r["d_stop_L"], t
        if model == "margin":
            return d - r["d_stop_L"], t
        raise ValueError(model)
    return np.array([one(r) for r in rows])


def scores(y, logits):
    """Rank logits directly to avoid artificial ties from sigmoid saturation."""
    p = expit(logits)
    pos = y.sum()
    if not 0 < pos < len(y):
        raise ValueError("AUC requires both outcomes")
    auc = (rankdata(logits) @ y - pos * (pos + 1) / 2) / (pos * (len(y) - pos))
    bins = np.minimum((p * 8).astype(int), 7)
    ece = abs(np.bincount(bins, weights=p - y)).sum() / len(p)
    return dict(auc=auc, brier=np.mean((p - y) ** 2), ece=ece)


def boundary(data):
    original, challenge = data["original_crossing"], data["crossing"]
    if len(original) != 800 or len({r["seed"] for r in original + challenge}) != 1600:
        raise ValueError("Invalid platform split or seed overlap")
    for a, b in zip(challenge[::2], challenge[1::2], strict=True):
        if any(a[k] != b[k] for k in ("d_avail_L", "v0_star", "d_stop_L", "tau_obs_star",
                                      "tau_cmd_star", "radius_L", "speed_y_star", "seed")):
            raise ValueError("Unpaired crossing phases")
    results, losses = [], defaultdict(dict)
    for source, target in (controls.PLATFORMS, controls.PLATFORMS[::-1]):
        train = [r for r in original if r["platform"] == source]
        for model in MODELS:
            y = np.array([float(r["swept_clear"]) for r in train])
            mu, std, w, bias = _fit_logistic(features(train, model), y)
            for regime, pool in (("historical", original), ("independent", challenge[::2]),
                                 ("phase_shift", challenge[1::2])):
                test = [r for r in pool if r["platform"] == target]
                if len(train) != 400 or len(test) != 400:
                    raise ValueError("Incomplete transfer")
                y = np.array([float(r["swept_clear"]) for r in test])
                logits = (features(test, model) - mu) / std @ w + bias
                losses[regime, target][model] = (expit(logits) - y) ** 2
                results.append(dict(source=source, target=target, regime=regime, model=model,
                                    n=len(y), prevalence=np.mean(y), **scores(y, logits)))
    for row in results:
        loss = losses[row["regime"], row["target"]]
        row.update(prefixed("brier_minus_space_time", cluster_estimate(
            loss[row["model"]] - loss["space_time"], np.arange(row["n"]))))
    return results


def diagnostics(data):
    """Matched secondary contrasts and checks on the proposed scaling variable."""
    effect = {}
    previous = None
    for sensor in ("exact_tracked", "exact_disc_hit", "exact_visible"):
        def subset(variant):
            return aggregate([r for r in data["replication"]
                              if r["sensor"] == sensor and r["variant"] == variant])

        ids, full, _ = subset("full")
        keys, ablated, _ = subset("drop2")
        if ids != keys or (previous is not None and ids != previous):
            raise ValueError("Unpaired interaction")
        previous = ids
        effect[sensor] = ablated[:, 0] - full[:, 0]
    interaction = {
        other: cluster_estimate(effect["exact_visible"] - effect[other], [k[0] for k in ids])
        for other in ("exact_tracked", "exact_disc_hit")
    }
    attenuation = {}
    for profile in ("", "rush", "pause"):
        base = ([r for r in data["timing"] if r["profile"] == profile] if profile else
                [r for r in data["replication"] if r["sensor"] == "exact_visible"])
        capped = [r for r in data["timing" if not profile else "timing_cap"] if r["profile"] == profile]
        gains = []
        for rows in (base, capped):
            inputs = []
            for v in ("full", "drop2"):
                keys, values, _ = aggregate([r for r in rows if r["variant"] == v])
                if keys != previous:
                    raise ValueError("Unpaired speed intervention")
                inputs.append(values[:, 0])
            gains.append(inputs[1] - inputs[0])
        attenuation[profile or "nominal"] = cluster_estimate(gains[0] - gains[1], [k[0] for k in previous])

    methods = defaultdict(dict)
    for r in data["identification"]:
        key = r["seed"], r["course"], r["split"], r["regime"]
        if key in methods[r["method"]]:
            raise ValueError("Duplicate identification trial")
        methods[r["method"]][key] = 100 * int(r["swept_clear"])
    gated = methods["conf_gated_id"]
    if len(gated) != 720 or any(m.keys() != gated.keys() for m in methods.values()):
        raise ValueError("Incomplete identification trial grid")
    identification = {method: cluster_estimate([gated[k] - ref[k] for k in gated],
                                               [k[0] for k in gated])
                      for method, ref in methods.items() if method != "conf_gated_id"}

    original, challenge = data["original_crossing"], data["crossing"]
    crossing = dict(archived_distance_floored=sum(
        abs(r["d_avail_L"] - r["d_stop_L"] - r["delta_d_star"]) > 1e-10 for r in original
    ), phase_changed_outcome=sum(a["swept_clear"] != b["swept_clear"]
                                 for a, b in zip(challenge[::2], challenge[1::2], strict=True)))
    for name, rows in (("independent", challenge[::2]), ("phase_shift", challenge[1::2])):
        neg = [r for r in rows if r["d_avail_L"] < r["d_stop_L"]]
        crossing[name] = dict(negative=len(neg), negative_success=sum(r["swept_clear"] for r in neg),
                              never_visible=sum(r["reveal"] is None for r in rows))
    return dict(trials={name: len(data[name]) for name in DOMAINS},
                drop2_gain_visible_minus_other_pp=interaction, crossing=crossing,
                drop2_gain_uncapped_minus_capped_pp=attenuation,
                archived_conf_gated_id_minus_reference_pp=identification)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, help="Assemble an archive from a completed experiment folder")
    p.add_argument("--archive", type=Path, default=REPORT / "episodes.zip")
    p.add_argument("--out", type=Path, default=REPORT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pack:
        pack(args.pack, args.archive)
    data = read(args.archive)
    summary, contrasts = tables(data)
    write_csv(args.out / "conditions.csv", summary)
    write_csv(args.out / "contrasts.csv", contrasts)
    write_csv(args.out / "scaling.csv", boundary(data))
    (args.out / "diagnostics.json").write_text(json.dumps(diagnostics(data), indent=2) + "\n")
    print("Verified", sum(len(data[k]) for k in DOMAINS), "new trials")


if __name__ == "__main__":
    main()
