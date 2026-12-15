"""Validate complete preselected factorial runs and export portable source data.

Example: python -m examples.export_study --blocks evolution controls systems
Explicit blocks avoid accidental inclusion of pilots and interrupted work.
Only the training manifests, never proprietary/third-party datasets, are copied.
"""

import argparse
import csv
import json
import os
import shlex
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

STUDY = Path("runs/study")
REPORT = Path("reports/simulation_study")
BLOCKS = {
    "evolution": "main_nn components",
    "controls": "risk_sensors risk_controls route_budget bc_multiseed strong_baselines",
    "systems": "identification id_closed magnetic mag_baselines dynamic_audit",
    "confirmation": "confirm_turns confirm_routes",
    "sensing": "ray_checks scale_checks",
    "transfer": "mag_transfer dyna_transfer",
    "budget": "cost_t cost_r sweep_controls",
    "learning_crossing": "pairs_x",
    "learning_turns": "pairs_t pairs_r",
    "traffic": "traffic_ref traffic_bc traffic_flow",
    "traffic_stress": "traffic_ref_extra traffic_bc_extra traffic_flow_extra",
    "packets": "packets_bc packets_flow packets_ref",
    "actuation": "actuation",
    "delay": "delay_test",
    "clearance": "padding",
    "velocity": "mag_arcs",
    "dense": "dense",
    "distill": "distill_test",
    "routing": "routes_cut routes_turn",
    "frozen": "frozen_student",
    "progress": "progress_turn progress_magrobot progress_dynabarn",
    "representation_crossing": "rep_eval_x",
    "representation_turns": "rep_eval_t",
}
SKIP = {"paircheck"}  # exact replay of nn_bc_31 on another host, audited separately
TRAINING_PLANS = ("training_inputs", "paired_mix", "paired_target", "rep_a", "rep_b")
TIMING_PLANS = ("latency_full", "matched", "timing_cost", "student_time")
STRIP = ("p50_ms", "p95_ms", "total_ms")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def text_record(d):
    return (
        json.dumps(d, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()


def canonical_path(path):
    path = str(path)
    for folder in ("checkpoints/", "runs/study/"):
        if folder in path:
            return folder + path.split(folder)[-1]
    return Path(path).name


def sanitized(cfg):
    result = {
        k: v
        for k, v in cfg.items()
        if k not in ("workers", "out", "barn_root", "elapsed")
    }
    for key in ("ckpt", "data", "anchor", "root", "scores"):
        if key in result and result[key] is not None:
            result[key] = canonical_path(result[key])
    if b"/home/" in text_record(result):
        raise ValueError("Private path in manifest")
    return result


def planned(root, tag):
    path = root / "plans" / f"{tag}.sh"
    names = []
    for line in path.read_text().splitlines():
        if not line.startswith("python "):
            continue
        args = shlex.split(line)
        if "--out" not in args:
            raise ValueError("Expected explicit destination")
        name = Path(args[args.index("--out") + 1]).name
        if name not in SKIP:
            names.append(name)
    if not names:
        raise ValueError("Empty plan " + tag)
    return names


def expected_grid(name, cfg):
    """Construct the expected trial keys from the protocol, independent of rows."""
    seeds = range(cfg["start"], cfg["start"] + cfg["n"])
    if "input_delays" in cfg:
        return (
            "seed",
            "course",
            "split",
            "drift",
            "input_delay",
            "estimator",
        ), product(
            seeds,
            cfg["courses"],
            cfg["splits"],
            cfg["drifts"],
            cfg["input_delays"],
            cfg["estimators"],
        )
    if name == "id_probe":
        return ("seed", "profile", "delay", "noise"), product(
            seeds, ("steady", "pulse", "change"), (0, 1, 2), (0.012, 0.035)
        )
    if "lengths" in cfg:
        return ("seed", "course", "length_m", "setting"), product(
            seeds, cfg["courses"], cfg["lengths"], cfg["settings"]
        )
    if "worlds" in cfg:
        return ("seed", "world", "policy", "sensor"), product(
            seeds, cfg["worlds"], cfg["policies"], cfg["sensors"]
        )
    if "profiles" in cfg and "delays" in cfg:
        splits = (
            "large_fast_weak_brake_long_lag",
            "slender_low_turn",
            "small_fast_long_lag",
        )
        return ("seed", "course", "split", "profile", "policy", "delay", "guard"), (
            (s, c, k, p, pol, d, g)
            for s, c, k in product(seeds, cfg["courses"], splits)
            for p, pol, d, g in product(
                ["steady"] if c == "gate_empty" else cfg["profiles"],
                cfg["policies"],
                cfg["delays"],
                cfg["guards"],
            )
        )
    if "splits" in cfg:
        return (
            "seed",
            "course",
            "split",
            "drift",
            "sensor",
            "policy",
            "estimator",
            "guard",
        ), product(
            seeds,
            cfg["courses"],
            cfg["splits"],
            cfg["drifts"],
            cfg["sensors"],
            cfg["policies"],
            cfg["estimators"],
            cfg["guards"],
        )
    if cfg.get("matched_screen"):
        return ("seed", "course", "policy", "sensor"), product(
            seeds, cfg["courses"], cfg["policies"], cfg["sensors"]
        )
    raise ValueError("Unknown run type " + name)


def validate(name, cfg, rows, worlds):
    if name.startswith(
        (
            "frozen_dynabarn_",
            "frozen_magrobot_",
            "progress_dynabarn_",
            "progress_magrobot_",
        )
    ) and not cfg.get("transfer"):
        raise ValueError("Unexpected branch of the native transfer experiment")
    keys, grid = expected_grid(name, cfg)
    expected = set(grid)
    if cfg["count"] != len(expected) or len(rows) != len(expected) or not rows:
        raise ValueError(
            f"Wrong sample count {name}: {cfg['count']} / {len(rows)} / {len(expected)}"
        )
    for r in rows:
        key = tuple(r[k] for k in keys)
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected round: {name} {key}")
        expected.remove(key)
        if "input_delays" in cfg:
            if (
                r["sensor"] != "exact_tracked"
                or r["guard"] != "none"
                or r["policy"] != "s1_gate"
                or r["planner_seed"] != r["seed"] + 5700000
            ):
                raise ValueError("Unexpected actuation setting")
        elif "splits" in cfg:
            for k in (
                "samples",
                "iterations",
                "forward",
                "noise",
                "delay",
                "mask",
                "sweep",
                "padding",
            ):
                default = "none" if k == "mask" else None
                if r.get(k, default) != cfg.get(k, default):
                    raise ValueError(f"Mismatch: {name} {key} {k}")
            salt = cfg.get("planner_salt")
            val = (
                None
                if salt is None
                else int(np.random.SeedSequence([r["seed"], salt]).generate_state(1)[0])
            )
            if r.get("planner_seed") != val:
                raise ValueError(f"Planner seed mismatch {name}")
        sensors = {
            "clean": "exact_predicted",
            "loss": "exact_loss",
            "noise": "exact_jitter",
            "both": "exact_repaired",
        }
        if "risk_q" in cfg and (
            r["risk_q"] != cfg["risk_q"]
            or r["sensor"]
            != sensors.get(
                cfg.get("packet_mode"),
                "exact_repaired" if r["delay"] else "exact_tracked",
            )
            or r.get("sweep") != cfg.get("sweep")
        ):
            raise ValueError("Changed risk settings")
        if "outcome" in r:
            if (
                r["outcome"] not in ("success", "collision", "timeout")
                or r["steps"] < 1
                or not 0 <= r["s2_steps"] <= r["steps"]
            ):
                raise ValueError(f"Invalid episode {name} {key}")
            if "swept_lo_L" in r and not (
                0 <= r["swept_lo_L"] <= r["swept_hi_L"] <= r["min_gap_L"] + 1e-7
            ):
                raise ValueError(f"Invalid geometry bound {name} {key}")
        if (
            "world" in r
            and sum(int(r[k]) for k in ("collision", "timeout", "no_contact_arrival"))
            != 1
        ):
            raise ValueError(f"Inconsistent world outcome {name} {key}")
        if "course" in r:
            base = (
                r["seed"],
                r["course"],
                r.get("split"),
                r.get("length_m"),
                r.get("setting"),
            )
            # Initially identical layouts for every control, including negative
            # controls. The exogenous motion hash also depends on the profile.
            for k in ("capability", "scene_hash", "traffic_hash"):
                if k in r:
                    idx = (*base, k, r.get("profile") if k == "traffic_hash" else None)
                    if worlds.setdefault(idx, r[k]) != r[k]:
                        raise ValueError(f"Unmatched {k} in {name} at {key}")
    if expected:
        raise ValueError(f"Incomplete protocol {name}")


def read_run(root, name, worlds):
    d = root / name
    cfg = json.loads((d / "config.json").read_text())
    raw = (d / "episodes.jsonl").read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete last record")
    rows = [json.loads(line) for line in raw.splitlines()]
    if "sha256" in cfg and digest(canonical_path(cfg["ckpt"])) != cfg["sha256"]:
        raise ValueError(f"Changed checkpoint {name}")
    if (
        "scores_sha256" in cfg
        and digest(root / "traffic_cal/episodes.jsonl") != cfg["scores_sha256"]
    ):
        raise ValueError(f"Calibration hash mismatch: {name}")
    validate(name, cfg, rows, worlds)
    return sanitized(cfg), rows, sha256(raw).hexdigest()


def copy_plan(root, output, tag):
    source = root / "plans" / f"{tag}.sh"
    code = source.read_text()
    if any(secret in code for secret in ("/home/", "@10.", "@192.", "ssh ")):
        raise ValueError("Remove private paths and hosts from " + tag)
    (output / source.name).write_text(code)


def export_block(root, out, tag, worlds, plan_dir, seen):
    archive = tag + ".zip"
    entries = []
    with ZipFile(out / archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for plan in BLOCKS[tag].split():
            copy_plan(root, plan_dir, plan)
            for run in planned(root, plan):
                if run in seen:
                    raise ValueError("Duplicate run " + run)
                seen.add(run)
                cfg, rows, raw_sha = read_run(root, run, worlds)
                for row in rows:
                    for key in STRIP:
                        row.pop(key, None)
                lines = text_record(cfg) + b"".join(map(text_record, rows))
                item = ZipInfo(run + ".jsonl", date_time=(2026, 12, 12, 0, 0, 0))
                zf.writestr(item, lines, compress_type=ZIP_DEFLATED, compresslevel=6)
                entries.append(
                    dict(
                        run=run,
                        archive=archive,
                        plan=plan,
                        rows=len(rows),
                        start=cfg["start"],
                        seeds=cfg["n"],
                        worlds=len(cfg.get("worlds", [])),
                        backend=cfg.get("backend") or "reference",
                        scene_hash=int("scene_hash" in rows[0]),
                        checkpoint_sha256=cfg.get("sha256", ""),
                        original_sha256=raw_sha,
                        portable_sha256=sha256(lines).hexdigest(),
                    )
                )
    print(
        f"{tag}   {len(entries)} runs   {sum(r['rows'] for r in entries)} trials",
        flush=True,
    )
    return entries


def students(root, out, data):
    from examples.collect_turns import subsets

    source = root / "turn_teacher"
    demos = json.loads((source / "demos.json").read_text())
    rows = demos["rows"]
    selected = demos["selection"]
    if (
        len(rows) != 768
        or len(set((r["seed"], r["course"], r["split"]) for r in rows)) != 768
        or set(r["course"] for r in rows) != {"gate_bend", "gate_slalom"}
        or set(r["seed"] for r in rows) != set(range(635000, 635128))
        or subsets(rows) != selected
    ):
        raise ValueError("Check teacher trials and filtering")
    if any(
        r["policy"] != "s1_gate"
        or not r["forward"]
        or r["padding"] != 0.05
        or r["sensor"] != "exact_tracked"
        for r in rows
    ):
        raise ValueError("Unexpected teacher")
    if demos["params"]["sha256"] != digest("checkpoints/flow_meta_v4_s4.pt"):
        raise ValueError("Unexpected teacher weights")
    hashes = {}
    for label, ids in selected.items():
        h = sha256()
        for i in ids:
            raw = (source / label / f"batch_{i:04d}.npz").read_bytes()
            if sha256(raw).hexdigest() != rows[i]["archive"]:
                raise ValueError("Teacher episode changed")
            h.update(raw)
        hashes[label] = h.hexdigest()
    anchor = digest(root / "anchor.npz")
    for seed in (31, 47, 83):
        starts = set()
        for label in ("strict", "matched", "all", "flow"):
            f = root / ("student_" + label) / f"s{seed}.json"
            cfg = json.loads(f.read_text())
            key = "strict" if label == "flow" else label
            if (
                cfg["hashes"]["data"] != hashes[key]
                or cfg["hashes"]["anchor"] != anchor
                or cfg["hashes"]["initial"] != demos["params"]["sha256"]
                or cfg["checkpoint_sha256"] != digest(f.with_suffix(".pt"))
                or cfg["seed"] != seed
                or cfg["head"] != ("flow" if label == "flow" else "bc")
                or cfg["batch"] != 384
                or cfg["steps"] != 2400
                or cfg["replay_per_batch"] != 192
            ):
                raise ValueError(f"Student provenance {f}")
            if label != "flow":
                starts.add(cfg["hashes"]["init_state"])
            data[str(f.relative_to(root))] = sanitized(cfg)
        if len(starts) != 1:
            raise ValueError("Student starts are not paired")
    (out / "demonstrations.json").write_bytes(text_record(demos))
    idx = selected["strict"][0]
    with np.load(source / "strict" / f"batch_{idx:04d}.npz") as batch:
        frames = [
            dict(
                step=t,
                action=batch["act"][t, 0].tolist(),
                braking=batch["sp"][t, 2, 5:].tolist(),
            )
            for t in (0, 10, 20)
            if t < len(batch["act"])
        ]
    excerpt = dict(
        episode=idx,
        seed=rows[idx]["seed"],
        course=rows[idx]["course"],
        archive=rows[idx]["archive"],
        frames=frames,
    )
    (out / "braking_grid.json").write_bytes(text_record(excerpt))


def routed_students(root, data, hashes):
    from examples.train_routing import ROUTES, SEEDS

    h = sha256()
    for file in sorted((root / "turn_teacher/strict").glob("batch_*.npz")):
        h.update(file.read_bytes())
    for seed in SEEDS:
        paired = set()
        for route in ROUTES:
            f = root / "route13" / f"{route}_s{seed}.json"
            cfg = json.loads(f.read_text())
            if (
                cfg["checkpoint_sha256"] != digest(f.with_suffix(".pt"))
                or cfg["route"] != route
                or cfg["seed"] != seed
                or cfg["steps"] != 2400
                or cfg["batch"] != 384
                or cfg["lr"] != 0.0004
                or cfg["hashes"]["turns"] != h.hexdigest()
                or any(cfg["hashes"][k] != v for k, v in hashes.items())
            ):
                raise ValueError(f"Unmatched field students {f}")
            paired.add(
                (
                    cfg["hashes"]["init_state"],
                    cfg["hashes"]["schedule"],
                    cfg["parameters"],
                )
            )
            data[str(f.relative_to(root))] = sanitized(cfg)
        if len(paired) != 1:
            raise ValueError("Routing schedules or initializations differ")


def training(root, out, include_students=False, include_routes=False):
    data = {}
    pairs = defaultdict(dict)
    hashes = {}
    for dist in ("mix", "target"):
        h = sha256()
        for p in sorted((root / dist).glob("batch_*.npz")):
            h.update(p.read_bytes())
        hashes[dist] = h.hexdigest()
    anchor = digest(root / "anchor.npz")
    for pattern in ("ft_*/s*.json", "pair_*_*/s*.json", "representation/*_s*.json"):
        for f in sorted(root.glob(pattern)):
            cfg = json.loads(f.read_text())
            if cfg["checkpoint_sha256"] != digest(f.with_suffix(".pt")):
                raise ValueError("Changed training result " + str(f))
            if "data" in cfg:
                if (
                    cfg["hashes"]["data"] != hashes[Path(cfg["data"]).name]
                    or cfg["hashes"]["anchor"] != anchor
                ):
                    raise ValueError(f"Training source mismatch {f}")
                if cfg["hashes"]["initial"] != digest(canonical_path(cfg["ckpt"])):
                    raise ValueError("Changed initialization")
            else:
                if any(cfg["hashes"][k] != v for k, v in hashes.items()):
                    raise ValueError(f"Training source mismatch {f}")
            if cfg.get("paired"):
                pairs[Path(cfg["data"]).name, cfg["seed"]][cfg["head"]] = cfg
            data[str(f.relative_to(root))] = sanitized(cfg)
    for k, group in pairs.items():
        if set(group) != {"bc", "direct", "flow"}:
            raise ValueError(f"Incomplete heads: {k}")
        for key in ("encoder", "schedule", "initial", "anchor", "data"):
            if len({d["hashes"][key] for d in group.values()}) != 1:
                raise ValueError(f"Unmatched {key}: {k}")
        if (
            group["direct"]["hashes"]["init_state"]
            != group["flow"]["hashes"]["init_state"]
        ):
            raise ValueError(f"Unmatched initialization {k}")
    if (
        len(pairs) != 6
        or sum(k.startswith("representation/") for k in data) != 69
        or len(data) != 117
    ):
        raise ValueError("Incomplete training campaign")
    if include_students:
        students(root, out, data)
    if include_routes:
        routed_students(root, data, hashes)
    (out / "training.json").write_text(json.dumps(data, indent=2, sort_keys=True))
    return len(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=STUDY)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--blocks", nargs="+", choices=tuple(BLOCKS), default=list(BLOCKS))
    args = p.parse_args()
    out = args.report / "source_data"
    plans = args.report / "reproduction"
    out.mkdir(parents=True, exist_ok=True)
    plans.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.report) as folder:
        stage = Path(folder)
        worlds, manifest, seen = {}, [], set()
        for block in args.blocks:
            manifest.extend(export_block(args.root, stage, block, worlds, plans, seen))
        # Independent double-run integrity check, counted only once.
        if "controls" in args.blocks:
            ref = read_run(args.root, "nn_bc_31", worlds)[1]
            replay = read_run(args.root, "paircheck", worlds)[1]
            replay_keys = (
                "seed",
                "course",
                "split",
                "sensor",
                "policy",
                "outcome",
                "steps",
            )
            if any(
                any(a[k] != b[k] for k in replay_keys)
                for a, b in zip(ref, replay, strict=True)
            ):
                raise ValueError("Cross-machine replay differs")
        if "traffic" in args.blocks:
            for file in ("episodes.jsonl", "config.json"):
                raw = (args.root / "traffic_cal" / file).read_bytes()
                if file == "config.json":
                    raw = text_record(sanitized(json.loads(raw)))
                (stage / ("calibration_" + file)).write_bytes(raw)
        for tag in (*TRAINING_PLANS, *TIMING_PLANS):
            copy_plan(args.root, plans, tag)
        if "distill" in args.blocks:
            copy_plan(args.root, plans, "distill_train")
        routes = bool(set(args.blocks) & {"routing", "frozen", "progress"})
        if routes:
            copy_plan(args.root, plans, "routes_train")
        count = training(args.root, stage, "distill" in args.blocks or routes, routes)
        with (stage / "manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(manifest[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(manifest)
        # Publish only after all included campaigns pass validation.
        for path in stage.iterdir():
            os.replace(path, out / path.name)
    print(
        "Total",
        len(manifest),
        "runs,",
        sum(r["rows"] for r in manifest),
        "trials,",
        count,
        "training records",
    )


if __name__ == "__main__":
    main()
