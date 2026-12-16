"""Independent crossing challenge and matched, retrained field-channel controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from examples.study_motion_transfer import DEFAULT_RUN, HOLDOUTS, IR_COURSES, SEEDS, layouts, run_one
from examples.study_sim2real_scaling import _init_pol, _scaling_worker
from scale_free_nav import native, resolve_barn_root
from scale_free_nav.study.ledger import ordered_log

PLATFORMS = ("scout_macro", "magrobot_micro")
MASKS = {"full": None, "drop1": 1, "drop2": 2}
POLICIES = ("vfg_s1_only", "vfg_analytic")
SCALING = "crossing"
CONTROL_SUITES = ("irsim_channels", "magrobot_channels", "replication", "extension",
                  "dynabarn_channels", "timing", "timing_cap")


def crossing_grid():
    return [
        dict(platform=platform, ep=i, seed=984000 + 1000 * j + i, jitter=jitter)
        for (j, platform), i, jitter in product(enumerate(PLATFORMS), range(400), (0.0, 1.2))
    ]


def crossing(case):
    job = case["platform"], case["ep"], case["seed"]
    return dict(**_scaling_worker(job, independent_distance=True, phase_jitter=case["jitter"]),
                jitter=case["jitter"])


def channel_grid(suite):
    if suite == "timing_cap":
        return [dict(case, guard="startup_cap") for case in channel_grid("timing") if case["profile"]]
    if suite == "timing":
        # Compare a simple early slowdown on the original schedule and
        # separately change the mover's schedule without imposing a cap.
        return [
            dict(**case, profile=profile, guard="none" if profile else "startup_cap")
            for case in channel_grid("replication") if case["sensor"] == "exact_visible"
            for profile in ("", "rush", "pause")
        ]
    if suite == "dynabarn_channels":
        return [
            dict(suite="dynabarn", **layout, sensor=sensor, policy="vfg_analytic",
                 training_seed=s, variant=v)
            for layout, sensor, s, v in product(layouts("dynabarn"), ("velocity", "positions"),
                                                SEEDS, ("full", "drop2"))
        ]
    if suite in ("replication", "extension"):
        # New layouts after observing the visible-hit reversal in the first batch.
        arms = [("vfg_analytic", s, v) for s, v in product(SEEDS, ("full", "drop2"))]
        arms.extend((p, None, "baseline") for p in ("analytic_guided", "cold_guided"))
        if suite == "replication":
            scenarios = product(IR_COURSES[:3], HOLDOUTS, ("exact_tracked", "exact_disc_hit", "exact_visible"))
        else:
            scenarios = list(product(IR_COURSES, HOLDOUTS, ("exact_ray_pos",)))
            scenarios.extend(product(("fast_cut_in",), HOLDOUTS, ("exact_visible", "exact_tracked")))
        return [
            dict(suite="irsim", seed=i, course=c, split=sp, sensor=sensor,
                 policy=p, training_seed=s, variant=v)
            for i, (c, sp, sensor), (p, s, v) in product(range(987000, 987024), scenarios, arms)
        ]
    domain = suite.removesuffix("_channels")
    sensor = {"irsim": "exact_visible", "magrobot": "scan_arc"}[domain]
    return [
        dict(suite=domain, **layout, sensor=sensor, policy=policy, training_seed=seed, variant=variant)
        for layout, policy, seed, variant in product(layouts(domain), POLICIES, SEEDS, MASKS)
        if layout["course"] not in ("fast_cut_in", "lag", "dynamic")
    ]


def weights(directory):
    files, digests = {}, {}
    common = None
    for variant, seed in product(MASKS, SEEDS):
        part = "" if variant == "full" else "_" + variant
        path = directory / f"backbone_field{part}_s{seed}.pt"
        meta = json.loads(path.with_suffix(".json").read_text())
        digest = sha256(path.read_bytes()).hexdigest()
        if (meta["checkpoint_sha256"] != digest or meta["drop_channel"] != MASKS[variant]
                or meta["seed"] != seed or meta["route"] != "field"):
            raise ValueError(f"Invalid training metadata for {path}")
        spec = {key: meta[key] for key in
                ("steps", "lr", "batch", "hashes", "domain_frames", "domain_weights")}
        if common is not None and common != spec:
            raise ValueError("Training pools or optimization budgets differ")
        common = spec
        files[variant, seed] = str(path)
        digests[path.name] = digest
    return files, digests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=(SCALING, *CONTROL_SUITES), required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=DEFAULT_RUN)
    p.add_argument("--ckpt", type=Path, default=Path("runs/study/sr_unified/vfg_gru_s31.pt"))
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    native.configure("compiled")
    if a.suite == SCALING:
        grid = crossing_grid()
        digests = {a.ckpt.name: sha256(a.ckpt.read_bytes()).hexdigest()}
        task, init, initargs = crossing, _init_pol, (str(a.ckpt),)
        jobs = grid
    else:
        grid = channel_grid(a.suite)
        root = resolve_barn_root(None) if a.suite == "dynabarn_channels" else None
        if a.suite == "dynabarn_channels" and root is None:
            p.error("Set BARN_ROOT for DynaBARN")
        files, digests = weights(a.out / "weights")
        task, init, initargs = run_one, native.configure, ("compiled",)
        jobs = [(c, "" if c["variant"] == "baseline" else files[c["variant"], c["training_seed"]], root)
                for c in grid]
    cfg = dict(suite=a.suite, protocol=1, count=len(grid), sha256=digests,
               torch=torch.__version__, backend="compiled", workers=a.workers)
    start = monotonic()
    with ordered_log(a.out / a.suite, cfg, grid, a.resume) as (offset, append):
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=initargs) as pool:
            for n, result in enumerate(pool.map(task, jobs[offset:]), offset + 1):
                append(result)
                if n % 100 == 0 or n == len(grid):
                    print(f"{a.suite} {n}/{len(grid)} {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
