"""Additional SR publication benchmarks for the unified frozen model:
  1. Official Jackal BARN-10 static hard benchmark (strict zero-contact clearance).
  2. Official Zhou 6 mm Schema-3 orig100 (100 eps) & 3.0 -> 9.75 mm continuous micro-scale sweep.
  3. 800x scale invariance audit (3.0 mm -> 2.40 m) on the unified VFG-GRU controller.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, native
from scale_free_nav._paths import ensure_simulators_on_path, resolve_barn_root
from scale_free_nav.envs.magrobot_env import (
    eval_magrobot_orig,
    eval_magrobot_stress,
)


def _barn10_worker(job):
    from examples.run_case_barn import run_single_world
    world_idx, kind, ckpt, root, seed = job
    res = run_single_world(
        ("barn", world_idx, kind, ckpt, 64, True, root, seed, 12),
        motion_input="velocity",
        transfer=True,
    )
    return {**res, "world": world_idx, "kind": kind, "seed": seed}


def run_barn10(args):
    from examples.run_case_barn import _check_barn_root
    ensure_simulators_on_path()
    from barn_loader import _barn_world as bw
    root = str(_check_barn_root(resolve_barn_root(args.barn_root), "barn"))
    configs = [
        ("vfg_gru_s31", "vfg_full", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("vfg_gru_s47", "vfg_full", str(args.ckpt_dir / "vfg_gru_s47.pt")),
        ("vfg_gru_s83", "vfg_full", str(args.ckpt_dir / "vfg_gru_s83.pt")),
        ("vfg_analytic_s31", "vfg_analytic", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("analytic_guided", "analytic_guided", str(DEFAULT_CHECKPOINT)),
        ("cold64", "cold_mppi", str(DEFAULT_CHECKPOINT)),
        ("hybrid_v4", "flow", str(DEFAULT_CHECKPOINT)),
        ("dwa", "dwa_known", str(DEFAULT_CHECKPOINT)),
    ]
    jobs = [(w, kind, ckpt, root, 936000) for _, kind, ckpt in configs for w in bw.TEN_WORLDS]
    labels = [lbl for lbl, _, _ in configs for _ in bw.TEN_WORLDS]
    with ProcessPoolExecutor(args.workers, initializer=native.configure, initargs=("compiled",)) as pool:
        rows = list(pool.map(_barn10_worker, jobs))
    for lbl, r in zip(labels, rows):
        r["label"] = lbl
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "barn10.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for lbl, _, _ in configs:
        sub = [r for r in rows if r["label"] == lbl]
        summary[lbl] = dict(
            strict=sum(int(r["strict_arrival"]) for r in sub),
            no_contact=sum(int(r["no_contact_arrival"]) for r in sub),
            collisions=sum(int(r["collision"]) for r in sub),
            n=len(sub),
            mean_barn_score=round(float(np.mean([r["barn_score"] for r in sub])), 4),
            med_p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            s2_rate=round(float(np.mean([r["s2_trigger_rate"] for r in sub])), 3),
        )
        print(f"[BARN-10] {lbl:18s}: {summary[lbl]}")
    (args.out / "barn10_summary.json").write_text(json.dumps(summary, indent=2))


def _orig100_worker(job):
    lbl, kind, ckpt, ep_idx = job
    torch.set_num_threads(1)
    return lbl, eval_magrobot_orig(ckpt, kind=kind, episodes=1, seed_base=1000 + ep_idx, use_system2=True, mppi_samples=64)


def _stress_worker(job):
    lbl, key, kind, ckpt, scenario, ep_idx, seed_base = job
    torch.set_num_threads(1)
    return lbl, key, eval_magrobot_stress(ckpt, scenario, kind=kind, episodes=1, seed_base=seed_base + ep_idx, use_system2=True, mppi_samples=64)


def _agg_mag_eps(eps: list[dict]) -> dict:
    n = len(eps)
    return dict(
        episodes=n,
        success=sum(e["success"] for e in eps),
        collision=sum(e["collision"] for e in eps),
        timeout=sum(e["timeout"] for e in eps),
        sr=sum(e["success"] for e in eps) / max(1, n),
        cr=sum(e["collision"] for e in eps) / max(1, n),
        median_ms=round(float(np.median([e["median_ms"] for e in eps])), 2),
        s2_trigger_rate=round(float(np.mean([e.get("s2_trigger_rate", 0.0) for e in eps])), 3),
    )


def run_mag_schema(args):
    args.out.mkdir(parents=True, exist_ok=True)
    results = {"orig100": {}, "scale_sweep": {}}

    # 1. Official Schema-3 orig100 (100 episodes each, parallelized across workers!)
    orig_specs = [
        ("vfg_analytic_s31", "vfg_analytic", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("vfg_analytic_s47", "vfg_analytic", str(args.ckpt_dir / "vfg_gru_s47.pt")),
        ("vfg_analytic_s83", "vfg_analytic", str(args.ckpt_dir / "vfg_gru_s83.pt")),
        ("vfg_gru_s31", "vfg_full", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("cold64", "cold_mppi", None),
        ("dwa", "dwa_known", None),
        ("hybrid_v4", "flow", str(DEFAULT_CHECKPOINT)),
    ]
    t0 = perf_counter()
    jobs = [(lbl, kind, ckpt, ep) for lbl, kind, ckpt in orig_specs for ep in range(100)]
    by_lbl = {lbl: [] for lbl, _, _ in orig_specs}
    with ProcessPoolExecutor(args.workers, initializer=native.configure, initargs=("compiled",)) as pool:
        for lbl, r in pool.map(_orig100_worker, jobs):
            by_lbl[lbl].append(r)
    for lbl, _, _ in orig_specs:
        res = _agg_mag_eps(by_lbl[lbl])
        results["orig100"][lbl] = res
        print(f"[orig100] {lbl:18s}: SR={res['sr']*100:5.1f}% CR={res['cr']*100:4.1f}% med={res['median_ms']:.2f}ms s2={res['s2_trigger_rate']*100:.1f}%", flush=True)
    print(f"[orig100] all {len(jobs)} episodes done in {perf_counter()-t0:.1f}s", flush=True)

    # 2. Continuous 3.0 -> 9.75 mm scale sweep + vessel & maze geometry stress (50 eps each, parallel!)
    scales = (0.50, 0.75, 1.00, 1.25, 1.625)
    sw_specs = [
        ("vfg_analytic_s31", "vfg_analytic", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("vfg_gru_s31", "vfg_full", str(args.ckpt_dir / "vfg_gru_s31.pt")),
        ("cold64", "cold_mppi", None),
        ("dwa_fixed", "dwa_fixed", None),
    ]
    sc_items = [(f"{sc*6.0:.2f}mm", {"is_static": True, "robot_scale": sc, "obstacle_num": 10}, 2000) for sc in scales]
    sc_items += [(g, {"is_static": True, "env_type": g, "obstacle_num": 10}, 2500) for g in ("vessel", "maze")]
    sjobs = [
        (lbl, key, kind, ckpt, scen, ep, sb)
        for lbl, kind, ckpt in sw_specs
        for key, scen, sb in sc_items
        for ep in range(50)
    ]
    by_sw = {lbl: {k: [] for k, _, _ in sc_items} for lbl, _, _ in sw_specs}
    t1 = perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=native.configure, initargs=("compiled",)) as pool:
        for lbl, key, r in pool.map(_stress_worker, sjobs):
            by_sw[lbl][key].append(r)
    for lbl, _, _ in sw_specs:
        results["scale_sweep"][lbl] = {k: _agg_mag_eps(v) for k, v in by_sw[lbl].items()}
        print(f"[sweep]   {lbl:18s}: {[(k, round(v['sr']*100,1), round(v['cr']*100,1)) for k, v in results['scale_sweep'][lbl].items()]}", flush=True)
    print(f"[sweep] all {len(sjobs)} episodes done in {perf_counter()-t1:.1f}s", flush=True)

    (args.out / "mag_schema_summary.json").write_text(json.dumps(results, indent=2))
    print(f"Saved -> {args.out / 'mag_schema_summary.json'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("barn10", "mag_schema"), required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("runs/study/sr_unified"))
    p.add_argument("--barn-root", default="../EXACT-mppi/third_party/barn_official")
    p.add_argument("--out", type=Path, default=Path("runs/study/sr_extras"))
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.mode == "barn10":
        run_barn10(a)
    else:
        run_mag_schema(a)


if __name__ == "__main__":
    main()
