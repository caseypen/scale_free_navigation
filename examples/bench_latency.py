"""Clean Uncontended Single-Core CPU Latency Benchmark (`torch.set_num_threads(1)`).

Measures per-step control latency across:
  1. IR-SIM Macro Agile Rover (0.60 m)
  2. Zhou 6.0 mm Magnetic Microrobot (`orig100`)
  3. Optional Official Jackal DynaBARN (when `--barn-root` or `BARN_ROOT` is provided)

Usage:
  python examples/bench_latency.py --episodes 3
  python examples/bench_latency.py --episodes 5 --barn-root /path/to/barn_official
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

from scale_free_nav import DEFAULT_CHECKPOINT, DCSVFFlowPolicy, resolve_barn_root
from scale_free_nav.envs.irsim_env import (
    ALL_8_COURSES,
    CapabilityEnv,
    act_irsim,
    make_irsim_controller,
)
from scale_free_nav.envs.magrobot_env import FlowMicroController, make_magrobot_schema_env


def _stats(times_ms: list[float], extra: dict | None = None) -> dict:
    a = np.asarray(times_ms, dtype=float)
    d = {
        "n_steps": int(len(a)),
        "p50_ms": round(float(np.median(a)), 2),
        "mean_ms": round(float(np.mean(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "hz_p50": round(1000.0 / max(1e-6, float(np.median(a))), 1),
    }
    if extra:
        d.update(extra)
    return d


def bench_network_only(ckpt_path: Path) -> dict:
    pol = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
    field = np.zeros((4, 11, 11), dtype=np.float32)
    aux = np.zeros(15, dtype=np.float32)
    polar = np.zeros((4, pol.polar_bins), dtype=np.float32) if pol.use_far_polar else None
    for _ in range(10):
        pol.sample_chunks(field, aux, obs_polar=polar, n_samples=1, n_ode_steps=4)
    t1, t16 = [], []
    for _ in range(80):
        t0 = perf_counter()
        pol.sample_chunks(field, aux, obs_polar=polar, n_samples=1, n_ode_steps=4)
        t1.append((perf_counter() - t0) * 1e3)
    for _ in range(80):
        t0 = perf_counter()
        pol.sample_chunks(field, aux, obs_polar=polar, n_samples=16, n_ode_steps=4)
        t16.append((perf_counter() - t0) * 1e3)
    out = {"params": sum(p.numel() for p in pol.parameters()), "K1": _stats(t1), "K16": _stats(t16)}
    print(f"[Net 1-Core CPU] params={out['params']:,} | K=1 p50={out['K1']['p50_ms']:.2f}ms | K=16 p50={out['K16']['p50_ms']:.2f}ms", flush=True)
    return out


def bench_irsim(ckpt_path: Path, episodes_per_course: int) -> dict:
    out = {}
    env = CapabilityEnv("v2", seed=4, course="open", backup_model="full", terminal_hold=0.5)
    courses = ALL_8_COURSES[:4]
    try:
        for tag, kind, use_s2 in [
            ("v4_pure_s1", "flow", False),
            ("v4_s1s2_n64", "flow", True),
            ("cold_mppi_n64", "cold_mppi", True),
            ("dwa_known", "dwa_known", False),
        ]:
            ctrl = make_irsim_controller(kind, ckpt_path if kind == "flow" else None, mppi_samples=64, use_system2=use_s2)
            times = []
            for c in courses:
                for ep in range(episodes_per_course):
                    obs, _ = env.reset(seed=20000 + ep, options={"split": "large_fast_weak_brake_long_lag", "course": c})
                    prev_seq = [None]
                    if hasattr(ctrl, "reset"):
                        ctrl.reset()
                    while True:
                        inner = env._episode
                        t0 = perf_counter()
                        u = act_irsim(kind, ctrl, obs, inner, env.capability.aspect, prev_seq)
                        times.append((perf_counter() - t0) * 1e3)
                        obs, _, term, trunc, _ = env.step(u)
                        if term or trunc:
                            break
            extra = {"s2_rate": round(ctrl.s2_triggers / max(1, ctrl.total_steps), 4)} if kind == "flow" else {}
            out[tag] = _stats(times, extra)
            print(f"[IR-SIM  {tag:15s}] {out[tag]}", flush=True)
    finally:
        env.close()
    return out


def bench_magrobot(ckpt_path: Path, episodes: int) -> dict:
    out = {}
    env, base = make_magrobot_schema_env()
    try:
        for tag, kind, use_s2 in [
            ("v4_pure_s1", "flow", False),
            ("v4_s1s2_n64", "flow", True),
            ("cold_mppi_n64", "cold_mppi", True),
            ("dwa_known", "dwa_known", False),
        ]:
            ctrl = FlowMicroController(ckpt_path if kind == "flow" else None, kind=kind, use_system2=use_s2, mppi_samples=64)
            times = []
            for ep in range(episodes):
                obs, _ = env.reset(seed=1000 + ep)
                ctrl.reset()
                while True:
                    t0 = perf_counter()
                    act = ctrl.predict(obs, base)
                    times.append((perf_counter() - t0) * 1e3)
                    obs, _, term, trunc, _ = env.step(act)
                    if term or trunc:
                        break
            extra = {"s2_rate": round(ctrl.ctrl.s2_triggers / max(1, ctrl.ctrl.total_steps), 4)} if ctrl.ctrl is not None else {}
            out[tag] = _stats(times, extra)
            print(f"[Micro   {tag:15s}] {out[tag]}", flush=True)
    finally:
        env.close()
    return out


def main():
    parser = argparse.ArgumentParser(description="Clean 1-Core CPU Latency Benchmark")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--barn-root", type=str, default=None, help="Optional BARN root for Jackal timing")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    res = {
        "network": bench_network_only(args.ckpt),
        "irsim": bench_irsim(args.ckpt, episodes_per_course=max(1, args.episodes)),
        "magrobot": bench_magrobot(args.ckpt, episodes=max(2, args.episodes)),
    }
    barn_root = resolve_barn_root(args.barn_root)
    if barn_root is not None and (barn_root / "jackal_helper" / "worlds" / "DynaBARN").is_dir():
        import run_case_barn as rcb
        j_out = {}
        for tag, kind, use_s2, h in [
            ("v4_pure_s1", "flow", False, 12),
            ("v4_s1s2_h12", "flow", True, 12),
            ("cold_mppi_h12", "cold_mppi", True, 12),
            ("dwa_known", "dwa_known", False, 12),
        ]:
            rows = [
                rcb.run_single_world(("dynabarn", w, kind, str(args.ckpt) if kind == "flow" else None, 64, use_s2, str(barn_root), 202, h))
                for w in range(min(5, args.episodes + 1))
            ]
            j_out[tag] = {
                "p50_ms": round(float(np.median([r["p50_ms"] for r in rows])), 2),
                "s2_rate": round(float(np.mean([r["s2_trigger_rate"] for r in rows])), 4),
            }
            print(f"[Jackal  {tag:15s}] {j_out[tag]}", flush=True)
        res["jackal"] = j_out

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved latency benchmark -> {args.output}")


if __name__ == "__main__":
    main()
