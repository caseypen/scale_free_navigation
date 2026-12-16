"""Locked-seed head-to-head benchmark comparing Zhou's original covering-circle STTRL-DVO
(zero CBF / zero shield) against Cold MPPI, PID-DVO, and Scale-Free DCSVF-VFG (0-shot or FT).

Verifies exact `scene_hash` equality across every controller on every (scenario, seed) pair,
and uses strictly local perception for all methods (no oracle obstacle velocities).

Suites:
  - schema3: Official Schema-3 static test set (`OriginalComparisonEnv(disable_shield=True)`,
             locked seeds 20000-20099, 100 episodes) matching `v84_original_study`.
  - stress:  9 Zhou generalization & dynamic stress scenarios (`MagRobotNavigationSimEnv`,
             locked seeds 930000-930063, 64 episodes each, 576 total):
             static, dynamic, dynamic_goal, delay02_dyn, large_dyn (9mm),
             scale_9.75mm, square, vessel, maze.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

import gymnasium as gym
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import native
from scale_free_nav._paths import MAG_CONFIG_BASE, MAG_CONFIG_ORIG, ensure_simulators_on_path
from scale_free_nav.envs.magrobot_env import FlowMicroController, make_magrobot_stress_env

ensure_simulators_on_path()

from mag_robot_nav.envs.config import EnvType, ObstacleShape  # noqa: E402
from mag_robot_nav.envs.utils import load_config  # noqa: E402
from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv  # noqa: E402


ZHOU_REPO = Path.home() / "MagRobotNavGym"
ZHOU_PPO1_CKPT = (
    ZHOU_REPO / "archive" / "experiments" / "checkpoint" / "STTRL_DVO" / "PPO_1" / "ppo_multi_3000000_steps.zip"
)
ZHOU_ORIG_STUDY = ZHOU_REPO / "runs" / "v84_original_study_20261023" / "original_sttrl"
SR_UNIFIED_DIR = REPO_ROOT / "runs" / "study" / "sr_unified"

STRESS_SUITE: dict[str, dict] = {
    "static": dict(is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none"),
    "dynamic": dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc"),
    "dynamic_goal": dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True, vel_mode="scan_arc"),
    "delay02_dyn": dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False, vel_mode="scan_arc"),
    "large_dyn": dict(is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="scan_arc"),
    "scale_9.75mm": dict(is_static=True, obstacle_num=10, robot_scale=1.625, delay=0.0, env_type="circle", dynamic_goal=False, vel_mode="none"),
    "square": dict(is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="square", dynamic_goal=False, vel_mode="none"),
    "vessel": dict(is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel", dynamic_goal=False, vel_mode="none"),
    "maze": dict(is_static=True, obstacle_num=0, robot_scale=1.0, delay=0.0, env_type="maze", dynamic_goal=False, vel_mode="none"),
}

STATIC_STRESS_KEYS = ("static", "scale_9.75mm", "square", "vessel", "maze")
DYNAMIC_STRESS_KEYS = ("dynamic", "dynamic_goal", "delay02_dyn", "large_dyn")


# Worker-local cache so each process loads each STTRL/DCSVF checkpoint only once!
_CTRL_CACHE: dict[tuple, object] = {}


def _load_zhou_ppo(ckpt_path: str):
    if str(ZHOU_REPO) not in sys.path:
        sys.path.append(str(ZHOU_REPO))
    from stable_baselines3 import PPO
    from scripts.train import CustomActorCriticPolicy, PassThroughExtractor

    base_cfg = load_config(str(MAG_CONFIG_BASE))
    return PPO.load(
        ckpt_path,
        device="cpu",
        custom_objects={
            "policy_class": CustomActorCriticPolicy,
            "features_extractor_class": PassThroughExtractor,
            "policy_kwargs": {"config": base_cfg},
        },
    )


class _ZhouSTTRLWrapper:
    def __init__(self, ckpt_path: str):
        self.model = _load_zhou_ppo(ckpt_path)

    def reset(self) -> None:
        pass

    def predict(self, obs, _env):
        act, _ = self.model.predict(obs, deterministic=True)
        return act


class _ZhouPIDDVOWrapper:
    def __init__(self):
        if str(ZHOU_REPO) not in sys.path:
            sys.path.append(str(ZHOU_REPO))
        from scripts.test import PIDGuidanceController

        self.ctrl = PIDGuidanceController()

    def reset(self) -> None:
        self.ctrl.reset()

    def predict(self, obs, env):
        return self.ctrl.predict(obs, env)


def _get_controller(kind: str, ckpt_path: str | None, vel_mode: str, transfer: bool, seed: int):
    # Cache heavy neural models across episodes inside the same worker process.
    if kind == "sttrl":
        key = ("sttrl", ckpt_path)
        if key not in _CTRL_CACHE:
            _CTRL_CACHE[key] = _ZhouSTTRLWrapper(ckpt_path)
        return _CTRL_CACHE[key]
    if kind == "pid_dvo":
        key = ("pid_dvo",)
        if key not in _CTRL_CACHE:
            _CTRL_CACHE[key] = _ZhouPIDDVOWrapper()
        return _CTRL_CACHE[key]
    return FlowMicroController(
        ckpt_path,
        kind=kind,
        vel_mode=vel_mode,
        use_system2=(kind != "vfg_s1_only"),
        mppi_samples=64,
        mppi_iters=2,
        seed=seed,
        matched_screen=True,
        transfer=transfer,
    )


def _scene_hash_from_env(env) -> str:
    layout = [env.robot.x, env.robot.y, env.robot.yaw, env.goal.x, env.goal.y]
    for b in env.obstacles:
        layout.extend([b.x, b.y, b.yaw, b.radius, getattr(b, "vx", 0.0), getattr(b, "vy", 0.0)])
    return sha256(np.asarray(layout, dtype="<f8").tobytes()).hexdigest()


def _init_worker(backend: str):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure(backend)


def _eval_batch_worker(job: dict) -> list[dict]:
    """Evaluate one (method_id, suite, scenario, seed_chunk) inside a worker process."""
    method_id = job["method_id"]
    group = job["group"]
    kind = job["kind"]
    ckpt = job["ckpt"]
    suite = job["suite"]
    scenario_name = job["scenario"]
    seeds = job["seeds"]
    transfer = job["transfer"]

    rows = []
    if suite == "schema3":
        cfg = load_config(MAG_CONFIG_ORIG)
        cfg["env"]["cv_show"] = False
        cfg["env"]["verbose"] = False
        base = OriginalComparisonEnv(cfg, disable_shield=True)
        env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
        vel_mode = "none"
    else:
        sc = job["spec"] if "spec" in job else STRESS_SUITE[scenario_name]
        base = make_magrobot_stress_env(
            is_static=sc["is_static"],
            obstacle_num=sc["obstacle_num"],
            robot_scale=sc["robot_scale"],
            delay=sc["delay"],
            env_type=sc["env_type"],
            dynamic_goal=sc["dynamic_goal"],
        )
        env = base
        vel_mode = sc["vel_mode"]

    try:
        for s in seeds:
            ctrl = _get_controller(kind, ckpt, vel_mode=vel_mode, transfer=transfer, seed=s)
            ctrl.reset()
            np.random.seed(s)
            random.seed(s)
            if suite == "schema3":
                obs, reset_info = env.reset(seed=s)
                scene_h = reset_info["scene_sha256"]
            else:
                obs, _ = env.reset(seed=s, obstacle_num=base.obstacle_num, dynamic_goal=base.dynamic_goal)
                scene_h = _scene_hash_from_env(base)

            ep_coll = False
            ep_breach = False
            ep_overlap = False
            min_gap_mm = float("inf")
            ms = []
            steps = 0
            outcome = "timeout"
            for _ in range(base.max_episode_steps):
                t0 = perf_counter()
                act = ctrl.predict(obs, base)
                ms.append((perf_counter() - t0) * 1e3)
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                min_gap_mm = min(min_gap_mm, float(np.min(base.laser_data - base.rectangle_robot_scan)))
                if suite == "schema3":
                    ep_coll |= bool(info.get("collision", False))
                    ep_breach |= bool(info.get("exact_clearance_breach", False))
                    ep_overlap |= bool(info.get("contact_or_overlap", False))
                if term or trunc:
                    if suite == "schema3":
                        if info.get("is_success", False):
                            outcome = "success"
                        elif ep_coll:
                            outcome = "collision"
                        else:
                            outcome = "timeout"
                    else:
                        if trunc:
                            outcome = "collision"
                        elif info.get("is_success", False):
                            outcome = "success"
                        else:
                            outcome = "timeout"
                    break

            s2_steps = 0
            if isinstance(ctrl, FlowMicroController):
                if ctrl.ctrl is not None:
                    s2_steps = int(ctrl.ctrl.s2_triggers)
                elif kind == "cold_mppi":
                    s2_steps = steps

            rows.append(
                dict(
                    suite=suite,
                    scenario=scenario_name,
                    seed=s,
                    group=group,
                    method_id=method_id,
                    kind=kind,
                    scene_hash=scene_h,
                    outcome=outcome,
                    success=int(outcome == "success"),
                    collision=int(outcome == "collision"),
                    timeout=int(outcome == "timeout"),
                    clearance_breach=int(ep_breach) if suite == "schema3" else int(min_gap_mm < base.safe_dist),
                    overlap=int(ep_overlap) if suite == "schema3" else int(min_gap_mm <= 0.0),
                    steps=steps,
                    time_s=round(steps * float(base.dt), 3),
                    traj_len_mm=round(float(base.episode_trajectory_length), 3),
                    mean_speed_mm_s=round(float(np.mean(base.episode_speed_list)) if base.episode_speed_list else 0.0, 4),
                    min_ray_gap_mm=round(float(min_gap_mm), 4),
                    p50_ms=round(float(np.median(ms)) if ms else 0.0, 3),
                    p95_ms=round(float(np.percentile(ms, 95)) if ms else 0.0, 3),
                    s2_steps=s2_steps,
                    s2_rate=round(s2_steps / max(1, steps), 4),
                )
            )
    finally:
        env.close()
    return rows


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for mean(a - b) in percentage points."""
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build_default_specs(include_curve: bool = True):
    """Build all pure original covering-circle STTRL-DVO + planner + DCSVF-VFG specs."""
    schema3_specs = []
    stress_specs = []

    # 1. Zhou's original shipped dynamic+moving-goal 3M-step STTRL-DVO (covering-circle baseline)
    if ZHOU_PPO1_CKPT.is_file():
        sp = dict(group="sttrl_zhou_dyn_3M", method_id="sttrl_zhou_dyn_3M", kind="sttrl", ckpt=str(ZHOU_PPO1_CKPT))
        schema3_specs.append(sp)
        stress_specs.append({**sp, "scenarios": list(STRESS_SUITE.keys())})

    # 2. Pure original static STTRL-DVO (3 seeds, zero CBF/shield) + learning curve on schema3
    if include_curve:
        for step_tag, step_label in [
            ("step_327680.zip", "sttrl_orig_328k"),
            ("step_622592.zip", "sttrl_orig_623k"),
            ("step_1015808.zip", "sttrl_orig_1M"),
        ]:
            for sd in (1, 2, 3):
                p = ZHOU_ORIG_STUDY / f"seed_{sd}" / "checkpoints" / step_tag
                if p.is_file():
                    schema3_specs.append(dict(group=step_label, method_id=f"{step_label}_s{sd}", kind="sttrl", ckpt=str(p)))

    for sd in (1, 2, 3):
        p = ZHOU_ORIG_STUDY / f"seed_{sd}" / "checkpoints" / "step_3014656.zip"
        if p.is_file():
            schema3_specs.append(dict(group="sttrl_orig_static_3M", method_id=f"sttrl_orig_static_3M_s{sd}", kind="sttrl", ckpt=str(p)))
            # Evaluate all 3 seeds on static stress scenarios, and seed 1 on dynamic scenarios as well
            scens = list(STRESS_SUITE.keys()) if sd == 1 else list(STATIC_STRESS_KEYS)
            stress_specs.append(dict(group="sttrl_orig_static_3M", method_id=f"sttrl_orig_static_3M_s{sd}", kind="sttrl", ckpt=str(p), scenarios=scens))

    # 3. Zhou's rule-based PID-DVO & our Cold MPPI baselines
    for grp, kind in [("pid_dvo", "pid_dvo"), ("cold_mppi_64x2", "cold_mppi"), ("cold_guided_64x2", "cold_guided")]:
        sp = dict(group=grp, method_id=grp, kind=kind, ckpt=None)
        schema3_specs.append(sp)
        stress_specs.append({**sp, "scenarios": list(STRESS_SUITE.keys())})

    # 4. Our Zero-Shot Scale-Free Meta-Prior (3 seeds: s31, s47, s83; 0 micro training steps!)
    for grp, kind in [
        ("dcsvf_vfg_0shot", "vfg_analytic"),
        ("vfg_gru_0shot", "vfg_full"),
        ("vfg_s1_only_0shot", "vfg_s1_only"),
    ]:
        for sd in (31, 47, 83):
            p = SR_UNIFIED_DIR / f"vfg_gru_s{sd}.pt"
            if p.is_file():
                sp = dict(group=grp, method_id=f"{grp}_s{sd}", kind=kind, ckpt=str(p))
                schema3_specs.append(sp)
                stress_specs.append({**sp, "scenarios": list(STRESS_SUITE.keys())})

    return schema3_specs, stress_specs


def summarize_results(rows: list[dict]) -> dict:
    # Verify scene_hash alignment across all methods for every (suite, scenario, seed)
    hashes: dict[tuple, set] = defaultdict(set)
    for r in rows:
        hashes[(r["suite"], r["scenario"], r["seed"])].add(r["scene_hash"])
    mismatches = [k for k, v in hashes.items() if len(v) > 1]

    # Aggregate by (suite, scenario, group) averaging across model seeds per (scenario, seed) first!
    by_bucket: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_bucket[(r["suite"], r["scenario"], r["group"])][r["seed"]].append(r)

    summary = {"scene_hash_mismatches": len(mismatches), "schema3": {}, "stress": {}, "stress_aggregates": {}}
    for (suite, scen, grp), by_seed in sorted(by_bucket.items()):
        seeds_sorted = sorted(by_seed.keys())
        sr_vec = np.array([np.mean([x["success"] for x in by_seed[s]]) for s in seeds_sorted])
        cr_vec = np.array([np.mean([x["collision"] for x in by_seed[s]]) for s in seeds_sorted])
        to_vec = np.array([np.mean([x["timeout"] for x in by_seed[s]]) for s in seeds_sorted])
        br_vec = np.array([np.mean([x["clearance_breach"] for x in by_seed[s]]) for s in seeds_sorted])
        ov_vec = np.array([np.mean([x["overlap"] for x in by_seed[s]]) for s in seeds_sorted])
        all_eps = [x for s in seeds_sorted for x in by_seed[s]]
        succ_eps = [x for x in all_eps if x["success"] == 1]
        n_models = len(set(x["method_id"] for x in all_eps))
        entry = dict(
            n_seeds=len(seeds_sorted),
            n_models=n_models,
            sr=round(float(sr_vec.mean()) * 100.0, 2),
            cr=round(float(cr_vec.mean()) * 100.0, 2),
            to=round(float(to_vec.mean()) * 100.0, 2),
            breach=round(float(br_vec.mean()) * 100.0, 2),
            overlap=round(float(ov_vec.mean()) * 100.0, 2),
            s2_rate=round(float(np.mean([x["s2_rate"] for x in all_eps])) * 100.0, 1),
            p50_ms=round(float(np.median([x["p50_ms"] for x in all_eps])), 2),
            mean_time_s=round(float(np.mean([x["time_s"] for x in succ_eps])) if succ_eps else float("nan"), 2),
            mean_traj_mm=round(float(np.mean([x["traj_len_mm"] for x in succ_eps])) if succ_eps else float("nan"), 2),
        )
        if suite == "schema3":
            summary["schema3"][grp] = entry
        else:
            summary["stress"].setdefault(scen, {})[grp] = entry

    # Pooled stress aggregates (all 9, dynamic 4, static 5)
    all_groups = sorted(set(r["group"] for r in rows if r["suite"] == "stress"))
    for agg_name, scen_list in [
        ("all_9", list(STRESS_SUITE.keys())),
        ("dynamic_4", list(DYNAMIC_STRESS_KEYS)),
        ("static_5", list(STATIC_STRESS_KEYS)),
    ]:
        summary["stress_aggregates"][agg_name] = {}
        for grp in all_groups:
            if not all((("stress", sc, grp) in by_bucket) for sc in scen_list):
                continue
            sr_vals, cr_vals, to_vals, s2_vals, p50_vals = [], [], [], [], []
            for sc in scen_list:
                e = summary["stress"][sc][grp]
                sr_vals.append(e["sr"])
                cr_vals.append(e["cr"])
                to_vals.append(e["to"])
                s2_vals.append(e["s2_rate"])
                p50_vals.append(e["p50_ms"])
            summary["stress_aggregates"][agg_name][grp] = dict(
                sr=round(float(np.mean(sr_vals)), 2),
                cr=round(float(np.mean(cr_vals)), 2),
                to=round(float(np.mean(to_vals)), 2),
                s2_rate=round(float(np.mean(s2_vals)), 1),
                p50_ms=round(float(np.median(p50_vals)), 2),
            )

    # Paired bootstrap contrasts vs Zhou's STTRL-DVO
    contrasts = {}
    if ("schema3", "orig100", "sttrl_orig_static_3M") in by_bucket:
        ref = by_bucket[("schema3", "orig100", "sttrl_orig_static_3M")]
        ref_seeds = sorted(ref.keys())
        ref_sr = np.array([np.mean([x["success"] for x in ref[s]]) for s in ref_seeds])
        for grp in sorted(summary["schema3"].keys()):
            if grp == "sttrl_orig_static_3M":
                continue
            cur = by_bucket[("schema3", "orig100", grp)]
            cur_sr = np.array([np.mean([x["success"] for x in cur[s]]) for s in ref_seeds])
            d, lo, hi = paired_bootstrap_diff(cur_sr, ref_sr)
            contrasts[f"schema3:{grp}_vs_sttrl_orig_static_3M"] = dict(diff_pp=round(d, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2))

    if all((("stress", sc, "sttrl_zhou_dyn_3M") in by_bucket) for sc in STRESS_SUITE):
        for agg_name, scen_list in [("all_9", list(STRESS_SUITE.keys())), ("dynamic_4", list(DYNAMIC_STRESS_KEYS)), ("static_5", list(STATIC_STRESS_KEYS))]:
            ref_seeds = sorted(by_bucket[("stress", scen_list[0], "sttrl_zhou_dyn_3M")].keys())
            ref_cluster = np.array([
                np.mean([np.mean([x["success"] for x in by_bucket[("stress", sc, "sttrl_zhou_dyn_3M")][s]]) for sc in scen_list])
                for s in ref_seeds
            ])
            for grp in all_groups:
                if grp == "sttrl_zhou_dyn_3M" or not all((("stress", sc, grp) in by_bucket) for sc in scen_list):
                    continue
                cur_cluster = np.array([
                    np.mean([np.mean([x["success"] for x in by_bucket[("stress", sc, grp)][s]]) for sc in scen_list])
                    for s in ref_seeds
                ])
                d, lo, hi = paired_bootstrap_diff(cur_cluster, ref_cluster)
                contrasts[f"stress_{agg_name}:{grp}_vs_sttrl_zhou_dyn_3M"] = dict(diff_pp=round(d, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2))

    summary["contrasts"] = contrasts
    return summary


def format_markdown(summary: dict) -> str:
    lines = ["# Zhou MagRobotNavGym Locked-Seed Head-to-Head Benchmark\n"]
    lines.append(f"- Scene-hash mismatches across methods: **{summary['scene_hash_mismatches']}**\n")

    if summary["schema3"]:
        lines.append("## Suite A: Official Schema-3 Static (`OriginalComparisonEnv`, locked seeds `20000–20099`, n=100)\n")
        lines.append("| Method | Models | SR (%) | CR (%) | TO (%) | Breach (%) | Overlap (%) | S2 (%) | p50 (ms) | Time (s) | Path (mm) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for grp, e in summary["schema3"].items():
            lines.append(
                f"| `{grp}` | {e['n_models']} | **{e['sr']:.2f}** | {e['cr']:.2f} | {e['to']:.2f} | "
                f"{e['breach']:.2f} | {e['overlap']:.2f} | {e['s2_rate']:.1f} | {e['p50_ms']:.2f} | "
                f"{e['mean_time_s']:.2f} | {e['mean_traj_mm']:.1f} |"
            )
        lines.append("")

    if summary["stress"]:
        scens = [s for s in STRESS_SUITE if s in summary["stress"]]
        groups = sorted(set(g for sc in scens for g in summary["stress"][sc]))
        lines.append("## Suite B: 9-Scenario Generalization & Dynamic Stress (`MagRobotNavigationSimEnv`, locked seeds `930000+`, pure local perception)\n")
        hdr = "| Method | All-9 SR (CR) | Dyn-4 SR (CR) | Stat-5 SR (CR) | S2 (%) | p50 ms | " + " | ".join(scens) + " |"
        sep = "|---|---:|---:|---:|---:|---:|" + "|".join(["---:"] * len(scens)) + "|"
        lines.append(hdr)
        lines.append(sep)
        for grp in groups:
            a9 = summary["stress_aggregates"]["all_9"].get(grp)
            d4 = summary["stress_aggregates"]["dynamic_4"].get(grp)
            s5 = summary["stress_aggregates"]["static_5"].get(grp)
            c_a9 = f"**{a9['sr']:.1f}** ({a9['cr']:.1f})" if a9 else "—"
            c_d4 = f"**{d4['sr']:.1f}** ({d4['cr']:.1f})" if d4 else "—"
            c_s5 = f"**{s5['sr']:.1f}** ({s5['cr']:.1f})" if s5 else "—"
            c_s2 = f"{a9['s2_rate']:.1f}" if a9 else (f"{s5['s2_rate']:.1f}" if s5 else "—")
            c_ms = f"{a9['p50_ms']:.2f}" if a9 else (f"{s5['p50_ms']:.2f}" if s5 else "—")
            cells = []
            for sc in scens:
                e = summary["stress"][sc].get(grp)
                cells.append(f"{e['sr']:.1f} ({e['cr']:.0f})" if e else "—")
            lines.append(f"| `{grp}` | {c_a9} | {c_d4} | {c_s5} | {c_s2} | {c_ms} | " + " | ".join(cells) + " |")
        lines.append("")

    if summary["contrasts"]:
        lines.append("## Paired Bootstrap Contrasts (10,000 draws, percentage points)\n")
        for k, v in summary["contrasts"].items():
            lines.append(f"- `{k}`: **{v['diff_pp']:+.2f} pp** `[{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}]`")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Locked-seed benchmark on Zhou's MagRobotNavGym")
    p.add_argument("--suites", nargs="+", choices=("schema3", "stress"), default=["schema3", "stress"])
    p.add_argument("--schema3-n", type=int, default=100)
    p.add_argument("--schema3-start", type=int, default=20000)
    p.add_argument("--stress-n", type=int, default=64)
    p.add_argument("--stress-start", type=int, default=930000)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--backend", choices=native.BACKENDS, default="compiled")
    p.add_argument("--no-curve", action="store_true", help="Skip 328k/623k/1M intermediate STTRL checkpoints")
    p.add_argument("--extra", action="append", default=[], help="Add extra model as GROUP:KIND:CKPT_PATH")
    p.add_argument("--only-extra", action="store_true", help="Run only --extra models (e.g. for fast FT evaluation)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "zhou_locked_baseline")
    args = p.parse_args()

    schema3_specs, stress_specs = ([], []) if args.only_extra else build_default_specs(include_curve=not args.no_curve)
    for spec_str in args.extra:
        grp, kind, ckpt = spec_str.split(":", 2)
        ckpt_val = None if ckpt in ("", "none", "None") else ckpt
        sp = dict(group=grp, method_id=grp, kind=kind, ckpt=ckpt_val)
        schema3_specs.append(sp)
        stress_specs.append({**sp, "scenarios": list(STRESS_SUITE.keys())})

    jobs = []
    chunk = 8
    if "schema3" in args.suites:
        seeds_s3 = list(range(args.schema3_start, args.schema3_start + args.schema3_n))
        for sp in schema3_specs:
            for i in range(0, len(seeds_s3), chunk):
                jobs.append(
                    dict(
                        method_id=sp["method_id"],
                        group=sp["group"],
                        kind=sp["kind"],
                        ckpt=sp["ckpt"],
                        suite="schema3",
                        scenario="orig100",
                        seeds=seeds_s3[i : i + chunk],
                        transfer=False,
                    )
                )

    if "stress" in args.suites:
        seeds_st = list(range(args.stress_start, args.stress_start + args.stress_n))
        for sp in stress_specs:
            for sc_name in sp["scenarios"]:
                # Static scenes use transfer=False (env.safe_dist=0.2mm); dynamic scenes use Wave-4 transfer=True (0.075L floor)
                is_dyn = not STRESS_SUITE[sc_name]["is_static"]
                for i in range(0, len(seeds_st), chunk):
                    jobs.append(
                        dict(
                            method_id=sp["method_id"],
                            group=sp["group"],
                            kind=sp["kind"],
                            ckpt=sp["ckpt"],
                            suite="stress",
                            scenario=sc_name,
                            seeds=seeds_st[i : i + chunk],
                            transfer=is_dyn,
                        )
                    )

    total_eps = sum(len(j["seeds"]) for j in jobs)
    print(f"[bench_zhou_locked] Dispatching {len(jobs)} batches ({total_eps} episodes) across {args.workers} workers...", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    all_rows = []
    done_eps = 0
    next_print = 500
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.backend,)) as pool:
        for batch_rows in pool.map(_eval_batch_worker, jobs):
            all_rows.extend(batch_rows)
            done_eps += len(batch_rows)
            if done_eps >= next_print or done_eps == total_eps:
                print(f"  progress {done_eps}/{total_eps} eps ({perf_counter() - t0:.1f}s)", flush=True)
                while next_print <= done_eps:
                    next_print += 500

    jsonl_path = args.out / "episodes.jsonl"
    with jsonl_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    summary = summarize_results(all_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = format_markdown(summary)
    (args.out / "REPORT.md").write_text(md + "\n")
    print("\n" + md, flush=True)
    print(f"Saved -> {args.out} in {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
