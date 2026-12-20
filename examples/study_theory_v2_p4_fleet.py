"""Step 3 — Level C (P4): Dimensionless HOCBF-Projected System-2 vs GPU BR-MPPI on FleetWorld.

Evaluates on the EXACT SAME locked-seed AgileX Limo & Scout Mini scenarios (64 + 64 = 128 eps)
plus the 4 official archived `br2_navigation (V8.6)` scenes, verifying 0 `scene_hash` mismatches
against GPU `BR-MPPI` (`author_analytic`) & `MPPI-BR V8.6` (`proposed`) in `runs/limo_scout_mppi_br/`.

Compares (all 1-core CPU, zero GPU, zero retraining):
  - S2_base_64x2   : Geodesic-guided standard ScaleFreeModalMPPI (64x2, unprojected)
  - S2_P4_64x2     : Geodesic-guided P4 HOCBF-projected ScaleFreeModalMPPI (64x2, 50% projected)
  - S2_P4_32x2     : Half-budget P4 HOCBF-projected ScaleFreeModalMPPI (32x2, 50% projected)
  - VFG_base       : Frozen vfg_gru_s31.pt baseline (unprojected S2, no S1.5, F2^zero)
  - VFG_P1_P4      : Frozen vfg_gru_s31.pt + Online-HOCBF S1.5 + P4 Projected S2 (F2^zero)
  - VFG_P1_P2_P4   : Frozen vfg_gru_s31.pt + Online-HOCBF S1.5 + C++17 F2^proj + P4 Projected S2
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_limo_scout_dcsvf import extract_fleet_dcsvf_obs, robot_drive_and_fp
from examples.fleet_scenarios import (
    CLEARANCE,
    DT,
    HardwareMismatchPlant,
    OFFICIAL_FIVE_SCENES,
    SCENARIO_NAMES,
    load_fleet_world_module,
    load_official_five_scenario,
    make_fleet_scenario,
)
from scale_free_nav import (
    Observation,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

DEFAULT_VFG_CKPT = REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt"
BR_REF_JSONL = REPO_ROOT / "runs" / "limo_scout_mppi_br" / "episodes.jsonl"
PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")


@dataclass(frozen=True)
class P4Group:
    group_id: str
    kind: str            # "cold_guided" | "vfg_analytic"
    n_samples: int = 64
    n_iters: int = 2
    proj_frac: float = 0.0
    proj_horizon: int = 4
    proj_cbf_margin: float = 0.035
    use_s15: bool = False
    backup_model: str = "full"


GROUPS = (
    P4Group("S2_base_64x2", "cold_guided",  64, 2, 0.00, 0, 0.035, False, "full"),
    P4Group("S2_P4_64x2",   "cold_guided",  64, 2, 0.50, 4, 0.045, False, "full"),
    P4Group("S2_P4_32x2",   "cold_guided",  32, 2, 0.50, 4, 0.045, False, "full"),
    P4Group("VFG_base",     "vfg_analytic", 64, 2, 0.00, 0, 0.035, False, "full"),
    P4Group("VFG_P1_P4",    "vfg_analytic", 64, 2, 0.50, 4, 0.045, True,  "full"),
    P4Group("VFG_P1_P2_P4", "vfg_analytic", 64, 2, 0.50, 4, 0.045, True,  "projected_cbf"),
)


def _extract_obs(world, robot_idx, spec, phys, fp, aspect, min_v_cmd, goal_w, prev_u, *, clearance_m, backup_model):
    pose = world.poses[robot_idx]
    actual = world.actual[robot_idx]
    data = world.observe(robot_idx)
    mask = np.asarray(data["mask"], dtype=bool)
    pts_w = np.asarray(data["points"], dtype=float)[mask]
    vels_w = np.asarray(data["velocities"], dtype=float)[mask]

    c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
    if len(pts_w) > 0:
        dp = pts_w - pose[:2]
        pts_b = np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]))
        vels_b = np.column_stack((c * vels_w[:, 0] + s * vels_w[:, 1], -s * vels_w[:, 0] + c * vels_w[:, 1]))
    else:
        pts_b = np.zeros((0, 2), dtype=float)
        vels_b = np.zeros((0, 2), dtype=float)

    dg = goal_w[:2] - pose[:2]
    g_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)

    d_model = phys.dimensionless()
    dt_star = DT / phys.time_scale
    nav_dense = Observation.from_physical(
        phys, pts_b, [actual[0], actual[1]], g_b,
        obstacle_velocity=vels_b, safety_clearance=clearance_m,
    )
    n = len(pts_b)
    if n > 32:
        idx = np.linspace(0, n, 32, endpoint=False, dtype=int)
        p32, v32 = pts_b[idx], vels_b[idx]
    else:
        p32, v32 = pts_b, vels_b
    nav32 = Observation.from_physical(
        phys, p32, [actual[0], actual[1]], g_b,
        obstacle_velocity=v32, safety_clearance=clearance_m,
    )
    pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(np.linalg.norm(nav32.goal))
    heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, np.sin(heading), np.cos(heading),
        pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
    ].astype(np.float32)

    fld = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=min_v_cmd, backup_model=backup_model,
    )
    obs_dict = {
        "field": fld.channels.astype(np.float32),
        "aux": aux,
        "backup_raw": fld.backup_clearance,
    }
    if fld.backup_zero_clearance is not None:
        obs_dict["backup_zero_raw"] = fld.backup_zero_clearance
    return obs_dict, d_model, nav_dense, dt_star


def _init_worker():
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")


def _eval_batch(job: dict) -> list[dict]:
    g: P4Group = job["group"]
    ckpt_path: str = job["ckpt_path"]
    payloads: list[dict] = job["payloads"]
    horizon: int = int(job["horizon"])
    clearance_m: float = float(job["clearance_m"])

    fw_mod, _ = load_fleet_world_module()
    pol_u = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu") if g.kind != "cold_guided" else None
    out = []

    for pay in payloads:
        cfg = deepcopy(pay["cfg"])
        world = fw_mod.FleetWorld(cfg)
        plant = HardwareMismatchPlant(cfg["robots"], pay["hw_mismatch"])
        initial_gap = float(np.min(world.minimum_gap))
        goals = np.asarray(cfg["goals"], dtype=float)
        n_rob = len(cfg["robots"])
        seed_ep = int(pay["seed"])

        rob_meta = [robot_drive_and_fp(r) for r in cfg["robots"]]
        mppi_cfg = ScaleFreeMPPIConfig(
            horizon=horizon,
            dt_star=0.24,
            n_samples=g.n_samples,
            n_iters=g.n_iters,
            proj_frac=g.proj_frac,
            proj_horizon=g.proj_horizon,
            proj_cbf_margin=g.proj_cbf_margin,
        )
        ctrls = []
        for idx in range(n_rob):
            c_seed = seed_ep + 1009 * idx
            c_obj = UnifiedScaleFreeController(
                pol_u,
                mppi_config=mppi_cfg,
                seed=c_seed,
                margin=0.055,
                use_guidance=True,
                use_warm_start=(g.kind != "cold_guided"),
                use_dyn_screen=True,
                use_vor_gate=False,
                use_learned_frontier=False,
                enable_goal_lead=True,
                field_kwargs={"backup_model": g.backup_model},
                use_s15_projection=g.use_s15,
                s15_cbf_rate="hocbf",
                s15_dt_hold=0.80,
                s15_hocbf_scale=0.85,
                s15_cbf_margin=0.025,
                s15_verify_mode="full",
            )
            c_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
            ctrls.append(c_obj)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        max_steps = int(cfg["simulation"]["max_steps"])
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        robot_ms = []
        s2_steps = 0
        s15_saves = 0
        total_ctrl_steps = 0
        step_executed = 0

        for step in range(max_steps):
            step_executed = step + 1
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            for i in range(n_rob):
                spec = cfg["robots"][i]
                phys, fp, aspect, min_v_cmd = rob_meta[i]
                if world.goal_reached[i]:
                    nom_cmds[i] = np.zeros(2, dtype=float)
                    prev_us[i] = np.zeros(2, dtype=float)
                    continue
                t0 = perf_counter()
                obs_dict, d_model, nav_dense, dt_star = _extract_obs(
                    world, i, spec, phys, fp, aspect, min_v_cmd, goals[i], prev_us[i],
                    clearance_m=clearance_m, backup_model=g.backup_model,
                )
                u_norm, used_s2 = ctrls[i].act(
                    obs_dict, d_model, fp, nav_dense,
                    aspect=aspect, min_linear_command=min_v_cmd,
                    prev_u=prev_us[i], dt_star=dt_star,
                    force_s2=(g.kind == "cold_guided"),
                )
                robot_ms.append((perf_counter() - t0) * 1000.0)
                total_ctrl_steps += 1
                s2_steps += int(used_s2)
                u_norm = np.array([
                    np.clip(float(u_norm[0]), min_v_cmd, 1.0),
                    np.clip(float(u_norm[1]), -1.0, 1.0),
                ], dtype=float)
                prev_us[i] = u_norm
                nom_cmds[i] = np.array([u_norm[0] * phys.v_max, u_norm[1] * phys.omega_max], dtype=float)

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            uncertain = bool(np.any(res["clearance_unresolved"]) or np.any(res["collision_unresolved"]))
            minimum_gap = min(minimum_gap, float(np.min(res["minimum_gap"])))
            unresolved |= uncertain
            if res["collision"]:
                terminal = "collision"
                break
            if world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001:
                terminal = "arrival"
                break

        s15_saves = sum(int(c.s15_saves) for c in ctrls)
        contact = (terminal == "collision")
        reached = (terminal == "arrival")
        violation = bool(minimum_gap < CLEARANCE - 1e-9)
        strict_arr = bool(reached and (not unresolved) and (not violation))
        out.append({
            "group": g.group_id,
            "robot_key": pay["robot_key"],
            "scenario": pay["scenario"],
            "seed": seed_ep,
            "scene_hash": pay["scene_hash"],
            "n_robots": n_rob,
            "terminal": terminal,
            "strict_arrival": strict_arr,
            "no_contact_arrival": bool(reached),
            "collision": bool(contact),
            "timeout": bool(terminal == "time_limit"),
            "clearance_violation": violation,
            "gap_m": round(float(minimum_gap), 5),
            "elapsed_s": round(float(world.time), 3),
            "holds": int(step_executed),
            "s2_rate": round(s2_steps / max(1, total_ctrl_steps), 4),
            "s15_save_rate": round(s15_saves / max(1, total_ctrl_steps), 4),
            "p50_ms": round(float(np.percentile(robot_ms, 50)), 3) if robot_ms else 0.0,
            "p95_ms": round(float(np.percentile(robot_ms, 95)), 3) if robot_ms else 0.0,
            "device": "cpu_1core",
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed-start", type=int, default=960000)
    p.add_argument("--n-trials", type=int, default=16)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--clearance-m", type=float, default=0.024)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_VFG_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p4_fleet"))
    a = p.parse_args()

    payloads = []
    for rk in ("limo", "scout"):
        for sc in SCENARIO_NAMES:
            for s in range(a.seed_start, a.seed_start + a.n_trials):
                payloads.append(make_fleet_scenario(rk, sc, s))
    for sc in OFFICIAL_FIVE_SCENES:
        payloads.append(load_official_five_scenario(sc))

    # Verify exact SHA-256 scene_hash alignment with archived GPU BR-MPPI results
    ref_hashes = {}
    ref_rows = []
    if BR_REF_JSONL.exists():
        for line in BR_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ref_rows.append(r)
            ref_hashes[(r["robot_key"], r["scenario"], int(r["seed"]))] = r["scene_hash"]
    hash_mismatch = 0
    for pay in payloads:
        k = (pay["robot_key"], pay["scenario"], int(pay["seed"]))
        if k in ref_hashes and ref_hashes[k] != pay["scene_hash"]:
            hash_mismatch += 1
    print(f"[P4 Fleet] Verified {len(payloads)} locked scenes (scene_hash mismatch vs GPU BR-MPPI = {hash_mismatch})", flush=True)

    jobs = []
    for g in GROUPS:
        for i in range(0, len(payloads), 4):
            jobs.append(dict(
                group=g, ckpt_path=str(a.ckpt), payloads=payloads[i : i + 4],
                horizon=a.horizon, clearance_m=a.clearance_m,
            ))

    t0 = perf_counter()
    print(f"[P4 Fleet] Running {len(GROUPS) * len(payloads)} episodes across {a.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as pool:
        for res in pool.map(_eval_batch, jobs):
            rows.extend(res)
            if len(rows) % 128 == 0 or len(rows) == len(GROUPS) * len(payloads):
                print(f"  progress {len(rows)}/{len(GROUPS) * len(payloads)} ({perf_counter()-t0:.1f}s)", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Summary table including GPU BR-MPPI references on the exact same seeds
    all_rows = ref_rows + rows
    by_gr = defaultdict(list)
    for r in all_rows:
        if r["robot_key"] in ("limo", "scout") and a.seed_start <= int(r["seed"]) < a.seed_start + a.n_trials:
            by_gr[(r["robot_key"], r["group"])].append(r)

    summary = {}
    group_order = ["author_analytic", "proposed"] + [g.group_id for g in GROUPS]
    for rk in ("limo", "scout"):
        print(f"\n=== {rk.upper()} (4 scenarios x {a.n_trials} locked seeds = {4*a.n_trials} eps) ===")
        for gid in group_order:
            rs = by_gr.get((rk, gid), [])
            if not rs:
                continue
            strict = 100.0 * np.mean([r["strict_arrival"] for r in rs])
            nc = 100.0 * np.mean([r["no_contact_arrival"] for r in rs])
            cr = 100.0 * np.mean([r["collision"] for r in rs])
            s2 = 100.0 * np.mean([r["s2_rate"] for r in rs])
            s15 = 100.0 * np.mean([r.get("s15_save_rate", 0.0) for r in rs])
            p50 = float(np.median([r["p50_ms"] for r in rs]))
            p95 = float(np.percentile([r["p95_ms"] for r in rs], 95))
            per_sc = {}
            for sc in SCENARIO_NAMES:
                sr_sc = [r for r in rs if r["scenario"] == sc]
                per_sc[sc] = (
                    round(100.0 * np.mean([r["strict_arrival"] for r in sr_sc]), 1),
                    round(100.0 * np.mean([r["collision"] for r in sr_sc]), 1),
                )
            summary[f"{rk}|{gid}"] = dict(
                n=len(rs), device=rs[0]["device"], strict=round(strict, 2), nc=round(nc, 2),
                cr=round(cr, 2), s2=round(s2, 2), s15=round(s15, 2),
                p50_ms=round(p50, 2), p95_ms=round(p95, 2), per_sc=per_sc,
            )
            sc_str = " ".join(f"{sc[:4]}={per_sc[sc][0]:4.1f}({per_sc[sc][1]:3.0f})" for sc in SCENARIO_NAMES)
            print(
                f"  {gid:16s} [{rs[0]['device']:9s}] | Strict={strict:5.2f}% NC={nc:5.2f}% CR={cr:4.2f}% "
                f"| S2={s2:5.1f}% S15={s15:4.1f}% | p50={p50:5.2f}ms | {sc_str}"
            )

    print("\n=== OFFICIAL FIVE SCENES (seed=202) ===")
    for r in rows:
        if r["robot_key"] == "official_five":
            tag = "PASS" if r["strict_arrival"] else r["terminal"]
            print(f"  {r['group']:14s} | {r['scenario']:14s} | {tag:10s} gap={r['gap_m']:.4f}m t={r['elapsed_s']:5.1f}s p50={r['p50_ms']:5.2f}ms")

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {perf_counter()-t0:.1f}s -> {a.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
