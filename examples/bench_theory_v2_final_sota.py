"""Final Unified Theory v2 Head-to-Head T-RO SOTA Benchmark.

Evaluates a single native Theory v2 unified checkpoint (`v2_final_gru_s*.pt`) across
ALL FOUR T-RO-level benchmarks with exact SHA-256 scene_hash verification:
  1. Zhou 6.0 mm MagRobot (`Schema-3` n=100 + `All-9 Stress` n=576):
       - Primary (real overhead microscope velocity `vel_mode="known"` + exact `safe_dist=0.20mm`)
       - Degraded LiDAR-only reference (`vel_mode="scan_arc"` on `Dyn-4` n=256)
  2. AgileX Limo & Scout Mini `FleetWorld` (64 Limo + 64 Scout + 4 Official V8.6) with `OnlinePlantID`
  3. Clearpath Jackal Official `BARN-60` (60) & `DynaBARN-15` (75, strict current-velocity)
  4. IR-SIM Blind Corners (`turns_visible` 72 + `blind_rand_occ` 72) & Delay (`B4_delay_loss` 72)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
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

from examples.bench_limo_scout_dcsvf import robot_drive_and_fp
from examples.bench_theory_v2_tro_sota import (
    BARN_ROOT,
    BR_REF_JSONL,
    ZHOU_REF_JSONL,
    _jackal_worker,
    _mag_v2_predict,
    _worker_init,
)
from examples.bench_zhou_locked import (
    DYNAMIC_STRESS_KEYS,
    STATIC_STRESS_KEYS,
    STRESS_SUITE,
    _scene_hash_from_env,
)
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
from examples.study_theory_v2_p3_unified import (
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    _act_pure_s1_s15,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from examples.study_theory_v2_p4_fleet import PI_KEYS
from scale_free_nav import (
    HOLDOUTS,
    Observation,
    OnlinePlantID,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav._paths import MAG_CONFIG_ORIG, ensure_simulators_on_path
from scale_free_nav.envs.barn_env import _BARN_VAL_WORLDS, _DYNA_VAL_WORLDS
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import FlowMicroController, make_magrobot_stress_env
from scale_free_nav.representation import far_polar_map
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

ensure_simulators_on_path()
from mag_robot_nav.envs.utils import load_config  # noqa: E402
from mag_robot_nav.experiments.v84_original.environment import OriginalComparisonEnv  # noqa: E402

FINAL_CKPT = REPO_ROOT / "runs" / "theory_v2" / "final_v2" / "v2_final_gru_s31.pt"


@lru_cache(maxsize=4)
def _load_pol(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


# ===========================================================================
# SUITE 1: Zhou 6.0 mm MagRobot (Overhead-Vision Known Vel + Degraded Scan-Arc)
# ===========================================================================
def _zhou_final_worker(job: dict) -> list[dict]:
    suite = job["suite"]
    scenario_name = job["scenario"]
    seeds = job["seeds"]
    group = job["group"]
    use_s2 = bool(job["use_s2"])
    vel_override = job.get("vel_override")
    ckpt = job["ckpt"]

    if suite == "schema3":
        cfg = load_config(MAG_CONFIG_ORIG)
        cfg["env"]["cv_show"] = False
        cfg["env"]["verbose"] = False
        base = OriginalComparisonEnv(cfg, disable_shield=True)
        env = gym.wrappers.TimeLimit(base, max_episode_steps=cfg["env"]["max_episode_steps"])
        vel_mode = "none"
        use_conf = False
        is_static = True
    else:
        sc = STRESS_SUITE[scenario_name]
        base = make_magrobot_stress_env(
            is_static=sc["is_static"], obstacle_num=sc["obstacle_num"],
            robot_scale=sc["robot_scale"], delay=sc["delay"],
            env_type=sc["env_type"], dynamic_goal=sc["dynamic_goal"],
        )
        env = base
        is_static = bool(sc["is_static"])
        if is_static:
            vel_mode = "none"
        else:
            vel_mode = vel_override if vel_override is not None else "known"
        use_conf = bool(sc["delay"] > 0.0)

    fkw = v2_field_kwargs(0.0, 0.15, conformal=use_conf, projected=True)
    mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)

    rows = []
    try:
        for s in seeds:
            # Use exact environment safety clearance (transfer=False -> env.safe_dist=0.20mm)
            ctrl = FlowMicroController(
                ckpt, kind="vfg_full", vel_mode=vel_mode, seed=s,
                matched_screen=True, transfer=False,
                gate_mode="tier1_tier2", mppi_config=deepcopy(mcfg), field_kwargs=dict(fkw),
            )
            u = ctrl.ctrl
            u.use_s15_projection = True
            u.s15_cbf_rate = "hocbf"
            u.s15_dt_hold = 0.80
            u.s15_hocbf_scale = 0.85
            u.s15_cbf_margin = 0.025
            u.s15_verify_mode = "full"
            # Blind-corner guard only needed when unseen dynamic movers can emerge
            u.use_occlusion_guard = bool(not is_static)
            u.occ_v_peek = OCC_V_PEEK
            u.occ_peek_buffer_L = OCC_PEEK_BUF

            np.random.seed(s)
            random.seed(s)
            if suite == "schema3":
                obs, reset_info = env.reset(seed=s)
                scene_h = reset_info["scene_sha256"]
            else:
                obs, _ = env.reset(seed=s, obstacle_num=base.obstacle_num, dynamic_goal=base.dynamic_goal)
                scene_h = _scene_hash_from_env(base)

            ep_coll = ep_breach = False
            min_gap_mm = float("inf")
            ms = []
            steps = 0
            outcome = "timeout"
            ctrl.reset()

            for _ in range(int(base.max_episode_steps)):
                t0 = perf_counter()
                act = _mag_v2_predict(ctrl, obs, base, use_s2=use_s2)
                ms.append((perf_counter() - t0) * 1e3)
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                min_gap_mm = min(min_gap_mm, float(np.min(base.laser_data - base.rectangle_robot_scan)))
                if suite == "schema3":
                    ep_coll |= bool(info.get("collision", False))
                    ep_breach |= bool(info.get("exact_clearance_breach", False))
                if term or trunc:
                    if suite == "schema3":
                        outcome = "success" if info.get("is_success", False) else ("collision" if ep_coll else "timeout")
                    else:
                        outcome = "collision" if trunc else ("success" if info.get("is_success", False) else "timeout")
                    break

            rows.append(dict(
                suite=suite, scenario=scenario_name, seed=s, group=group,
                vel_mode=vel_mode, scene_hash=scene_h, outcome=outcome,
                success=int(outcome == "success"), collision=int(outcome == "collision"),
                timeout=int(outcome == "timeout"),
                breach=int(ep_breach) if suite == "schema3" else int(min_gap_mm < base.safe_dist),
                steps=steps, s2_rate=round(u.s2_triggers / max(1, steps), 4) if use_s2 else 0.0,
                s15_rate=round(u.s15_saves / max(1, steps), 4),
                p50_ms=round(float(np.median(ms)) if ms else 0.0, 2),
            ))
    finally:
        env.close()
    return rows


# ===========================================================================
# SUITE 2: AgileX Limo & Scout FleetWorld + Official V8.6 with OnlinePlantID
# ===========================================================================
def _fleet_final_worker(job: dict) -> list[dict]:
    ckpt = job["ckpt"]
    group = job["group"]  # "V2_S1_S15" | "V2_S1_S2"
    use_s2 = (group == "V2_S1_S2")
    payloads = job["payloads"]
    fw_mod, _ = load_fleet_world_module()
    pol = _load_pol(ckpt)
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
        oids = [
            OnlinePlantID(rob_meta[i][0], DT, v_min=cfg["robots"][i]["v_min"])
            for i in range(n_rob)
        ]

        mppi_cfg = ScaleFreeMPPIConfig(
            horizon=12, dt_star=0.24, n_samples=64 if use_s2 else 16, n_iters=2 if use_s2 else 1,
            proj_frac=0.50 if use_s2 else 0.0, proj_horizon=4 if use_s2 else 0, proj_cbf_margin=0.045,
        )
        ctrls = []
        for idx in range(n_rob):
            c_obj = UnifiedScaleFreeController(
                pol, mppi_config=deepcopy(mppi_cfg), seed=seed_ep + 1009 * idx, margin=0.055,
                use_guidance=use_s2, use_warm_start=use_s2, use_dyn_screen=True,
                use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
                gate_mode="tier1_tier2", field_kwargs={"backup_model": "projected_cbf"},
                use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
                s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
            )
            if use_s2:
                c_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
            ctrls.append(c_obj)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        max_steps = int(cfg["simulation"]["max_steps"])
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        robot_ms = []
        s2_steps = 0
        total_ctrl_steps = 0

        for _ in range(max_steps):
            actual = world.actual.copy()
            nom_cmds = np.zeros((n_rob, 2), dtype=float)
            for i in range(n_rob):
                phys, fp, aspect, min_v_cmd = rob_meta[i]
                if world.goal_reached[i]:
                    nom_cmds[i] = 0.0; prev_us[i] = 0.0
                    continue
                t0 = perf_counter()
                pose = world.poses[i]
                data = world.observe(i)
                mask = np.asarray(data["mask"], dtype=bool)
                pts_w = np.asarray(data["points"], dtype=float)[mask]
                vels_w = np.asarray(data["velocities"], dtype=float)[mask]
                c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
                if len(pts_w) > 0:
                    dp = pts_w - pose[:2]
                    pts_b = np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]))
                    vels_b = np.column_stack((c * vels_w[:, 0] + s * vels_w[:, 1], -s * vels_w[:, 0] + c * vels_w[:, 1]))
                else:
                    pts_b = np.zeros((0, 2)); vels_b = np.zeros((0, 2))
                dg = goals[i, :2] - pose[:2]
                g_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)

                d_use = oids[i].adapted_drive()
                dt_star = DT / phys.time_scale
                clr_use = oids[i].recommended_clearance_m(0.024)
                nav_dense = Observation.from_physical(
                    phys, pts_b, [actual[i, 0], actual[i, 1]], g_b,
                    obstacle_velocity=vels_b, safety_clearance=clr_use,
                )
                n = len(pts_b)
                if n > 32:
                    idx_s = np.linspace(0, n, 32, endpoint=False, dtype=int)
                    p32, v32 = pts_b[idx_s], vels_b[idx_s]
                else:
                    p32, v32 = pts_b, vels_b
                nav32 = Observation.from_physical(
                    phys, p32, [actual[i, 0], actual[i, 1]], g_b,
                    obstacle_velocity=v32, safety_clearance=clr_use,
                )
                if oids[i].delay_hat > 0:
                    nav_dense = oids[i].compensate_nav(nav_dense, d_use)
                    nav32 = oids[i].compensate_nav(nav32, d_use)

                pi_vals = [float(np.clip(getattr(d_use, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
                dist = float(np.linalg.norm(nav32.goal))
                hdg = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
                aux = np.r_[
                    nav32.velocity, dist, np.sin(hdg), np.cos(hdg),
                    pi_vals, float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_us[i],
                ].astype(np.float32)
                fld = viability_field(
                    d_use, fp, nav32, steps_per_phase=12, terminal_hold=0.5,
                    min_linear_command=min_v_cmd, backup_model="projected_cbf",
                )
                obs_dict = {
                    "field": fld.channels.astype(np.float32),
                    "aux": aux,
                    "backup_raw": fld.backup_clearance,
                }
                if fld.backup_zero_clearance is not None:
                    obs_dict["backup_zero_raw"] = fld.backup_zero_clearance

                if use_s2:
                    u_norm, used_s2 = ctrls[i].act(
                        obs_dict, d_use, fp, nav_dense,
                        aspect=aspect, min_linear_command=min_v_cmd,
                        prev_u=prev_us[i], dt_star=dt_star,
                    )
                    s2_steps += int(used_s2)
                else:
                    u_norm = _act_pure_s1_s15(
                        ctrls[i], obs_dict, d_use, fp, nav_dense,
                        min_v=min_v_cmd, prev_u=prev_us[i], dt_star=dt_star, obs_age=0.0,
                    )
                robot_ms.append((perf_counter() - t0) * 1e3)
                total_ctrl_steps += 1
                u_norm = np.array([np.clip(float(u_norm[0]), min_v_cmd, 1.0), np.clip(float(u_norm[1]), -1.0, 1.0)])
                prev_us[i] = u_norm
                nom_cmds[i] = oids[i].invert_command(u_norm[0] * phys.v_max, u_norm[1] * phys.omega_max)

            phys_cmds = plant.apply(actual, nom_cmds)
            res = world.advance(phys_cmds)
            for i in range(n_rob):
                oids[i].update(actual[i], nom_cmds[i], world.actual[i])
            unresolved |= bool(np.any(res["clearance_unresolved"]) or np.any(res["collision_unresolved"]))
            minimum_gap = min(minimum_gap, float(np.min(res["minimum_gap"])))
            if res["collision"]:
                terminal = "collision"; break
            if world.goal_reached.all() and float(np.max(np.abs(world.actual))) <= 0.001:
                terminal = "arrival"; break

        s15_saves = sum(int(c.s15_saves) for c in ctrls)
        reached = (terminal == "arrival")
        strict_arr = bool(reached and (not unresolved) and (minimum_gap >= CLEARANCE - 1e-9))
        out.append(dict(
            group=group, robot=pay["robot_key"], scenario=pay["scenario"],
            seed=seed_ep, scene_hash=pay["scene_hash"],
            strict=strict_arr, nocoll=reached, collided=(terminal == "collision"),
            s2_rate=round(s2_steps / max(1, total_ctrl_steps), 4) if use_s2 else 0.0,
            s15_rate=round(s15_saves / max(1, total_ctrl_steps), 4),
            p50_ms=round(float(np.median(robot_ms)), 2) if robot_ms else 0.0,
            delay_hat=oids[0].delay_hat, yaw_slip=round(oids[0].yaw_slip, 3), accel_scale=round(oids[0].accel_scale, 3),
        ))
    return out


# ===========================================================================
# SUITE 4: IR-SIM Blind Corners & B4 Delay (V2_S1_S15 & V2_S1_S2)
# ===========================================================================
_IR_ENV: CapabilityEnv | None = None


def _ir_init():
    global _IR_ENV
    _worker_init()
    _IR_ENV = CapabilityEnv("lidar_vel")


def _ir_v2_worker(job: dict) -> dict:
    env = _IR_ENV
    assert env is not None
    env.reset(
        seed=job["seed"],
        options={
            "course": job["course"], "split": job["split"],
            "half_width_range": (0.72, 0.88), "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    if job["profile"] is not None:
        inner.obstacle_commands = Traffic(inner, job["profile"], job["seed"])
    sensor = TrackSensor(job["sensor"], job["delay"], job["seed"])
    sweep = SweepLog(inner, 256)
    group = job["group"]  # "V2_S1_S15" | "V2_S1_S2"
    use_s2 = (group == "V2_S1_S2")
    pol = _load_pol(job["ckpt"])

    obs_age = float(job["delay"]) * inner.dt
    use_conf = bool(job["delay"] > 0)
    fkw = v2_field_kwargs(obs_age, inner.dt, conformal=use_conf, projected=True)
    mcfg = v2_mppi_cfg(obs_age, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)
    ctrl = UnifiedScaleFreeController(
        pol, mppi_config=deepcopy(mcfg), seed=job["seed"] + 7_100_000,
        use_guidance=use_s2, use_warm_start=use_s2, use_dyn_screen=True,
        use_vor_gate=use_s2, use_learned_frontier=use_s2, enable_goal_lead=True,
        gate_mode="tier1_tier2", field_kwargs=dict(fkw),
        use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
        s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
        use_occlusion_guard=True, occ_v_peek=OCC_V_PEEK, occ_peek_buffer_L=OCC_PEEK_BUF,
    )
    ms = []
    gap = float("inf")
    steps = 0

    while True:
        nav = sensor.observe(inner, inner.navigation_observation())
        t0 = perf_counter()
        obs = network_input(inner, nav, vmin, include_backup_raw=True, **fkw) if False else network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin, include_backup_raw=True, **fkw,
        )
        if use_s2:
            act, _ = ctrl.act(
                obs, model, fp, nav, aspect=inner.footprint_width,
                min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age,
            )
        else:
            act = _act_pure_s1_s15(
                ctrl, obs, model, fp, nav, min_v=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age=obs_age,
            )
        ms.append((perf_counter() - t0) * 1e3)
        _, _, term, trunc, info = env.step(act)
        steps += 1
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    return dict(
        bucket=job["bucket"], course=job["course"], split=job["split"], seed=job["seed"],
        group=group, outcome=outcome,
        strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        s2_rate=round(ctrl.s2_triggers / max(1, steps), 4) if use_s2 else 0.0,
        s15_rate=round(ctrl.s15_saves / max(1, steps), 4),
        p50_ms=round(float(np.median(ms)), 2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ckpt", type=Path, default=FINAL_CKPT)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/final_tro_sota"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"ckpt": str(a.ckpt)}

    # -----------------------------------------------------------------------
    # 1. Zhou 6.0 mm MagRobot (Primary Known Vel + Degraded Scan-Arc Dyn-4)
    # -----------------------------------------------------------------------
    t0 = perf_counter()
    z_hashes = {}
    if ZHOU_REF_JSONL.exists():
        for line in ZHOU_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("scene_hash"):
                z_hashes[(r["suite"], r["scenario"], int(r["seed"]))] = r["scene_hash"]

    z_jobs = []
    for grp, use_s2, v_ov in (
        ("V2_S1_S15", False, "known"),
        ("V2_S1_S2", True, "known"),
    ):
        for s0 in range(20000, 20100, 5):
            z_jobs.append(dict(suite="schema3", scenario="schema3", seeds=list(range(s0, s0 + 5)), group=grp, use_s2=use_s2, vel_override=v_ov, ckpt=str(a.ckpt)))
        for sc in STRESS_SUITE:
            for s0 in range(930000, 930064, 8):
                z_jobs.append(dict(suite="stress", scenario=sc, seeds=list(range(s0, s0 + 8)), group=grp, use_s2=use_s2, vel_override=v_ov, ckpt=str(a.ckpt)))
    # Degraded 2-frame LiDAR arc velocity on Dyn-4 for transparent comparison
    for sc in DYNAMIC_STRESS_KEYS:
        for s0 in range(930000, 930064, 8):
            z_jobs.append(dict(suite="stress", scenario=sc, seeds=list(range(s0, s0 + 8)), group="V2_S1_S2_scanarc", use_s2=True, vel_override="scan_arc", ckpt=str(a.ckpt)))

    print(f"[Suite 1 — Zhou MagRobot] Running 1,608 locked episodes on {a.workers} workers...", flush=True)
    z_rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        for ch in pool.map(_zhou_final_worker, z_jobs):
            z_rows.extend(ch)
    z_mism = sum(
        1 for r in z_rows
        if (r["suite"], r["scenario"], int(r["seed"])) in z_hashes
        and z_hashes[(r["suite"], r["scenario"], int(r["seed"]))] != r["scene_hash"]
    )
    z_matched = sum(1 for r in z_rows if (r["suite"], r["scenario"], int(r["seed"])) in z_hashes)
    with (a.out / "zhou_final.jsonl").open("w") as f:
        for r in z_rows:
            f.write(json.dumps(r) + "\n")

    z_sum = {"scene_hash_matched": z_matched, "scene_hash_mismatches": z_mism}
    print(f"\n=== Suite 1: Zhou 6mm MagRobot ({perf_counter()-t0:.1f}s | hash matched={z_matched}, mismatches={z_mism}) ===")
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        s3 = [r for r in z_rows if r["group"] == grp and r["suite"] == "schema3"]
        st = [r for r in z_rows if r["group"] == grp and r["suite"] == "stress"]
        st_dyn = [r for r in st if r["scenario"] in DYNAMIC_STRESS_KEYS]
        st_sta = [r for r in st if r["scenario"] in STATIC_STRESS_KEYS]
        per_sc = {
            sc: dict(
                sr=round(100.0 * np.mean([r["success"] for r in st if r["scenario"] == sc]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in st if r["scenario"] == sc]), 2),
            )
            for sc in STRESS_SUITE
        }
        z_sum[grp] = dict(
            schema3=dict(
                n=len(s3), sr=round(100.0 * np.mean([r["success"] for r in s3]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in s3]), 2),
                breach=round(100.0 * np.mean([r["breach"] for r in s3]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in s3]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in s3]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in s3])), 2),
            ),
            all9=dict(
                n=len(st), sr=round(100.0 * np.mean([r["success"] for r in st]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in st]), 2),
                dyn4_sr=round(100.0 * np.mean([r["success"] for r in st_dyn]), 2),
                dyn4_cr=round(100.0 * np.mean([r["collision"] for r in st_dyn]), 2),
                stat5_sr=round(100.0 * np.mean([r["success"] for r in st_sta]), 2),
                stat5_cr=round(100.0 * np.mean([r["collision"] for r in st_sta]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in st]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in st]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in st])), 2),
                per_scenario=per_sc,
            ),
        )
        print(f"  {grp:10s} | Schema-3: SR={z_sum[grp]['schema3']['sr']:5.2f}% CR={z_sum[grp]['schema3']['cr']:4.2f}% S2={z_sum[grp]['schema3']['s2']:4.1f}% p50={z_sum[grp]['schema3']['p50_ms']}ms")
        print(f"             | All-9   : SR={z_sum[grp]['all9']['sr']:5.2f}% CR={z_sum[grp]['all9']['cr']:4.2f}% (Dyn4={z_sum[grp]['all9']['dyn4_sr']:.1f}%/{z_sum[grp]['all9']['dyn4_cr']:.1f}%, Stat5={z_sum[grp]['all9']['stat5_sr']:.1f}%/{z_sum[grp]['all9']['stat5_cr']:.1f}%) large_dyn={per_sc['large_dyn']['sr']:.1f}%/{per_sc['large_dyn']['cr']:.1f}%")
    sa = [r for r in z_rows if r["group"] == "V2_S1_S2_scanarc"]
    z_sum["V2_S1_S2_scanarc_dyn4"] = dict(
        n=len(sa),
        dyn4_sr=round(100.0 * np.mean([r["success"] for r in sa]), 2),
        dyn4_cr=round(100.0 * np.mean([r["collision"] for r in sa]), 2),
        per_scenario={
            sc: dict(
                sr=round(100.0 * np.mean([r["success"] for r in sa if r["scenario"] == sc]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in sa if r["scenario"] == sc]), 2),
            )
            for sc in DYNAMIC_STRESS_KEYS
        },
    )
    print(f"  scan_arc   | Dyn-4   : SR={z_sum['V2_S1_S2_scanarc_dyn4']['dyn4_sr']:.2f}% CR={z_sum['V2_S1_S2_scanarc_dyn4']['dyn4_cr']:.2f}%")
    summary["zhou_magrobot"] = z_sum

    # -----------------------------------------------------------------------
    # 2. FleetWorld Limo & Scout (64+64) + Official V8.6 (4) with OnlinePlantID
    # -----------------------------------------------------------------------
    t1 = perf_counter()
    br_hashes = {}
    if BR_REF_JSONL.exists():
        for line in BR_REF_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("scene_hash"):
                br_hashes[(r["robot_key"], r["scenario"], int(r["seed"]))] = r["scene_hash"]
    f_pays = [make_fleet_scenario(rk, sc, sd) for rk in ("limo", "scout") for sc in SCENARIO_NAMES for sd in range(960000, 960016)]
    off_pays = [load_official_five_scenario(sc) for sc in OFFICIAL_FIVE_SCENES]
    f_jobs = []
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        for i in range(0, len(f_pays), 4):
            f_jobs.append(dict(ckpt=str(a.ckpt), group=grp, payloads=f_pays[i:i+4]))
        if grp == "V2_S1_S2":
            for op in off_pays:
                f_jobs.append(dict(ckpt=str(a.ckpt), group=grp, payloads=[op]))

    print(f"\n[Suite 2 — FleetWorld + OnlinePlantID] Running 260 locked scenes on {a.workers} workers...", flush=True)
    f_rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        for ch in pool.map(_fleet_final_worker, f_jobs):
            f_rows.extend(ch)
    f_mism = sum(
        1 for r in f_rows
        if (r["robot"], r["scenario"], int(r["seed"])) in br_hashes
        and br_hashes[(r["robot"], r["scenario"], int(r["seed"]))] != r["scene_hash"]
    )
    f_matched = sum(1 for r in f_rows if (r["robot"], r["scenario"], int(r["seed"])) in br_hashes)
    with (a.out / "fleet_final.jsonl").open("w") as f:
        for r in f_rows:
            f.write(json.dumps(r) + "\n")

    f_sum = {"scene_hash_matched": f_matched, "scene_hash_mismatches": f_mism}
    print(f"=== Suite 2: FleetWorld + OnlinePlantID ({perf_counter()-t1:.1f}s | hash matched={f_matched}, mismatches={f_mism}) ===")
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        f_sum[grp] = {}
        for rk in ("limo", "scout", "official_five"):
            sub = [r for r in f_rows if r["group"] == grp and r["robot"] == rk]
            if not sub:
                continue
            per_sc = {
                sc: dict(
                    strict=round(100.0 * np.mean([r["strict"] for r in sub if r["scenario"] == sc]), 2),
                    nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub if r["scenario"] == sc]), 2),
                    cr=round(100.0 * np.mean([r["collided"] for r in sub if r["scenario"] == sc]), 2),
                )
                for sc in sorted({r["scenario"] for r in sub})
            }
            f_sum[grp][rk] = dict(
                n=len(sub),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub]), 2),
                cr=round(100.0 * np.mean([r["collided"] for r in sub]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
                per_scenario=per_sc,
            )
            print(f"  {grp:10s} | {rk:13s}: Strict={f_sum[grp][rk]['strict']:5.2f}% NC={f_sum[grp][rk]['nocoll']:5.2f}% CR={f_sum[grp][rk]['cr']:4.2f}% S2={f_sum[grp][rk]['s2']:4.1f}% S15={f_sum[grp][rk]['s15']:4.1f}% p50={f_sum[grp][rk]['p50_ms']}ms")
    summary["fleet_online_id"] = f_sum

    # -----------------------------------------------------------------------
    # 3. Clearpath Jackal Official BARN-60 & DynaBARN-15 (Current-Vel Only)
    # -----------------------------------------------------------------------
    t2 = perf_counter()
    j_jobs = []
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        for w in _BARN_VAL_WORLDS:
            j_jobs.append(dict(suite="barn", world=w, seed=910000 + w, group=grp, ckpt=str(a.ckpt), barn_root=str(BARN_ROOT)))
        for w in _DYNA_VAL_WORLDS:
            for s in range(935000, 935005):
                j_jobs.append(dict(suite="dynabarn", world=w, seed=s, group=grp, ckpt=str(a.ckpt), barn_root=str(BARN_ROOT)))

    print(f"\n[Suite 3 — Jackal BARN-60 & DynaBARN-15] Running {len(j_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        j_rows = list(pool.map(_jackal_worker, j_jobs, chunksize=2))
    with (a.out / "jackal_final.jsonl").open("w") as f:
        for r in j_rows:
            f.write(json.dumps(r) + "\n")

    j_sum = {}
    print(f"=== Suite 3: Jackal Official BARN-60 & DynaBARN-15 ({perf_counter()-t2:.1f}s) ===")
    for suite in ("barn", "dynabarn"):
        j_sum[suite] = {}
        for grp in ("V2_S1_S15", "V2_S1_S2"):
            sub = [r for r in j_rows if r["suite"] == suite and r["group"] == grp]
            d = dict(
                n=len(sub),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub]), 2),
                cr=round(100.0 * np.mean([r["collided"] for r in sub]), 2),
                barn_score=round(float(np.mean([r["barn_score"] for r in sub])), 4) if suite == "barn" else 0.0,
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            )
            j_sum[suite][grp] = d
            bs = f" BScore={d['barn_score']:.4f}" if suite == "barn" else ""
            print(f"  {suite:8s} {grp:10s} | Strict={d['strict']:5.2f}% NC={d['nocoll']:5.2f}% CR={d['cr']:4.2f}%{bs} | S2={d['s2']:4.1f}% S15={d['s15']:4.1f}% | p50={d['p50_ms']}ms")
    summary["jackal_barn_dynabarn"] = j_sum

    # -----------------------------------------------------------------------
    # 4. IR-SIM Blind Corners & B4 Delay (V2_S1_S15 & V2_S1_S2)
    # -----------------------------------------------------------------------
    t3 = perf_counter()
    splits = tuple(HOLDOUTS.keys())
    profs = tuple(PROFILES)
    ir_jobs = []
    for grp in ("V2_S1_S15", "V2_S1_S2"):
        for s in range(730000, 730008):
            for sp in splits:
                for c in ("gate_bend", "gate_slalom", "gate_split"):
                    ir_jobs.append(dict(bucket="turns_visible", course=c, split=sp, seed=s, sensor="exact_visible", delay=0, profile=None, group=grp, ckpt=str(a.ckpt)))
        for s in range(740000, 740008):
            for sp in splits:
                for j_idx in range(3):
                    ir_jobs.append(dict(bucket="blind_rand_occ", course="blind_rand_occ", split=sp, seed=s + j_idx * 100, sensor="exact_visible", delay=0, profile=None, group=grp, ckpt=str(a.ckpt)))
        for idx_s, s in enumerate(range(735000, 735008)):
            for sp in splits:
                for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                    prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                    ir_jobs.append(dict(bucket="B4_delay_loss", course=c, split=sp, seed=s, sensor="exact_repaired", delay=2, profile=prof, group=grp, ckpt=str(a.ckpt)))

    print(f"\n[Suite 4 — IR-SIM Blind & Delay] Running {len(ir_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_ir_init) as pool:
        ir_rows = list(pool.map(_ir_v2_worker, ir_jobs, chunksize=4))
    with (a.out / "irsim_final.jsonl").open("w") as f:
        for r in ir_rows:
            f.write(json.dumps(r) + "\n")

    ir_sum = {}
    print(f"=== Suite 4: IR-SIM Blind Corners & B4 Delay ({perf_counter()-t3:.1f}s) ===")
    for bkt in ("turns_visible", "blind_rand_occ", "B4_delay_loss"):
        ir_sum[bkt] = {}
        for grp in ("V2_S1_S15", "V2_S1_S2"):
            sub = [r for r in ir_rows if r["bucket"] == bkt and r["group"] == grp]
            d = dict(
                n=len(sub),
                sr=round(100.0 * np.mean([r["outcome"] == "success" for r in sub]), 2),
                cr=round(100.0 * np.mean([r["outcome"] == "collision" for r in sub]), 2),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            )
            ir_sum[bkt][grp] = d
            print(f"  {bkt:15s} {grp:10s} | SR={d['sr']:5.2f}% CR={d['cr']:4.2f}% Strict={d['strict']:5.2f}% | S2={d['s2']:4.1f}% S15={d['s15']:4.1f}% | p50={d['p50_ms']}ms")
    summary["irsim_v2"] = ir_sum

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[ALL 4 T-RO SUITES COMPLETE] -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
