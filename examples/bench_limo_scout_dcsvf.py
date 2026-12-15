"""Locked-seed evaluator for Scale-Free DCSVF-VFG & Safe-PPO on AgileX Limo & Scout Mini.

Evaluates on the EXACT SAME `FleetWorld` continuous-time 0.01s + Lipschitz-refined
scenarios (`scene_hash`-verified against `bench_limo_scout_mppi_br.py`), running on
single isolated CPU cores (no GPU needed at deployment!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
from shapely.geometry import box
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    DriveParameters,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    ScaleFreeModalMPPI,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")


def robot_drive_and_fp(spec: dict) -> tuple[DriveParameters, PolygonFootprint, float, float]:
    """Build exact DriveParameters + normalized PolygonFootprint for any FleetWorld robot spec."""
    L = float(spec["length"])
    W = float(spec["width"])
    aspect = W / L
    if "vertices" in spec:
        vs = np.asarray(spec["vertices"], dtype=float) / L
        from shapely.geometry import Polygon
        fp = PolygonFootprint(Polygon(vs))
    else:
        fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
    av, aw = [float(x) for x in spec["acceleration"]]
    v_max = float(spec["v_max"])
    w_max = float(spec["w_max"])
    min_v_cmd = float(spec["v_min"]) / max(1e-6, v_max)
    # Match FleetWorld's 0.1s held-velocity bounded-acceleration contract
    phys = DriveParameters(
        length=L,
        v_max=v_max,
        omega_max=w_max,
        acceleration=av,
        braking=av,
        angular_acceleration=aw,
        linear_lag=0.04,
        angular_lag=0.04,
    )
    return phys, fp, aspect, min_v_cmd


def extract_fleet_dcsvf_obs(
    world,
    robot_idx: int,
    spec: dict,
    phys: DriveParameters,
    fp: PolygonFootprint,
    aspect: float,
    min_v_cmd: float,
    goal_w: np.ndarray,
    prev_u: np.ndarray,
    *,
    clearance_m: float = CLEARANCE + 0.02,
):
    """Build exact body-frame dense Observation and 32-ray DCSVF viability field from FleetWorld LiDAR."""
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

    field = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=min_v_cmd
    ).channels.astype(np.float32)
    return field, aux, d_model, nav_dense, dt_star


def _init_worker(backend: str):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure(backend)


def _eval_batch_worker(job: dict) -> list[dict]:
    group = job["group"]
    kind = job["kind"]
    ckpt_path = job["ckpt_path"]
    payloads = job["payloads"]
    horizon = int(job["horizon"])
    clearance_m = float(job["clearance_m"])

    fw_mod, _ = load_fleet_world_module()
    pol_u = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu") if ckpt_path else None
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
        mppi_cfg = ScaleFreeMPPIConfig(horizon=horizon, dt_star=0.24, n_samples=64, n_iters=2)
        ctrls = []
        cold_ctrls = []
        for idx in range(n_rob):
            c_seed = seed_ep + 1009 * idx
            if kind == "cold_mppi":
                ctrls.append(None)
                cold_ctrls.append(ScaleFreeModalMPPI(mppi_cfg, seed=c_seed))
            else:
                cold_ctrls.append(None)
                c_obj = UnifiedScaleFreeController(
                    pol_u if kind not in ("cold_guided", "analytic_guided") else None,
                    mppi_config=mppi_cfg,
                    seed=c_seed,
                    margin=0.055,
                    use_guidance=True,
                    use_warm_start=kind not in ("cold_guided", "analytic_guided"),
                    use_dyn_screen=True,
                    use_vor_gate=(kind == "vfg_full"),
                    use_learned_frontier=(kind == "vfg_full"),
                    enable_goal_lead=True,
                )
                c_obj.guidance = LocalGeodesicGuidance(grid_size=75, lookahead_L=2.6, enable_goal_lead=True)
                ctrls.append(c_obj)

        prev_us = [np.zeros(2, dtype=float) for _ in range(n_rob)]
        prev_seqs = [None for _ in range(n_rob)]
        max_steps = int(cfg["simulation"]["max_steps"])
        terminal = "time_limit"
        minimum_gap = initial_gap
        unresolved = False
        robot_ms = []
        s2_steps = 0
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
                field, aux, d_model, nav_dense, dt_star = extract_fleet_dcsvf_obs(
                    world, i, spec, phys, fp, aspect, min_v_cmd, goals[i], prev_us[i],
                    clearance_m=clearance_m,
                )
                obs_dict = {"field": field, "aux": aux}
                if kind == "vfg_s1_only":
                    chunk, _ = pol_u.propose_chunk(field, aux, min_linear_command=min_v_cmd)
                    u_norm = chunk[0]
                    used_s2 = False
                elif kind == "cold_mppi":
                    plan = cold_ctrls[i].solve(
                        d_model, fp, nav_dense, min_linear_command=min_v_cmd,
                        prev_u=prev_us[i], warm_start=prev_seqs[i], dt_sim_star=dt_star,
                    )
                    prev_seqs[i] = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
                    u_norm, _, _ = cold_ctrls[i].certify_action_with_brake(
                        d_model, fp, nav_dense, plan["action"],
                        dt_sim_star=dt_star, min_linear_command=min_v_cmd,
                    )
                    used_s2 = True
                else:
                    u_norm, used_s2 = ctrls[i].act(
                        obs_dict, d_model, fp, nav_dense,
                        aspect=aspect, min_linear_command=min_v_cmd,
                        prev_u=prev_us[i], dt_star=dt_star,
                        force_s2=(kind == "cold_guided"),
                    )
                ms = (perf_counter() - t0) * 1000.0
                robot_ms.append(ms)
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

        contact = (terminal == "collision")
        reached = (terminal == "arrival")
        violation = bool(minimum_gap < CLEARANCE - 1e-9)
        strict_arr = bool(reached and (not unresolved) and (not violation))

        out.append({
            "group": group,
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
            "goal_latched_count": int(world.goal_reached.sum()),
            "s2_rate": round(s2_steps / max(1, total_ctrl_steps), 4),
            "p50_ms": round(float(np.percentile(robot_ms, 50)), 3) if robot_ms else 0.0,
            "p95_ms": round(float(np.percentile(robot_ms, 95)), 3) if robot_ms else 0.0,
            "deadlines_missed_100ms": int(sum(x > 100.0 for x in robot_ms)),
            "deadlines_missed_50ms": int(sum(x > 50.0 for x in robot_ms)),
            "device": "cpu_1core",
        })
    return out


def main():
    p = argparse.ArgumentParser(description="Locked-seed DCSVF/Safe-PPO evaluator on AgileX Limo & Scout Mini")
    p.add_argument("--robots", nargs="+", choices=("limo", "scout", "official_five"), default=["limo", "scout"])
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIO_NAMES), default=list(SCENARIO_NAMES))
    p.add_argument("--seed-start", type=int, default=960000)
    p.add_argument("--n-trials", type=int, default=24)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--clearance-m", type=float, default=0.024, help="Planner safety margin (m) vs 0.02m strict env criterion")
    p.add_argument("--only-extra", action="store_true")
    p.add_argument("--extra", action="append", default=[], help="GROUP:KIND:CKPT_PATH")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--backend", choices=native.BACKENDS, default="compiled")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    payloads = []
    for rk in args.robots:
        if rk == "official_five":
            for sc in OFFICIAL_FIVE_SCENES:
                payloads.append(load_official_five_scenario(sc))
        else:
            for sc in args.scenarios:
                for s in range(args.seed_start, args.seed_start + args.n_trials):
                    payloads.append(make_fleet_scenario(rk, sc, s))

    models: list[tuple[str, str, str | None]] = []
    if not args.only_extra:
        models.append(("cold_mppi_64x2", "cold_mppi", None))
        models.append(("cold_guided_64x2", "cold_guided", None))
        for sd in (31, 47, 83):
            ck = str(REPO_ROOT / "runs" / "study" / "sr_unified" / f"vfg_gru_s{sd}.pt")
            models.append((f"vfg_s1_0shot_s{sd}", "vfg_s1_only", ck))
            models.append((f"dcsvf_vfg_0shot_s{sd}", "vfg_analytic", ck))

    for spec_str in args.extra:
        g, k, ck = spec_str.split(":", 2)
        models.append((g, k, ck if ck and ck != "none" else None))

    jobs = []
    for g, k, ck in models:
        chunks = [payloads[i : i + 4] for i in range(0, len(payloads), 4)]
        for ch in chunks:
            jobs.append(dict(
                group=g, kind=k, ckpt_path=ck, payloads=ch,
                horizon=args.horizon, clearance_m=args.clearance_m,
            ))

    t0 = perf_counter()
    print(f"[bench_limo_scout_dcsvf] Dispatching {len(jobs)} batches ({len(models)*len(payloads)} eps) across {args.workers} workers...", flush=True)
    all_recs = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.backend,)) as pool:
        for res in pool.map(_eval_batch_worker, jobs):
            all_recs.extend(res)
            if len(all_recs) % 128 == 0 or len(all_recs) == len(models) * len(payloads):
                print(f"  progress {len(all_recs)}/{len(models)*len(payloads)} ({perf_counter()-t0:.1f}s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ep_path = args.out / "episodes.jsonl"
    with ep_path.open("w", encoding="utf-8") as fh:
        for r in all_recs:
            fh.write(json.dumps(r) + "\n")

    # Quick console summary
    by_gr: dict[tuple[str, str], list[dict]] = {}
    for r in all_recs:
        by_gr.setdefault((r["group"], r["robot_key"]), []).append(r)
    for (g, rk), rows in sorted(by_gr.items()):
        sr_strict = 100.0 * np.mean([r["strict_arrival"] for r in rows])
        sr_nc = 100.0 * np.mean([r["no_contact_arrival"] for r in rows])
        cr = 100.0 * np.mean([r["collision"] for r in rows])
        s2 = 100.0 * np.mean([r["s2_rate"] for r in rows])
        p50 = float(np.median([r["p50_ms"] for r in rows]))
        print(f"  {rk:13s} | {g:26s} | strict={sr_strict:5.1f}% nc={sr_nc:5.1f}% CR={cr:4.1f}% S2={s2:4.1f}% p50={p50:4.2f}ms", flush=True)
    print(f"Saved -> {ep_path} ({perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
