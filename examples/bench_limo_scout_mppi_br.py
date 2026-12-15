"""Locked-seed evaluator for native MPPI-BR baselines on AgileX Limo & Scout Mini.

Runs unmodified `br2_navigation (V8.6)` controllers (`author_analytic` = official
Barrier-Rate MPPI, `proposed` = EXACT Whole-Footprint MPPI-BR V8.6, `mppi_balanced`
= EXACT-MPPI V8.4) under the `jax-gpu` environment on exact `FleetWorld` continuous-time
0.01s + Lipschitz-refined physics.

Usage (in jax-gpu conda env):
  BR_MPPI_ROOT=$HOME/br-mppi $HOME/miniconda3/envs/jax-gpu/bin/python \
      examples/bench_limo_scout_mppi_br.py --robots limo scout --methods author_analytic proposed \
      --n-trials 24 --out runs/limo_scout_mppi_br
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import importlib
import importlib.util
import json
import os
os.environ["JAX_ENABLE_X64"] = "true"
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.fleet_scenarios import (
    BEAMS,
    CLEARANCE,
    DEFAULT_V86_ROOT,
    DT,
    HardwareMismatchPlant,
    OFFICIAL_FIVE_SCENES,
    SCENARIO_NAMES,
    load_official_five_scenario,
    make_fleet_scenario,
)

V86_PACKAGE = "br2_navigation_v86"
OBS_FIELDS = (
    "points", "velocities", "mask", "ids", "coverage_radius", "acceleration",
    "speed_bound", "velocity_error", "position_error",
)


def _import_v86_module(name: str):
    if V86_PACKAGE not in sys.modules:
        core = DEFAULT_V86_ROOT.parents[1]
        sys.path[:0] = [str(core), str(core.parent / "ir-sim_mppi")]
        spec = importlib.util.spec_from_file_location(
            V86_PACKAGE,
            DEFAULT_V86_ROOT / "__init__.py",
            submodule_search_locations=[str(DEFAULT_V86_ROOT)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[V86_PACKAGE] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module(f"{V86_PACKAGE}.{name}")


def _component_model(vertices: np.ndarray) -> str:
    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    canonical = np.round(np.roll(vertices, -start, axis=0), 12).astype("<f8")
    return sha256(canonical.tobytes()).hexdigest()[:20]


def _local_plan(route: np.ndarray, pose: np.ndarray) -> np.ndarray:
    d = route[:, :2] - pose[:2]
    nearest = int(np.argmin(np.sum(d * d, axis=1)))
    idx = np.minimum(nearest + np.arange(30), len(route) - 1)
    return route[idx]


def run_single_episode(
    payload: dict,
    method: str,
    *,
    reference_mppi: dict,
    controller_mod,
    fleet_world_cls,
    body_components_fn,
) -> dict:
    cfg = deepcopy(payload["cfg"])
    hw_mismatch = payload["hw_mismatch"]
    seed_ep = int(payload["seed"])
    world = fleet_world_cls(cfg)
    plant = HardwareMismatchPlant(cfg["robots"], hw_mismatch)
    initial_gap = float(np.min(world.minimum_gap))
    goals = np.asarray(cfg["goals"], dtype=float)
    routes = [np.linspace(start, goal, 120) for start, goal in zip(world.poses, goals)]

    controls = []
    for index, (robot, goal) in enumerate(zip(cfg["robots"], goals)):
        c_seed = seed_ep + 1009 * index
        linear, angular = robot["acceleration"]
        mapping = deepcopy(reference_mppi)
        mapping.update(
            seed=10000 + (c_seed % 100000),
            vx_min=robot["v_min"],
            vx_max=robot["v_max"],
            wz_max=robot["w_max"],
            ax_min=-linear,
            ax_max=linear,
            az_max=angular,
            max_obs_num=BEAMS,
        )
        mapping["V8"].update(
            command_delta=[linear * DT, angular * DT],
            actual_acceleration=[linear, angular],
            clearance=CLEARANCE,
        )
        parts = body_components_fn(robot)
        model_name = _component_model(parts[0])
        legacy = controller_mod.make_legacy(mapping, parts)
        ctrl = controller_mod.Trial(method, legacy, goal=goal, seed=c_seed % 100000, model_name=model_name)
        controls.append(ctrl)

    max_steps = int(cfg["simulation"]["max_steps"])
    terminal = "time_limit"
    minimum_gap = initial_gap
    unresolved = False
    robot_ms = []
    step_executed = 0

    for step in range(max_steps):
        step_executed = step + 1
        poses, actual = world.poses.copy(), world.actual.copy()
        start_t = world.time
        obs_list = []
        for idx in range(len(controls)):
            data = world.observe(idx)
            vals = {f: data[f] for f in OBS_FIELDS}
            vals["velocity_error"] = vals["velocity_error"] + DT * vals["acceleration"]
            obs_list.append(controller_mod.make_obstacles(**vals, timestamp=world.time))

        plans = (
            [_local_plan(r, p) for r, p in zip(routes, poses)]
            if method == "mppi_balanced"
            else [None] * len(poses)
        )

        nom_cmds = []
        for ctrl, pose, speed, packet, plan, latched in zip(
            controls, poses, actual, obs_list, plans, world.goal_reached
        ):
            t0 = perf_counter()
            decision = ctrl.step(pose, speed, packet, start_t, plan=plan, latched=bool(latched))
            ms = (perf_counter() - t0) * 1000.0
            if not decision.get("cold", step == 0):
                robot_ms.append(ms)
            nom_cmds.append(decision["command"])

        phys_cmds = plant.apply(actual, np.asarray(nom_cmds, dtype=float))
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

    return {
        "group": method,
        "robot_key": payload["robot_key"],
        "scenario": payload["scenario"],
        "seed": seed_ep,
        "scene_hash": payload["scene_hash"],
        "n_robots": len(controls),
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
        "s2_rate": 1.0,
        "p50_ms": round(float(np.percentile(robot_ms, 50)), 3) if robot_ms else 0.0,
        "p95_ms": round(float(np.percentile(robot_ms, 95)), 3) if robot_ms else 0.0,
        "deadlines_missed_100ms": int(sum(x > 100.0 for x in robot_ms)),
        "deadlines_missed_50ms": int(sum(x > 50.0 for x in robot_ms)),
        "device": "gpu_jax",
    }


def main():
    p = argparse.ArgumentParser(description="Locked-seed MPPI-BR evaluator on AgileX Limo & Scout Mini")
    p.add_argument("--robots", nargs="+", choices=("limo", "scout", "official_five"), default=["limo", "scout"])
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIO_NAMES), default=list(SCENARIO_NAMES))
    p.add_argument("--methods", nargs="+", choices=("author_analytic", "proposed", "mppi_balanced"), default=["author_analytic", "proposed"])
    p.add_argument("--seed-start", type=int, default=960000)
    p.add_argument("--n-trials", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    os.environ.setdefault("BR_MPPI_ROOT", str(Path.home() / "br-mppi"))
    _import_v86_module("planner").bind_author_checkout(Path(os.environ["BR_MPPI_ROOT"]))
    controller_mod = _import_v86_module("controller")
    fw_mod = _import_v86_module("benchmarks._fleet_world")
    fg_mod = _import_v86_module("benchmarks._fleet_geometry")
    assets_mod = _import_v86_module("benchmarks.assets")
    ref_mppi = json.loads((assets_mod.FIVE_SCENE_DIR / "old_t_initial.json").read_text(encoding="utf-8"))["effective_planner"]["MPPI"]

    payloads = []
    for rk in args.robots:
        if rk == "official_five":
            for sc in OFFICIAL_FIVE_SCENES:
                payloads.append(load_official_five_scenario(sc))
        else:
            for sc in args.scenarios:
                for s in range(args.seed_start, args.seed_start + args.n_trials):
                    payloads.append(make_fleet_scenario(rk, sc, s))

    args.out.mkdir(parents=True, exist_ok=True)
    ep_path = args.out / "episodes.jsonl"

    # Resume support: skip already completed (group, robot_key, scenario, seed)
    done_keys = set()
    if ep_path.is_file():
        for line in ep_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_keys.add((r["group"], r["robot_key"], r["scenario"], int(r["seed"])))

    total_jobs = len(args.methods) * len(payloads)
    t_all = perf_counter()
    completed = 0
    with ep_path.open("a", encoding="utf-8") as fh:
        for method in args.methods:
            for pay in payloads:
                key = (method, pay["robot_key"], pay["scenario"], int(pay["seed"]))
                completed += 1
                if key in done_keys:
                    continue
                rec = run_single_episode(
                    pay,
                    method,
                    reference_mppi=ref_mppi,
                    controller_mod=controller_mod,
                    fleet_world_cls=fw_mod.FleetWorld,
                    body_components_fn=fg_mod.body_components,
                )
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if completed % 8 == 0 or completed == total_jobs:
                    print(
                        f"[{method}] {completed}/{total_jobs} | {pay['robot_key']}/{pay['scenario']} "
                        f"s={pay['seed']} -> {rec['terminal']} strict={rec['strict_arrival']} "
                        f"gap={rec['gap_m']:.3f}m t={rec['elapsed_s']:.1f}s p50={rec['p50_ms']:.1f}ms "
                        f"wall={perf_counter()-t_all:.1f}s",
                        flush=True,
                    )

    print(f"Finished MPPI-BR eval -> {ep_path} ({perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
