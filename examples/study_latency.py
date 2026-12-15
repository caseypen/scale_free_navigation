"""Isolated single-process, single-thread latency benchmark for IR-SIM and components.

Run ONLY on an idle machine (no concurrent worker batches) to produce clean
single-step timing distributions and component breakdowns.
"""

import argparse
import csv
import gzip
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    HOLDOUTS,
    DCSVFFlowPolicy,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    native,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.online_id import BayesianDriveID, DelayAwareDriveID
from scale_free_nav.representation import far_polar_map, viability_field
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.evaluation import Planner, Trial
from scale_free_nav.study.field_policy import accepts, field_action
from scale_free_nav.study.risk import guard_action
from scale_free_nav.study.sensing import TrackSensor


def _stats(vals):
    arr = np.asarray(vals, dtype=float)
    return dict(
        n=int(len(arr)),
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        max_ms=float(np.max(arr)),
        over20=float(np.mean(arr > 20.0)),
    )


def budget_specs(bc):
    return [
        *((f"cold{n}", "cold", n, DEFAULT_CHECKPOINT) for n in (64, 256, 320, 384)),
        ("flow_gate", "s1_gate", 64, DEFAULT_CHECKPOINT),
        ("step1_gate", "step1_gate", 64, DEFAULT_CHECKPOINT),
        ("step2_gate", "step2_gate", 64, DEFAULT_CHECKPOINT),
        ("field_gate", "field_gate", 64, DEFAULT_CHECKPOINT),
        ("bc_gate", "s1_gate", 64, bc),
        ("hybrid", "hybrid", 64, DEFAULT_CHECKPOINT),
    ]


def bench_end_to_end(bc_ckpt: Path, logger=None, cost_only=False):
    """Run full closed-loop episodes strictly single-threaded on held-out seeds."""
    env = CapabilityEnv("lidar_vel")
    configs = [
        ("reflex", dict(policy="reflex", ckpt=DEFAULT_CHECKPOINT)),
        ("reflex+yield", dict(policy="reflex", guard="yield", ckpt=DEFAULT_CHECKPOINT)),
        ("dwa", dict(policy="dwa", ckpt=DEFAULT_CHECKPOINT)),
        ("field", dict(policy="field", ckpt=DEFAULT_CHECKPOINT)),
        ("s1_flow", dict(policy="s1", ckpt=DEFAULT_CHECKPOINT)),
        ("mode_flow", dict(policy="mode", ckpt=DEFAULT_CHECKPOINT)),
        ("mean16_flow", dict(policy="mean16", ckpt=DEFAULT_CHECKPOINT)),
        ("s1_bc", dict(policy="s1", ckpt=bc_ckpt)),
        ("s1_bc+yield", dict(policy="s1", guard="yield", ckpt=bc_ckpt)),
        (
            "cold_24x1",
            dict(policy="cold", samples=24, iterations=1, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "warm_24x1_flow",
            dict(policy="warm", samples=24, iterations=1, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "hybrid_24x1_flow",
            dict(policy="hybrid", samples=24, iterations=1, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "field_gate_24x1",
            dict(
                policy="field_gate", samples=24, iterations=1, ckpt=DEFAULT_CHECKPOINT
            ),
        ),
        (
            "s1_gate_24x1_flow",
            dict(policy="s1_gate", samples=24, iterations=1, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "s1_gate_24x1_bc",
            dict(policy="s1_gate", samples=24, iterations=1, ckpt=bc_ckpt),
        ),
        (
            "cold_64x2",
            dict(policy="cold", samples=64, iterations=2, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "warm_64x2_flow",
            dict(policy="warm", samples=64, iterations=2, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "hybrid_64x2_flow",
            dict(policy="hybrid", samples=64, iterations=2, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "hybrid_64x2_bc",
            dict(policy="hybrid", samples=64, iterations=2, ckpt=bc_ckpt),
        ),
        (
            "field_gate_64x2",
            dict(
                policy="field_gate", samples=64, iterations=2, ckpt=DEFAULT_CHECKPOINT
            ),
        ),
        (
            "s1_gate_64x2_flow",
            dict(policy="s1_gate", samples=64, iterations=2, ckpt=DEFAULT_CHECKPOINT),
        ),
        (
            "s1_gate_64x2_bc",
            dict(policy="s1_gate", samples=64, iterations=2, ckpt=bc_ckpt),
        ),
    ]
    # Fixed held-out mix: straight crossing, static clutter, dynamic clutter, slalom turn
    scenarios = [
        ("crossing", "visible", 820100),
        ("barn_static", "visible", 820100),
        ("dyna_barn_mixed", "visible", 820100),
        ("gate_slalom", "tracked", 820200),
    ]
    if cost_only:
        configs = [
            (label, dict(policy=policy, samples=n, ckpt=ckpt))
            for label, policy, n, ckpt in budget_specs(bc_ckpt)
        ]
        scenarios = [
            (
                course,
                "exact_tracked" if course.startswith("gate_") else "exact_visible",
                868000,
            )
            for course in (
                "gate_bend",
                "gate_split",
                "gate_slalom",
                "fast_cut_in",
                "right_angle",
                "dyna_barn_mixed",
            )
        ]
    splits = list(HOLDOUTS)
    results = {}
    try:
        for label, spec in configs:
            step_ms = []
            s2_steps = 0
            total_steps = 0
            succ = 0
            n_ep = 0
            # Warmup 1 episode (unmeasured)
            w_trial = Trial(
                course="crossing",
                split=splits[0],
                seed=716900,
                policy=spec["policy"],
                sensor="visible",
                samples=spec.get("samples", 64),
                iterations=spec.get("iterations", 2),
                guard=spec.get("guard", "none"),
            )
            env.reset(
                seed=w_trial.seed,
                options={"course": w_trial.course, "split": w_trial.split},
            )
            w_planner = Planner(w_trial, str(spec["ckpt"]))
            for _ in range(5):
                inner = env._episode
                nav = inner.navigation_observation()
                act, _ = w_planner.act(inner, nav, inner.drive.model)
                _, _, t1, t2, _ = env.step(act)
                if t1 or t2:
                    break

            for course, sensor_name, seed in scenarios:
                for split in splits:
                    trial = Trial(
                        course=course,
                        split=split,
                        seed=seed,
                        policy=spec["policy"],
                        sensor=sensor_name,
                        samples=spec.get("samples", 64),
                        iterations=spec.get("iterations", 2),
                        guard=spec.get("guard", "none"),
                    )
                    env.reset(
                        seed=trial.seed,
                        options={"course": trial.course, "split": trial.split},
                    )
                    inner = env._episode
                    planner = Planner(trial, str(spec["ckpt"]))
                    sensor = TrackSensor(trial.sensor, 0, trial.seed)
                    while True:
                        raw = inner.navigation_observation()
                        nav = sensor.observe(inner, raw)
                        model = inner.drive.model
                        t0 = perf_counter()
                        action, used = planner.act(inner, nav, model)
                        if trial.guard != "none":
                            action, _ = guard_action(
                                trial.guard,
                                action,
                                nav,
                                model,
                                inner.footprint_width,
                                inner.dt,
                                inner.min_linear_command,
                            )
                        step_ms.append((perf_counter() - t0) * 1000.0)
                        if logger is not None:
                            logger.writerow(
                                [
                                    label,
                                    course,
                                    split,
                                    seed,
                                    inner._steps,
                                    len(nav.points),
                                    int(used),
                                    *action,
                                    step_ms[-1],
                                ]
                            )
                        s2_steps += int(used)
                        total_steps += 1
                        _, _, term, trunc, info = env.step(action)
                        if term or trunc:
                            succ += int(bool(info["is_success"]))
                            n_ep += 1
                            break
            results[label] = dict(
                **_stats(step_ms),
                episodes=n_ep,
                success_rate=succ / max(1, n_ep),
                s2_rate=s2_steps / max(1, total_steps),
            )
            print(
                f"{label:20s} p50={results[label]['p50_ms']:6.2f}ms "
                f"p95={results[label]['p95_ms']:6.2f}ms "
                f"mean={results[label]['mean_ms']:6.2f}ms "
                f"s2={results[label]['s2_rate'] * 100:5.1f}% "
                f"(n={results[label]['n']})",
                flush=True,
            )
    finally:
        env.close()
    return results


def bench_components(bc_ckpt: Path, n_iters: int = 300):
    """Micro-benchmark each pipeline stage on a realistic dynamic observation."""
    env = CapabilityEnv("lidar_vel")
    try:
        env.reset(
            seed=820100,
            options={"course": "dyna_barn_mixed", "split": next(iter(HOLDOUTS))},
        )
        inner = env._episode
        for _ in range(5):
            env.step(np.array([0.6, 0.0]))
        nav = inner.navigation_observation()
        model = inner.drive.model
        fp = inner.footprint
        aspect = inner.footprint_width
        dt = inner.dt
        prev = inner.previous
        vmin = inner.min_linear_command

        flow = DCSVFFlowPolicy.load(DEFAULT_CHECKPOINT)
        bc = DCSVFFlowPolicy.load(bc_ckpt)
        mppi_low = ScaleFreeModalMPPI(
            ScaleFreeMPPIConfig(horizon=8, n_samples=24, n_iters=1), seed=7
        )
        mppi_std = ScaleFreeModalMPPI(
            ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2), seed=7
        )
        obs = network_input(nav, model, fp, aspect, dt, prev, vmin)
        bid = BayesianDriveID(model)
        did = DelayAwareDriveID(model)
        gen = torch.Generator().manual_seed(7)

        def measure(fn, warmup=20):
            for _ in range(warmup):
                fn()
            times = []
            for _ in range(n_iters):
                t0 = perf_counter()
                fn()
                times.append((perf_counter() - t0) * 1000.0)
            return _stats(times)

        out = {
            "viability_field_11x11": measure(
                lambda: viability_field(
                    model,
                    fp,
                    nav,
                    steps_per_phase=12,
                    terminal_hold=0.5,
                    min_linear_command=vmin,
                )
            ),
            "far_polar_map": measure(lambda: far_polar_map(nav)),
            "field_action_argmax": measure(
                lambda: field_action(obs["field"], model.turn, nav, prev, vmin)
            ),
            "field_accepts_gate": measure(
                lambda: accepts(obs["field"], np.array([0.6, 0.0]), nav)
            ),
            "flow_1sample_4ode": measure(
                lambda: flow.sample_chunks(
                    obs["field"],
                    obs["aux"],
                    obs_polar=obs["polar"],
                    min_linear_command=vmin,
                    n_ode_steps=4,
                    n_samples=1,
                    generator=gen,
                )
            ),
            "flow_16sample_4ode": measure(
                lambda: flow.sample_chunks(
                    obs["field"],
                    obs["aux"],
                    obs_polar=obs["polar"],
                    min_linear_command=vmin,
                    n_ode_steps=4,
                    n_samples=16,
                    generator=gen,
                )
            ),
            "bc_1sample": measure(
                lambda: bc.sample_chunks(
                    obs["field"],
                    obs["aux"],
                    obs_polar=obs["polar"],
                    min_linear_command=vmin,
                    n_ode_steps=4,
                    n_samples=1,
                    generator=gen,
                )
            ),
            "mppi_solve_24x1": measure(
                lambda: mppi_low.solve(
                    model, fp, nav, prev_u=prev, min_linear_command=vmin, dt_sim_star=dt
                ),
                warmup=10,
            ),
            "mppi_solve_64x2": measure(
                lambda: mppi_std.solve(
                    model, fp, nav, prev_u=prev, min_linear_command=vmin, dt_sim_star=dt
                ),
                warmup=10,
            ),
            "guard_yield": measure(
                lambda: guard_action(
                    "yield", np.array([0.8, 0.0]), nav, model, aspect, dt, vmin
                )
            ),
            "bayesian_id_update": measure(
                lambda: bid.update(
                    np.array([0.5, 0.1]),
                    np.array([0.8, -0.2]),
                    np.array([0.6, 0.0]),
                    dt,
                )
            ),
            "delay_id_update": measure(
                lambda: did.update(
                    np.array([0.5, 0.1]),
                    np.array([0.8, -0.2]),
                    np.array([0.6, 0.0]),
                    dt,
                )
            ),
        }
        print("\n=== COMPONENT BREAKDOWN ===", flush=True)
        for k, v in out.items():
            print(
                f"{k:24s} p50={v['p50_ms']:6.3f}ms p95={v['p95_ms']:6.3f}ms mean={v['mean_ms']:6.3f}ms",
                flush=True,
            )
        return out
    finally:
        env.close()


def bench_magrobot(bc_ckpt: Path):
    """Single-thread isolated latency on MagRobotNavGym (dynamic, 3 seeds)."""
    import random

    from scale_free_nav.envs.magrobot_env import (
        FlowMicroController,
        make_magrobot_stress_env,
    )

    specs = [
        ("mag_dwa", dict(kind="dwa_known", ckpt=None, use_s2=False)),
        ("mag_field", dict(kind="field", ckpt=None, use_s2=False)),
        ("mag_s1_flow", dict(kind="flow", ckpt=DEFAULT_CHECKPOINT, use_s2=False)),
        ("mag_s1_bc", dict(kind="flow", ckpt=bc_ckpt, use_s2=False)),
        ("mag_cold_64x2", dict(kind="cold_mppi", ckpt=None, use_s2=True)),
        ("mag_hybrid_64x2", dict(kind="flow", ckpt=DEFAULT_CHECKPOINT, use_s2=True)),
        (
            "mag_s1_gate_flow",
            dict(kind="s1_gate", ckpt=DEFAULT_CHECKPOINT, use_s2=True),
        ),
        ("mag_s1_gate_bc", dict(kind="s1_gate", ckpt=bc_ckpt, use_s2=True)),
        ("mag_field_gate", dict(kind="field_gate", ckpt=None, use_s2=True)),
    ]
    out = {}
    print("\n=== MAGROBOT SINGLE-THREAD LATENCY ===", flush=True)
    for label, sp in specs:
        step_ms = []
        s2_steps = 0
        total_steps = 0
        for seed in (840000, 840001, 840002):
            np.random.seed(seed)
            env = make_magrobot_stress_env(is_static=False)
            ctrl = FlowMicroController(
                sp["ckpt"],
                kind=sp["kind"],
                use_system2=sp["use_s2"],
                vel_mode="known",
                seed=seed,
                matched_screen=True,
            )
            try:
                random.seed(seed)
                obs, _ = env.reset(seed=seed, obstacle_num=10, dynamic_goal=False)
                for step_i in range(min(80, env.max_episode_steps)):
                    t0 = perf_counter()
                    act = ctrl.predict(obs, env)
                    dt_ms = (perf_counter() - t0) * 1000.0
                    if step_i >= 3:  # discard warmup
                        step_ms.append(dt_ms)
                    obs, _, term, trunc, _ = env.step(act)
                    total_steps += 1
                    if term or trunc:
                        break
                if ctrl.ctrl is not None:
                    s2_steps += ctrl.ctrl.s2_triggers
            finally:
                env.close()
        out[label] = dict(
            **_stats(step_ms),
            s2_rate=(
                1.0
                if sp["kind"] == "cold_mppi"
                else (
                    s2_steps / max(1, total_steps)
                    if sp["kind"] in ("flow", "s1_gate", "field_gate") and sp["use_s2"]
                    else 0.0
                )
            ),
        )
        print(
            f"{label:20s} p50={out[label]['p50_ms']:6.2f}ms "
            f"p95={out[label]['p95_ms']:6.2f}ms "
            f"mean={out[label]['mean_ms']:6.2f}ms "
            f"s2={out[label]['s2_rate'] * 100:5.1f}% (n={out[label]['n']})",
            flush=True,
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bc-ckpt", type=Path, default=Path("runs/study/ft_bc/s31.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/study/latency_iso"))
    p.add_argument("--iters", type=int, default=300)
    p.add_argument(
        "--mag-only", action="store_true", help="Only measure the magnetic simulator"
    )
    p.add_argument("--backend", choices=native.BACKENDS, default="reference")
    p.add_argument("--cost-only", action="store_true")
    a = p.parse_args()
    if a.cost_only and a.mag_only:
        p.error("Choose one cohort")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "summary.json").exists():
        p.error("Choose a fresh output directory for timing")
    native.configure(a.backend)
    if a.mag_only:
        payload = dict(
            meta=dict(
                backend=a.backend,
                affinity=sorted(os.sched_getaffinity(0)),
                torch=torch.__version__,
                torch_threads=torch.get_num_threads(),
            ),
            magrobot=bench_magrobot(a.bc_ckpt),
        )
        (a.out / "summary.json").write_text(json.dumps(payload, indent=2))
        return
    with gzip.open(a.out / "steps.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "course",
                "split",
                "seed",
                "step",
                "rays",
                "used_s2",
                "v",
                "w",
                "milliseconds",
            ]
        )
        end_to_end = bench_end_to_end(a.bc_ckpt, writer, a.cost_only)
    payload = dict(
        meta=dict(
            backend=a.backend,
            affinity=sorted(os.sched_getaffinity(0)),
            component_iterations=0 if a.cost_only else a.iters,
            exact_sensor=a.cost_only,
            machine=platform.machine(),
            processor=platform.processor(),
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            torch_threads=torch.get_num_threads(),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
            mkl_num_threads=os.environ.get("MKL_NUM_THREADS"),
            openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        ),
        end_to_end=end_to_end,
        components={} if a.cost_only else bench_components(a.bc_ckpt, a.iters),
    )
    (a.out / "summary.json").write_text(json.dumps(payload, indent=2))
    print(f"Wrote {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
