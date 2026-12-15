"""Matched magnetic simulator trials, with fresh environments and tracker velocities."""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scale_free_nav import DEFAULT_CHECKPOINT, native
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    extract_scan,
    local_estimator,
    make_magrobot_stress_env,
)
from scale_free_nav.study.ledger import ordered_log

SCENES = {
    "static": dict(is_static=True),
    "dynamic": dict(is_static=False),
    "dynamic_goal": dict(is_static=False, dynamic_goal=True),
    "lag": dict(is_static=False, delay=0.2),
    "large": dict(is_static=False, robot_scale=1.5),
}


LOCAL = ("none", "scan_diff", "scan_uniform", "scan_odom", "scan_arc")


class VelocityAudit:
    """Passive error on identical streams, pooled sums for each episode and mask."""

    def __init__(self):
        self.estimators = {name: local_estimator(name) for name in LOCAL}
        self.stats = {}

    def observe(self, env):
        _, truth, *_ = extract_scan(env, 96, "known")
        moving = np.linalg.norm(truth, axis=1) > 0.05
        for name, est in self.estimators.items():
            _, pred, *_ = extract_scan(env, 96, name, est)
            for label, mask in (("moving", moving), ("other", ~moving)):
                error = np.linalg.norm(pred[mask] - truth[mask], axis=1)
                key = name + "_" + label
                sums = self.stats.setdefault(key, [0, 0.0, 0.0])
                sums[0] += len(error)
                sums[1] += float(error.sum())
                sums[2] += float(np.sum(error**2))


def worker(job):
    case, ckpt, audit, transfer = job
    recorder = (
        VelocityAudit()
        if audit and case["sensor"] == "known" and case["policy"] == "cold"
        else None
    )
    scene = SCENES[case["course"]]
    np.random.seed(case["seed"])
    env = make_magrobot_stress_env(**scene)
    pol = case["policy"]
    kind = {
        "cold": "cold_mppi",
        "field": "field",
        "dwa": "dwa_known",
        "s1_gate": "s1_gate",
        "field_gate": "field_gate",
        "s1_dense": "s1_dense",
        "progress_gate": "progress_gate",
        "analytic_progress_gate": "analytic_progress_gate",
        "field_dense": "field_dense",
        "vfg_full": "vfg_full",
        "vfg_analytic": "vfg_analytic",
        "vfg_no_guide": "vfg_no_guide",
        "vfg_s1_only": "vfg_s1_only",
        "analytic_guided": "analytic_guided",
        "cold_guided": "cold_guided",
    }.get(pol, "flow")
    ctrl = FlowMicroController(
        ckpt if kind in ("flow", "s1_gate", "s1_dense", "progress_gate", "vfg_full", "vfg_analytic", "vfg_no_guide", "vfg_s1_only") else None,
        kind=kind,
        use_system2=pol != "s1",
        vel_mode=case["sensor"],
        seed=case["seed"],
        matched_screen=True,
        transfer=transfer,
    )
    try:
        # Python's random is used by the placement fallback after 100 failures.
        random.seed(case["seed"])
        obs, _ = env.reset(
            seed=case["seed"], obstacle_num=10, dynamic_goal=env.dynamic_goal
        )
        # Match initial configurations, not just seeds. The native sampler
        # can switch to an unseeded fallback if placement takes too many tries.
        layout = [env.robot.x, env.robot.y, env.robot.yaw, env.goal.x, env.goal.y]
        for b in env.obstacles:
            layout.extend([b.x, b.y, b.yaw, b.radius])
        scene_hash = sha256(np.asarray(layout, dtype="<f8").tobytes()).hexdigest()
        gap = float("inf")
        moving_steps = 0
        ms = []
        for _ in range(env.max_episode_steps):
            if recorder:
                recorder.observe(env)
            start = perf_counter()
            action = ctrl.predict(obs, env)
            ms.append((perf_counter() - start) * 1000)
            moving_steps += int(any(np.hypot(b.vx, b.vy) > 1e-6 for b in env.obstacles))
            obs, _, term, trunc, info = env.step(action)
            gap = min(gap, float(np.min(env.laser_data - env.rectangle_robot_scan)))
            if term or trunc:
                break
        # MagRobotNavigationSimEnv's collision indicator is 'truncated' (not TimeLimit).
        outcome = (
            "collision" if trunc else "success" if info["is_success"] else "timeout"
        )
        return dict(
            **case,
            **({"velocity_errors": recorder.stats} if recorder else {}),
            scene_hash=scene_hash,
            outcome=outcome,
            steps=len(ms),
            dt=env.dt,
            length_mm=env.robot_length,
            safety_gap_mm=env.safe_dist,
            moving_steps=moving_steps,
            time_s=len(ms) * env.dt,
            min_ray_gap_mm=gap,
            p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            total_ms=sum(ms),
            s2_steps=(
                ctrl.ctrl.s2_triggers
                if ctrl.ctrl
                else (len(ms) if case["policy"] == "cold" else 0)
            ),
        )
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--courses", nargs="+", choices=list(SCENES), default=["dynamic"])
    p.add_argument(
        "--policies",
        nargs="+",
        choices=(
            "s1",
            "hybrid",
            "cold",
            "field",
            "dwa",
            "s1_gate",
            "field_gate",
            "s1_dense",
            "field_dense",
            "progress_gate",
            "analytic_progress_gate",
            "vfg_full",
            "vfg_analytic",
            "vfg_no_guide",
            "vfg_s1_only",
            "analytic_guided",
            "cold_guided",
        ),
        default=["s1", "hybrid"],
    )
    p.add_argument(
        "--sensors",
        nargs="+",
        choices=("known", *LOCAL),
        default=["known"],
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--backend",
        choices=native.BACKENDS,
        default=None,
        help="Optional geometry and rollout acceleration, default reference",
    )
    p.add_argument("--audit-velocity", action="store_true")
    p.add_argument(
        "--transfer",
        action="store_true",
        help="Use a common 0.075L planning clearance floor",
    )
    a = p.parse_args()
    transfer = a.transfer
    if not transfer:
        vars(a).pop("transfer")
    audit = a.audit_velocity
    if not audit:
        vars(a).pop("audit_velocity")
    native.configure(a.backend or "reference")
    resume = vars(a).pop("resume")
    if min(a.n, a.workers) < 1:
        p.error("Use positive counts")
    torch.set_num_threads(1)
    cases = [
        dict(seed=i, course=c, policy=k, sensor=s)
        for i, c, k, s in product(
            range(a.start, a.start + a.n), a.courses, a.policies, a.sensors
        )
    ]
    meta = dict(
        **vars(a),
        count=len(cases),
        matched_screen=True,
        seed_fallback=True,
        sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    start = perf_counter()
    with ordered_log(a.out, meta, cases, resume) as (offset, append):
        with ProcessPoolExecutor(
            a.workers,
            initializer=native.configure,
            initargs=(a.backend or "reference",),
        ) as pool:
            for n, r in enumerate(
                pool.map(
                    worker, [(c, str(a.ckpt), audit, transfer) for c in cases[offset:]]
                ),
                offset + 1,
            ):
                append(r)
                if n % 20 == 0 or n == len(cases):
                    print(
                        f"{n}/{len(cases)} elapsed={perf_counter() - start:.1f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
