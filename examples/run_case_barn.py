"""Case 3: Official Jackal BARN-10 & DynaBARN-60 Benchmark (Exact BR-V8.6 Parity).

Official BARN/DynaBARN world files (~271 MB) are NOT bundled in this repository.
Point `--barn-root` (or env var `BARN_ROOT`) to your local official BARN/DynaBARN
directory (see `simulators/barn_loader/README.md`).

Usage:
  export BARN_ROOT=/path/to/barn_official
  python examples/run_case_barn.py --suite both --mppi-horizon 12 --workers 8
  python examples/run_case_barn.py --suite dynabarn --kind cold_mppi --mppi-horizon 12
  python examples/run_case_barn.py --suite barn --pure-s1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from shapely.geometry import box
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    DCSVFFlowPolicy,
    DriveParameters,
    FlowMPPIController,
    Observation,
    PhysicalDWA,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    ensure_simulators_on_path,
    far_polar_map,
    resolve_barn_root,
    viability_field,
)

ensure_simulators_on_path()
from barn_loader import _barn_world as bw, _dyna_world as dw  # noqa: E402
from scale_free_nav.study.field_policy import FieldGateController
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

_VFG_KINDS = ("vfg_full", "vfg_analytic", "vfg_no_guide", "vfg_s1_only", "analytic_guided", "cold_guided")  # noqa: E402


_FULL_CIRCLE_HALF = np.pi * (1.0 - 1.0 / bw.BEAM_COUNT)
_JACKAL_ASPECT = bw.BODY_WIDTH / bw.BODY_LENGTH  # 0.33 / 0.42 = 0.7857
_JACKAL_FP_NORM = PolygonFootprint(box(-0.5, -_JACKAL_ASPECT / 2.0, 0.5, _JACKAL_ASPECT / 2.0))
_JACKAL_DRIVE_PHYS = DriveParameters(
    length=bw.BODY_LENGTH,          # 0.42 m
    v_max=bw.FORWARD_SPEED,         # 2.0 m/s
    omega_max=bw.MAX_YAW_SPEED,     # 1.57 rad/s
    acceleration=bw.ACCEL[0],       # 10.0 m/s^2
    braking=bw.ACCEL[0],            # 10.0 m/s^2
    angular_acceleration=bw.ACCEL[1],  # 20.0 rad/s^2
    linear_lag=0.015,
    angular_lag=0.015,
)
_JACKAL_DRIVE_DIMLESS = _JACKAL_DRIVE_PHYS.dimensionless()
_JACKAL_MIN_V = bw.REVERSE_SPEED / bw.FORWARD_SPEED  # -0.25


def _world_to_body_pts_vels(pose: np.ndarray, pts_w: np.ndarray, vels_w: np.ndarray):
    c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
    dp = pts_w - pose[:2]
    pts_b = np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]))
    vels_b = np.column_stack((c * vels_w[:, 0] + s * vels_w[:, 1], -s * vels_w[:, 0] + c * vels_w[:, 1]))
    return pts_b, vels_b


def _subgoal_world(world, pose: np.ndarray) -> np.ndarray:
    target, _, _, _ = world.guidance(pose)
    return np.asarray(target[:2], dtype=float)


def _local_waypoints_body(suite: str, world, pose: np.ndarray, max_pts: int = 12) -> np.ndarray | None:
    if suite != "barn":
        return None
    path = world.navigation_path[:, :2]
    idx = int(np.argmin(np.sum((path - pose[:2]) ** 2, axis=1)))
    seg = path[idx : idx + max_pts * 2 : 2]
    c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
    dp = seg - pose[:2]
    return np.column_stack((c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1])) / bw.BODY_LENGTH


def _build_flow_obs(
    nav_dense: Observation,
    pts_b: np.ndarray,
    vels_b: np.ndarray,
    prev_u: np.ndarray,
    encoding: str,
    *,
    include_polar: bool = False,
    polar_bins: int = 64,
    polar_max_range: float = 12.0,
):
    n = len(pts_b)
    if n > 32:
        idx = np.linspace(0, n, 32, endpoint=False, dtype=int)
        p32, v32 = pts_b[idx], vels_b[idx]
    else:
        p32, v32 = pts_b, vels_b

    nav32 = Observation.from_physical(
        _JACKAL_DRIVE_PHYS,
        p32,
        [nav_dense.velocity[0] * bw.FORWARD_SPEED, nav_dense.velocity[1] * bw.MAX_YAW_SPEED],
        nav_dense.goal * bw.BODY_LENGTH,
        obstacle_velocity=v32,
        safety_clearance=nav_dense.safety_clearance * bw.BODY_LENGTH,
    )
    keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
    pi_vals = [float(np.clip(getattr(_JACKAL_DRIVE_DIMLESS, k), *UNIVERSAL_RANGES[k])) for k in keys]
    dist = float(np.linalg.norm(nav32.goal))
    heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    dt_star = bw.DT / _JACKAL_DRIVE_PHYS.time_scale
    aux = np.r_[
        nav32.velocity,
        dist,
        np.sin(heading),
        np.cos(heading),
        pi_vals,
        float(np.clip(_JACKAL_ASPECT, *UNIVERSAL_RANGES["aspect"])),
        dt_star,
        prev_u,
    ].astype(np.float32)

    field = viability_field(
        _JACKAL_DRIVE_DIMLESS,
        _JACKAL_FP_NORM,
        nav32,
        steps_per_phase=12,
        terminal_hold=0.5,
        min_linear_command=_JACKAL_MIN_V,
    )
    out = {"aux": aux, "field": field.channels.astype(np.float32)}
    if include_polar:
        out["polar"] = far_polar_map(nav_dense, n_bins=polar_bins, max_range=polar_max_range)
    return out


def run_single_world(args, *, motion_input="oracle", transfer=False):
    """The historical oracle includes motion bounds computed over the entire hold."""
    if motion_input not in ("oracle", "velocity", "positions"):
        raise ValueError(motion_input)
    suite, world_idx, kind, ckpt_path, mppi_samples, use_s2, barn_root_str, seed, mppi_horizon = args
    torch.set_num_threads(1)
    barn_root = Path(barn_root_str)
    if suite == "dynabarn":
        world = dw.load_world(barn_root, world_idx)
        pose = dw.START.copy()
        goal_w = dw.GOAL[:2].copy()
        max_steps = int(round(dw.TIME_LIMIT / bw.DT))
    else:
        world = bw.load_world(barn_root / "worlds" / "BARN", world_idx)
        pose = bw.START.copy()
        goal_w = bw.GOAL[:2].copy()
        max_steps = int(round(bw.TIME_LIMIT / bw.DT))

    mppi_cfg = ScaleFreeMPPIConfig(
        horizon=int(mppi_horizon),
        dt_star=0.24,
        substeps=3,
        n_samples=mppi_samples,
        n_iters=2,
    )
    dt_star = bw.DT / _JACKAL_DRIVE_PHYS.time_scale
    ctrl = cold = dwa = policy = None
    if kind == "flow":
        policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
        ctrl = FlowMPPIController(
            policy, mppi_config=mppi_cfg, use_system2=use_s2, k_proposals=16, n_ode_steps=4, seed=seed
        )
    elif kind in ("s1_gate", "field_gate", "s1_dense", "field_dense", "progress_gate", "analytic_progress_gate"):
        if kind in ("s1_gate", "s1_dense", "progress_gate"):
            policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
        ctrl = FieldGateController(
            policy,
            mppi_config=mppi_cfg,
            seed=seed,
            dense_check=kind.endswith("_dense"),
            progress_check=kind.endswith("progress_gate"),
        )
    elif kind in _VFG_KINDS:
        pol_u = None if kind in ("analytic_guided", "cold_guided") else UnifiedDCSVFPolicy.load(ckpt_path, device="cpu")
        policy = None if pol_u is None else pol_u.backbone
        ctrl = UnifiedScaleFreeController(
            pol_u,
            mppi_config=mppi_cfg,
            seed=seed,
            use_guidance=(kind != "vfg_no_guide") and (suite != "dynabarn"),
            use_warm_start=kind not in ("analytic_guided", "cold_guided"),
            use_dyn_screen=True,
            use_vor_gate=kind == "vfg_full",
            use_learned_frontier=kind == "vfg_full",
            enable_goal_lead=False,
        )
    elif kind == "cold_mppi":
        cold = ScaleFreeModalMPPI(mppi_cfg, seed=seed)
    elif kind == "dwa_known":
        dwa = PhysicalDWA(fixed_reference=False)
    elif kind == "dwa_fixed":
        dwa = PhysicalDWA(fixed_reference=True)
    else:
        raise ValueError(kind)

    actual_vel = np.zeros(2, dtype=float)
    prev_u = np.zeros(2, dtype=float)
    prev_seq = None
    arrived = collided = clearance_viol = False
    min_gap = float("inf")
    step_ms = []
    steps = 0

    for k in range(max_steps):
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            arrived = True
            break

        if suite == "dynabarn":
            pts_all, mask, entities = world.scan(pose, k, _FULL_CIRCLE_HALF)
            vels_all = np.zeros_like(pts_all)
            acc_all = np.zeros(len(pts_all), dtype=float)
            tube_all = np.zeros(len(pts_all), dtype=float)
            dyn_mask = mask & (entities >= len(world.wall_names))
            if np.any(dyn_mask):
                idx_obs = entities[dyn_mask] - len(world.wall_names)
                if motion_input != "positions":
                    vels_all[dyn_mask] = world.velocities[k * dw.HOLD_TICKS, idx_obs]
                if motion_input == "oracle":
                    acc_all[dyn_mask] = world.accel_bound[k, idx_obs]
                    tube_all[dyn_mask] = world.tube_radius[k, idx_obs]
            pts_w, vels_w = pts_all[mask], vels_all[mask]
            acc_w, tube_w = (acc_all[mask], tube_all[mask]) if motion_input == "oracle" else (None, None)
        else:
            pts_w, _ = world.scan(pose)
            vels_w = np.zeros_like(pts_w)
            acc_w = tube_w = None

        pts_b, vels_b = (
            _world_to_body_pts_vels(pose, pts_w, vels_w)
            if len(pts_w)
            else (np.zeros((0, 2)), np.zeros((0, 2)))
        )
        target_w = _subgoal_world(world, pose)
        c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
        dg = target_w - pose[:2]
        goal_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
        nav_dense = Observation.from_physical(
            _JACKAL_DRIVE_PHYS,
            pts_b,
            actual_vel,
            goal_b,
            obstacle_velocity=vels_b,
            safety_clearance=max(bw.CLEARANCE, 0.075 * bw.BODY_LENGTH) if transfer else bw.CLEARANCE,
            obstacle_accel=acc_w,
            obstacle_tube=tube_w,
        )
        wpts_b = _local_waypoints_body(suite, world, pose)

        t0 = perf_counter()
        if kind in ("flow", "s1_gate", "field_gate", "s1_dense", "field_dense", "progress_gate", "analytic_progress_gate", *_VFG_KINDS):
            obs_dict = _build_flow_obs(
                nav_dense,
                pts_b,
                vels_b,
                prev_u,
                policy.encoding if policy else "v2",
                include_polar=bool(policy and policy.use_far_polar),
                polar_bins=policy.polar_bins if policy else 64,
                polar_max_range=policy.polar_max_range if policy else 12.,
            )
            if kind == "vfg_s1_only":
                chunk, _ = ctrl.policy.propose_chunk(
                    obs_dict["field"], obs_dict["aux"], obs_polar=obs_dict.get("polar"), min_linear_command=_JACKAL_MIN_V
                )
                u = chunk[0]
            elif kind in _VFG_KINDS:
                u, _ = ctrl.act(
                    obs_dict,
                    _JACKAL_DRIVE_DIMLESS,
                    _JACKAL_FP_NORM,
                    nav_dense,
                    aspect=_JACKAL_ASPECT,
                    min_linear_command=_JACKAL_MIN_V,
                    prev_u=prev_u,
                    dt_star=dt_star,
                    force_s2=kind == "cold_guided",
                )
            else:
                u, _ = ctrl.act(
                    obs_dict,
                    _JACKAL_DRIVE_DIMLESS,
                    _JACKAL_FP_NORM,
                    nav_dense,
                    min_linear_command=_JACKAL_MIN_V,
                    prev_u=prev_u,
                    dt_star=dt_star,
                )
        elif kind == "cold_mppi":
            res = cold.solve(
                _JACKAL_DRIVE_DIMLESS,
                _JACKAL_FP_NORM,
                nav_dense,
                min_linear_command=_JACKAL_MIN_V,
                prev_u=prev_u,
                warm_start=prev_seq,
                waypoints=wpts_b,
                dt_sim_star=dt_star,
            )
            u, _, _ = cold.certify_action_with_brake(
                _JACKAL_DRIVE_DIMLESS,
                _JACKAL_FP_NORM,
                nav_dense,
                res["action"],
                dt_sim_star=dt_star,
                min_linear_command=_JACKAL_MIN_V,
                extra_candidates=res.get("candidate_actions"),
            )
            prev_seq = np.vstack([res["sequence"][1:], res["sequence"][-1:]])
        else:
            u = dwa.act(
                _JACKAL_DRIVE_PHYS, _JACKAL_ASPECT, nav_dense, min_linear_command=_JACKAL_MIN_V, prev_u=prev_u
            )
        step_ms.append((perf_counter() - t0) * 1e3)

        cmd_raw = np.array(
            [
                np.clip(u[0] * bw.FORWARD_SPEED, bw.REVERSE_SPEED, bw.FORWARD_SPEED),
                np.clip(u[1] * bw.MAX_YAW_SPEED, -bw.MAX_YAW_SPEED, bw.MAX_YAW_SPEED),
            ],
            dtype=float,
        )
        lo = np.maximum([bw.REVERSE_SPEED, -bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
        hi = np.minimum([bw.FORWARD_SPEED, bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
        wire = np.clip(cmd_raw, lo, hi)
        prev_u = np.array([wire[0] / bw.FORWARD_SPEED, wire[1] / bw.MAX_YAW_SPEED], dtype=float)
        actual_vel = wire.copy()

        if suite == "dynabarn":
            hres = dw.hold_result(world, k, pose, wire)
            min_gap = min(min_gap, float(hres["gap_m"]))
            clearance_viol |= bool(hres["clearance_violation"])
            if hres["entity"] is not None:
                collided = True
                break
            pose = hres["pose_end"].copy()
        else:
            gap_m, is_coll, clr_v, _ = bw.hold_check(world, pose, wire)
            min_gap = min(min_gap, float(gap_m))
            clearance_viol |= bool(clr_v)
            if is_coll:
                collided = True
                break
            pose = bw.transform_pose(pose, wire, bw.DT)
        steps += 1
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            arrived = True
            break

    no_contact = bool(arrived and not collided)
    strict = bool(no_contact and not clearance_viol)
    elapsed_s = steps * bw.DT
    bscore = bw.barn_score(no_contact, elapsed_s, world.length) if suite == "barn" else 0.0
    return {
        "suite": suite,
        "world": int(world_idx),
        "no_contact_arrival": no_contact,
        "strict_arrival": strict,
        "collision": bool(collided),
        "timeout": bool(not arrived and not collided),
        "elapsed_s": round(elapsed_s, 2),
        "barn_score": round(bscore, 4),
        "min_gap_m": round(float(min_gap), 4),
        "p50_ms": round(float(np.median(step_ms)), 2) if step_ms else 0.0,
        "s2_trigger_rate": round(ctrl.s2_triggers / max(1, ctrl.total_steps), 4) if ctrl is not None else 0.0,
    }


def _check_barn_root(barn_root: Path | None, suite: str) -> Path:
    if barn_root is None:
        print(
            "[BARN Dataset Not Configured]\n"
            "Official BARN & DynaBARN datasets (~271 MB) are intentionally not bundled in this repo.\n"
            "To run this benchmark:\n"
            "  1. Follow simulators/barn_loader/README.md to link official BARN/DynaBARN worlds.\n"
            "  2. Run: python examples/run_case_barn.py --barn-root /path/to/barn_official\n"
            "\nTip: You can run IR-SIM, MagRobotNavGym, and Synthetic Hard-DR immediately without BARN:\n"
            "  python examples/run_case_irsim.py --mode quick\n"
            "  python examples/run_case_magrobot.py --mode quick\n"
            "  python examples/run_case_synthetic_hard_dr.py --episodes 20"
        )
        sys.exit(0)
    need_barn = suite in ("barn", "both")
    need_dyna = suite in ("dynabarn", "both")
    if need_barn and not (barn_root / "worlds" / "BARN").is_dir():
        raise FileNotFoundError(
            f"Missing BARN worlds at {barn_root / 'worlds' / 'BARN'}. See simulators/barn_loader/README.md."
        )
    if need_dyna and not (barn_root / "jackal_helper" / "worlds" / "DynaBARN").is_dir():
        raise FileNotFoundError(
            f"Missing DynaBARN worlds at {barn_root / 'jackal_helper' / 'worlds' / 'DynaBARN'}. "
            "See simulators/barn_loader/README.md."
        )
    return barn_root


def main():
    parser = argparse.ArgumentParser(description="Official Jackal BARN-10 & DynaBARN-60 Benchmark")
    parser.add_argument("--suite", choices=("barn", "dynabarn", "both"), default="both")
    parser.add_argument("--kind", choices=("flow", "cold_mppi", "dwa_known", "dwa_fixed"), default="flow")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mppi-samples", type=int, default=64)
    parser.add_argument("--mppi-horizon", type=int, default=12)
    parser.add_argument("--pure-s1", action="store_true", help="Pure neural System 1 (0% MPPI)")
    parser.add_argument("--barn-root", type=str, default=None, help="Path to local barn_official (or set BARN_ROOT)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    barn_root = _check_barn_root(resolve_barn_root(args.barn_root), args.suite)
    use_s2 = not args.pure_s1
    suites = (
        [("barn", bw.TEN_WORLDS), ("dynabarn", tuple(range(60)))]
        if args.suite == "both"
        else ([("barn", bw.TEN_WORLDS)] if args.suite == "barn" else [("dynabarn", tuple(range(60)))])
    )
    out = {}
    for su, worlds in suites:
        jobs = [
            (su, w, args.kind, str(args.ckpt) if args.kind == "flow" else None, args.mppi_samples, use_s2, str(barn_root), args.seed, args.mppi_horizon)
            for w in worlds
        ]
        t0 = perf_counter()
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            rows = list(pool.map(run_single_world, jobs))
        n = len(rows)
        arr = sum(1 for r in rows if r["no_contact_arrival"])
        strict = sum(1 for r in rows if r["strict_arrival"])
        coll = sum(1 for r in rows if r["collision"])
        to = sum(1 for r in rows if r["timeout"])
        p50 = float(np.median([r["p50_ms"] for r in rows]))
        s2_rate = float(np.mean([r["s2_trigger_rate"] for r in rows]))
        failed = [r["world"] for r in rows if not r["no_contact_arrival"]]
        out[su] = {
            "suite": su,
            "kind": args.kind,
            "mppi_horizon": args.mppi_horizon,
            "n_worlds": n,
            "no_contact": arr,
            "strict": strict,
            "collision": coll,
            "timeout": to,
            "p50_ms": round(p50, 2),
            "s2_trigger_rate": round(s2_rate, 4),
            "failed_worlds": failed,
            "wall_s": round(perf_counter() - t0, 1),
        }
        print(
            f"[Jackal {su:8s} {args.kind:10s} H={args.mppi_horizon:2d} N={args.mppi_samples:3d}] "
            f"no_contact={arr:2d}/{n} ({100*arr/n:5.1f}%) strict={strict:2d}/{n} "
            f"coll={coll:2d} to={to:2d} p50={p50:.2f}ms s2={100*s2_rate:.1f}% failed={failed}",
            flush=True,
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved results -> {args.output}")


if __name__ == "__main__":
    main()
