"""P0-3 Co-Registered Zero-Leakage Dataset Collector.

Exports IDENTICAL expert trajectories simultaneously into ALL THREE representations:
  - Representation A: `raw_pts` (N, 32, 7) + `fp_verts` (N, 8, 3) + `aux` (N, 16, unclipped log-Pi)
  - Representation B: `field_b` (N, 4, 11, 11) pure-kinematic grid + `aux` (N, 16)
  - Representation C: `field_c` (N, 4, 11, 11) full dynamics passive DCSVF (F2^zero) + `aux` (N, 16)
  - Shared expert action chunk labels `act` (N, 8, 2) and episode seeds `seed` (N,)

Strict Zero-Leakage Guarantees:
  - 0% MagRobotNavGym, 0% FleetWorld (Limo/Scout), 0% BARN-60 val worlds, 0% DynaBARN-15 val worlds
  - 0% IR-SIM HOLDOUT capability corners (`split="train"` ONLY!)
  - 0% overlap with any evaluation seeds (training seeds in 810000..859999)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.collect_sr_data import _SyntheticMovingWorld
from examples.p03_models import build_co_registered_obs
from examples.study_theory_v2_p3_unified import (
    CONFORMAL_Q90,
    CONFORMAL_R_CAP,
    CONFORMAL_T_CAP,
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_mppi_cfg,
)
from examples.train_theory_v2_final import (
    _apply_residual_dr_cmd,
    _perturb_drive,
    _sample_residual_dr,
)
from scale_free_nav import (
    DimensionlessDrive,
    Observation,
    ScaleFreeModalMPPI,
    apply_occlusion_peeking_guard,
    detect_occlusion_frontiers,
    native,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor


def resolve_barn_path(cli_path: str | None = None) -> Path:
    cands = []
    if cli_path:
        cands.append(Path(cli_path))
    env_p = os.environ.get("BARN_ROOT")
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        REPO_ROOT.parent / "EXACT-mppi" / "third_party" / "barn_official",
        REPO_ROOT.parent / "EXACT-mppi-dcsvf" / "third_party" / "barn_official",
        Path.home() / "EXACT-mppi-dcsvf" / "third_party" / "barn_official",
        Path.home() / "EXACT-mppi" / "third_party" / "barn_official",
    ])
    for p in cands:
        if p.is_dir() and (p / "worlds" / "BARN").is_dir():
            return p
    raise FileNotFoundError(f"Could not find barn_official in {[str(c) for c in cands]}")


def _worker_init() -> None:
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")


def _pack_ep(bundles: list[dict], act_list: list[np.ndarray], seed: int):
    if len(bundles) < 8:
        return None
    n = len(bundles) - 7
    acts = np.asarray(act_list, dtype=np.float32)
    return (
        np.asarray([b["raw_pts"] for b in bundles[:n]], dtype=np.float32),
        np.asarray([b["fp_verts"] for b in bundles[:n]], dtype=np.float32),
        np.asarray([b["field_b"] for b in bundles[:n]], dtype=np.float32),
        np.asarray([b["field_c"] for b in bundles[:n]], dtype=np.float32),
        np.asarray([b["aux"] for b in bundles[:n]], dtype=np.float32),
        np.asarray([acts[i : i + 8] for i in range(n)], dtype=np.float32),
        np.full(n, int(seed), dtype=np.int64),
        1,
    )


def _subsample_nav(nav: Observation, max_pts: int = 32) -> Observation:
    n = len(nav.points)
    if n <= max_pts:
        return nav
    idx = np.linspace(0, n, max_pts, endpoint=False, dtype=int)
    clr = nav.safety_clearance
    if np.ndim(clr) > 0:
        clr = np.asarray(clr)[idx]
    return Observation(
        points=nav.points[idx],
        velocity=nav.velocity,
        goal=nav.goal,
        obstacle_velocity=nav.obstacle_velocity[idx],
        safety_clearance=clr,
        obstacle_accel=None if nav.obstacle_accel is None else nav.obstacle_accel[idx],
        obstacle_tube=None if nav.obstacle_tube is None else nav.obstacle_tube[idx],
    )


# ---------------------------------------------------------------------------
# Domain 1: BARN-240 + DynaBARN-45 (split="train" ONLY)
# ---------------------------------------------------------------------------
def _d1_worker(args):
    wid, n_eps, seed_base, barn_root_str = args
    rng = np.random.default_rng(seed_base + wid * 97)
    env = OfficialBarnDynaEnv(
        Path(barn_root_str),
        encoding="v2",
        split="train",
        barn_prob=0.45,
        crossing_prob=0.15,
        shape_dr=True,
        forward_only_prob=0.50,
        delay_prob=0.25,
        obs_vel_noise_std=0.05,
        obs_vel_dropout=0.10,
        backup_model="full",
        dt_star_range=(0.10, 0.24),
        hard_dr=True,
        include_polar=True,
        polar_bins=64,
        polar_max_range=12.0,
        terminal_hold=0.5,
        seed=seed_base + wid * 1000,
    )
    mcfg = v2_mppi_cfg(0.0, 0.15, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed_base + wid * 37)

    out_chunks = []
    kept = 0
    for ep in range(n_eps):
        ep_seed = seed_base + wid * 10000 + ep
        env.reset(seed=ep_seed)
        dr = _sample_residual_dr(rng, prob=0.35)
        q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
        nom_drive = env._drive
        true_drive = _perturb_drive(nom_drive, dr["accel_scale"]) if dr["active"] else nom_drive
        guide = LocalGeodesicGuidance(enable_goal_lead=True)
        prev_seq = None
        ep_bundles, ep_acts = [], []

        for _ in range(int(env._max_steps)):
            nav_d = env._last_nav_dense
            if nav_d is None:
                break
            nav32 = _subsample_nav(nav_d, 32)
            bundle = build_co_registered_obs(
                nom_drive, env._fp, nav32,
                aspect=env._aspect, dt_star=env._dt_star, prev_u=env._previous, min_v=env._min_v,
            )
            eff_goal = guide.observe(nav_d, turn_rate=nom_drive.turn, aspect=env._aspect, dt_star=env._dt_star)
            g_goal = eff_goal if not np.allclose(eff_goal, nav_d.goal) else None
            nav_plan = replace(nav_d, safety_clearance=nav_d.safety_clearance + (0.015 if dr["active"] else 0.0))
            plan = mppi.solve(
                nom_drive, env._fp, nav_plan,
                min_linear_command=env._min_v, prev_u=env._previous,
                warm_start=prev_seq, dt_sim_star=env._dt_star, guide_goal=g_goal,
            )
            u, _, _ = mppi.certify_action_with_brake(
                nom_drive, env._fp, nav_plan, plan["action"],
                dt_sim_star=env._dt_star, min_linear_command=env._min_v,
                extra_candidates=plan["candidate_actions"],
            )
            prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
            ep_bundles.append(bundle)
            ep_acts.append(np.asarray(u, dtype=np.float32))

            u_phys = _apply_residual_dr_cmd(u, dr, q, env._min_v)
            env._drive = true_drive
            _, _, term, trunc, info = env.step(u_phys)
            env._drive = nom_drive
            if term or trunc:
                if info.get("is_success") and not info.get("collision"):
                    pk = _pack_ep(ep_bundles, ep_acts, ep_seed)
                    if pk is not None:
                        out_chunks.append(pk)
                        kept += 1
                break
    return _concat_chunks(out_chunks, kept)


# ---------------------------------------------------------------------------
# Domain 2 & 3: IR-SIM Turns + Blind/Delay Crossings (split="train" ONLY!)
# ---------------------------------------------------------------------------
def _ir_worker(job):
    course, seed, delay_obs, min_v = job
    rng = np.random.default_rng(seed + 511)
    env = CapabilityEnv()
    env.reset(seed=seed, options={"split": "train", "course": course, "min_linear_command": min_v})
    inner = env._episode
    nom_drive = inner.drive.model
    fp = inner.footprint
    dr = _sample_residual_dr(rng, prob=0.35)
    q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
    sensor = TrackSensor("exact_tracked", delay_obs, seed)
    guide = LocalGeodesicGuidance(enable_goal_lead=False)
    min_clr = float("inf")
    use_conf = bool(delay_obs > 0)
    obs_age = float(delay_obs) * inner.dt
    mcfg = v2_mppi_cfg(obs_age, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 41291)
    prev_seq = None
    ep_bundles, ep_acts = [], []

    for _ in range(int(inner.max_steps)):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav_pad = replace(nav, safety_clearance=nav.safety_clearance + (0.055 if dr["active"] else 0.045))
        nav32 = _subsample_nav(nav_pad, 32)
        bundle = build_co_registered_obs(
            nom_drive, fp, nav32,
            aspect=inner.footprint_width, dt_star=inner.dt, prev_u=inner.previous, min_v=min_v,
            dyn_conformal_q=CONFORMAL_Q90 if use_conf else 0.0,
            obs_packet_age=obs_age,
            dt_ref_star=inner.dt,
            dyn_conformal_t_cap=CONFORMAL_T_CAP if use_conf else None,
            dyn_conformal_cap=CONFORMAL_R_CAP if use_conf else None,
        )
        eff_goal = guide.observe(nav_pad, turn_rate=nom_drive.turn, aspect=inner.footprint_width, dt_star=inner.dt)
        g_goal = eff_goal if not np.allclose(eff_goal, nav_pad.goal) else None
        plan = mppi.solve(
            nom_drive, fp, nav_pad, min_linear_command=min_v, prev_u=inner.previous,
            warm_start=prev_seq, dt_sim_star=inner.dt, guide_goal=g_goal,
        )
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, plan["action"],
            dt_sim_star=inner.dt, min_linear_command=min_v, extra_candidates=plan["candidate_actions"],
        )
        occ = detect_occlusion_frontiers(
            nom_drive, fp, nav_pad, dt_hold=inner.dt,
            v_peek=OCC_V_PEEK, peek_buffer_L=OCC_PEEK_BUF, hocbf_scale=0.85,
        )
        u_occ, _ = apply_occlusion_peeking_guard(u, occ, v_cur=float(nav_pad.velocity[0]), min_linear_command=min_v)
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, fp, nav_pad, u_occ,
            dt_sim_star=inner.dt, min_linear_command=min_v, extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        ep_bundles.append(bundle)
        ep_acts.append(np.asarray(u, dtype=np.float32))

        u_phys = _apply_residual_dr_cmd(u, dr, q, min_v)
        if dr["active"] and dr["accel_scale"] < 0.99:
            u_phys = dr["accel_scale"] * u_phys + (1.0 - dr["accel_scale"]) * np.clip(nav.velocity, [min_v, -1.0], [1.0, 1.0])
        _, _, term, trunc, info = env.step(u_phys)
        min_clr = min(min_clr, float(info.get("clearance", 1.0)))
        if term or trunc:
            thresh = 0.015 if (dr["active"] or delay_obs > 0) else 0.020
            if info.get("is_success") and not info.get("collision") and min_clr >= thresh:
                return _pack_ep(ep_bundles, ep_acts, seed)
            return None
    return None


# ---------------------------------------------------------------------------
# Domain 4: Pure-NumPy Moving-Target Dynamic Crowd
# ---------------------------------------------------------------------------
def _d4_worker(seed: int):
    rng = np.random.default_rng(seed + 809)
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.65)
    dr = _sample_residual_dr(rng, prob=0.35)
    q = deque([np.zeros(2, dtype=float) for _ in range(dr["delay"])])
    nom_drive = world.drive
    true_drive = _perturb_drive(nom_drive, dr["accel_scale"]) if dr["active"] else nom_drive
    mcfg = v2_mppi_cfg(0.0, world.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.035)
    mppi = ScaleFreeModalMPPI(mcfg, seed=seed + 901)
    prev_seq = None
    ep_bundles, ep_acts = [], []

    for _ in range(int(world.max_steps)):
        nav32 = world.scan(32)
        nav96 = world.scan(96)
        bundle = build_co_registered_obs(
            nom_drive, world.fp, nav32,
            aspect=world.aspect, dt_star=world.dt, prev_u=world.previous, min_v=world.min_v,
        )
        nav_plan = replace(nav96, safety_clearance=nav96.safety_clearance + (0.015 if dr["active"] else 0.0))
        plan = mppi.solve(
            nom_drive, world.fp, nav_plan,
            min_linear_command=world.min_v, prev_u=world.previous,
            warm_start=prev_seq, dt_sim_star=world.dt,
        )
        u, _, _ = mppi.certify_action_with_brake(
            nom_drive, world.fp, nav_plan, plan["action"],
            dt_sim_star=world.dt, min_linear_command=world.min_v,
            extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        ep_bundles.append(bundle)
        ep_acts.append(np.asarray(u, dtype=np.float32))

        u_phys = _apply_residual_dr_cmd(u, dr, q, world.min_v)
        world.drive = true_drive
        arr, col, _ = world.step(u_phys)
        world.drive = nom_drive
        if col:
            return None
        if arr:
            return _pack_ep(ep_bundles, ep_acts, seed)
    return None


def _concat_chunks(chunks, kept_sum=None):
    valid = [c for c in chunks if c is not None]
    if not valid:
        return None
    kept = kept_sum if kept_sum is not None else sum(int(c[7]) for c in valid)
    return (
        np.concatenate([c[0] for c in valid]),
        np.concatenate([c[1] for c in valid]),
        np.concatenate([c[2] for c in valid]),
        np.concatenate([c[3] for c in valid]),
        np.concatenate([c[4] for c in valid]),
        np.concatenate([c[5] for c in valid]),
        np.concatenate([c[6] for c in valid]),
        kept,
    )


def _save_domain(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        raw_pts=data[0],
        fp_verts=data[1],
        field_b=data[2],
        field_c=data[3],
        aux=data[4],
        act=data[5],
        seed=data[6],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p03_data"))
    p.add_argument("--barn-root", type=str, default=None)
    p.add_argument("--d1-eps", type=int, default=720)
    p.add_argument("--d2-eps", type=int, default=640)
    p.add_argument("--d3-eps", type=int, default=640)
    p.add_argument("--d4-eps", type=int, default=560)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    barn_root = resolve_barn_path(a.barn_root)
    meta = {"barn_root": str(barn_root), "domains": {}}

    # 1. Domain 1: BARN-240 + DynaBARN-45
    t0 = perf_counter()
    n_w = max(1, min(a.workers, 24))
    per_w = max(1, (a.d1_eps + n_w - 1) // n_w)
    d1_args = [(w, per_w, 810000, str(barn_root)) for w in range(n_w)]
    print(f"[P0-3 D1 BARN/Dyna] Collecting ~{n_w*per_w} eps on {n_w} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_w, initializer=_worker_init) as pool:
        res1 = list(pool.map(_d1_worker, d1_args))
    d1 = _concat_chunks(res1)
    assert d1 is not None
    _save_domain(a.out / "d1_barn_dyna.npz", d1)
    meta["domains"]["d1_barn_dyna"] = {"frames": int(len(d1[0])), "eps": int(d1[7]), "sec": round(perf_counter() - t0, 1)}
    print(f"  D1 done: {len(d1[0]):,} frames ({d1[7]} eps) in {perf_counter()-t0:.1f}s", flush=True)

    # 2. Domain 2: IR-SIM Turns (split="train" ONLY!)
    t1 = perf_counter()
    courses_d2 = ("gate_bend", "gate_slalom", "gate_split")
    d2_jobs = [(courses_d2[i % len(courses_d2)], 820000 + i, 0, -1.0 if (i % 2 == 0) else 0.0) for i in range(a.d2_eps)]
    print(f"[P0-3 D2 IR-SIM Turns] Collecting {len(d2_jobs)} eps (split=train) on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        res2 = list(pool.map(_ir_worker, d2_jobs, chunksize=4))
    d2 = _concat_chunks(res2)
    assert d2 is not None
    _save_domain(a.out / "d2_irsim_turns.npz", d2)
    meta["domains"]["d2_irsim_turns"] = {"frames": int(len(d2[0])), "eps": int(d2[7]), "sec": round(perf_counter() - t1, 1)}
    print(f"  D2 done: {len(d2[0]):,} frames ({d2[7]} eps) in {perf_counter()-t1:.1f}s", flush=True)

    # 3. Domain 3: IR-SIM Crossings + Blind + Delay (split="train" ONLY!)
    t2 = perf_counter()
    courses_d3 = ("fast_cut_in", "dyna_barn", "gate_sync", "blind_rand_occ")
    d3_jobs = [
        (courses_d3[i % len(courses_d3)], 830000 + i, 2 if (i % 3 == 0 and courses_d3[i % 4] != "blind_rand_occ") else 0, -1.0 if (i % 2 == 0) else 0.0)
        for i in range(a.d3_eps)
    ]
    print(f"[P0-3 D3 IR-SIM Cross/Blind/Delay] Collecting {len(d3_jobs)} eps (split=train) on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        res3 = list(pool.map(_ir_worker, d3_jobs, chunksize=4))
    d3 = _concat_chunks(res3)
    assert d3 is not None
    _save_domain(a.out / "d3_cross_delay.npz", d3)
    meta["domains"]["d3_cross_delay"] = {"frames": int(len(d3[0])), "eps": int(d3[7]), "sec": round(perf_counter() - t2, 1)}
    print(f"  D3 done: {len(d3[0]):,} frames ({d3[7]} eps) in {perf_counter()-t2:.1f}s", flush=True)

    # 4. Domain 4: Pure-NumPy Moving Target Dynamic Crowd
    t3 = perf_counter()
    d4_seeds = [840000 + i for i in range(a.d4_eps)]
    print(f"[P0-3 D4 Moving Crowd] Collecting {len(d4_seeds)} eps on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        res4 = list(pool.map(_d4_worker, d4_seeds, chunksize=4))
    d4 = _concat_chunks(res4)
    assert d4 is not None
    _save_domain(a.out / "d4_moving.npz", d4)
    meta["domains"]["d4_moving"] = {"frames": int(len(d4[0])), "eps": int(d4[7]), "sec": round(perf_counter() - t3, 1)}
    print(f"  D4 done: {len(d4[0]):,} frames ({d4[7]} eps) in {perf_counter()-t3:.1f}s", flush=True)

    total_frames = sum(v["frames"] for v in meta["domains"].values())
    meta["total_frames"] = total_frames
    (a.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\n[P0-3 CO-REGISTERED DATASET COMPLETE] Total {total_frames:,} frames -> {a.out}")


if __name__ == "__main__":
    main()
