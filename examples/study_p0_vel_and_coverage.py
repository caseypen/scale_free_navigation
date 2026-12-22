"""P0-4 Velocity Intervention Control + P0-2 / Theorem 4 Empirical Conformal Coverage Audit.

Runs two focused, zero-confound studies on independent held-out IR-SIM dynamic scenarios:
  1. Velocity Intervention (true vs zero vs flipped obstacle velocity):
       - Preserves exact obstacle positions, visibility, and explicit dynamic flags (`is_dyn` via
         tiny `obstacle_accel` tag when velocity is zeroed so dynamic masking never collapses!).
       - Reports BOTH:
           (a) Policy-input-only intervention (fixed P0-2 verifier & S2 keep true velocity);
           (b) Full-system intervention (policy, verifier, and S2 all receive intervened velocity).
       - Measures open-loop raw proposal shift on dynamic steps, closed-loop strict arrival, CR, S2 rate.
  2. Theorem 4 Empirical Conformal Coverage (independent held-out episodes, delay=0 & delay=2):
       - Compares `no_buffer` (constant velocity), `deployed_capped` (q=1.977, t_cap=0.50, r_cap=0.28),
         and `uncapped_eq43` (q=1.977, no caps) on step-level AND episode-level joint coverage over
         visible moving obstacles across the 0.8 T* + 0.5 T* prediction horizon.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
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

from examples.study_theory_v2_p3_unified import (
    CONFORMAL_Q90,
    CONFORMAL_R_CAP,
    CONFORMAL_T_CAP,
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from scale_free_nav import (
    HOLDOUTS,
    Observation,
    native,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.representation import _conformal_radius, _dynamic_point_mask
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

RUNN_CKPT = REPO_ROOT / "runs" / "theory_v2" / "rl_s1" / "runN_v4_nochunk_delay" / "s1_rl_350k_ema.pt"

_IR_ENV: CapabilityEnv | None = None


def _init_worker():
    global _IR_ENV
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    _IR_ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=4)
def _load_pol(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def _intervene_vel(nav: Observation, vel_mode: str, dyn_thresh: float = 0.06) -> Observation:
    """Return Observation with identical points, visibility, and preserved is_dyn mask."""
    if vel_mode == "true" or len(nav.points) == 0:
        return nav
    is_dyn = _dynamic_point_mask(nav, dyn_thresh)
    if vel_mode == "zero":
        new_vel = np.zeros_like(nav.obstacle_velocity)
        # Preserve is_dyn explicitly via tiny positive obstacle_accel tag (0.0 for static, 1e-6 for dyn)
        # so _dynamic_point_mask returns the exact same boolean mask!
        acc_tag = np.where(is_dyn, 1e-6, 0.0).astype(float)
        return replace(nav, obstacle_velocity=new_vel, obstacle_accel=acc_tag)
    if vel_mode == "flip":
        return replace(nav, obstacle_velocity=-nav.obstacle_velocity)
    raise ValueError(f"Unknown vel_mode: {vel_mode}")


def _vel_worker(job: dict) -> dict:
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
    pol = _load_pol(job["ckpt"])

    vel_mode = job["vel_mode"]      # "true" | "zero" | "flip"
    scope = job["scope"]            # "policy_only" | "full_system"
    obs_age = float(job["delay"]) * inner.dt
    use_conf = bool(job["delay"] > 0)
    fkw = v2_field_kwargs(obs_age, inner.dt, conformal=use_conf, projected=False)
    mcfg = v2_mppi_cfg(obs_age, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)

    ctrl = UnifiedScaleFreeController(
        pol, mppi_config=deepcopy(mcfg), seed=job["seed"] + 7_100_000,
        use_guidance=True, use_warm_start=True, use_dyn_screen=True,
        use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
        gate_mode="tier1_tier2", field_kwargs=dict(fkw),
        use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
        s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
        use_occlusion_guard=True, occ_v_peek=OCC_V_PEEK, occ_peek_buffer_L=OCC_PEEK_BUF,
    )

    gap = float("inf")
    steps = 0
    dyn_steps = 0
    raw_du_list = []

    while True:
        nav_true = sensor.observe(inner, inner.navigation_observation())
        nav_int = _intervene_vel(nav_true, vel_mode)
        nav_pol = nav_int
        nav_ctrl = nav_int if scope == "full_system" else nav_true

        obs_pol = network_input(
            nav_pol, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, **fkw,
        )
        # Measure open-loop raw proposal shift on dynamic-visible steps
        if vel_mode != "true" and len(nav_true.points) > 0 and np.any(_dynamic_point_mask(nav_true, 0.06)):
            dyn_steps += 1
            obs_true = network_input(
                nav_true, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
                include_backup_raw=False, **fkw,
            )
            u_true, _ = pol.propose_chunk(obs_true["field"], obs_true["aux"], min_linear_command=vmin)
            u_int, _ = pol.propose_chunk(obs_pol["field"], obs_pol["aux"], min_linear_command=vmin)
            raw_du_list.append(float(np.linalg.norm(u_int[0] - u_true[0])))

        obs_pol["grid_obs_matched"] = False
        act, _ = ctrl.act(
            obs_pol, model, fp, nav_ctrl, aspect=inner.footprint_width,
            min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age,
        )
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
        bucket=job["bucket"], scope=scope, vel_mode=vel_mode,
        course=job["course"], split=job["split"], seed=job["seed"],
        outcome=outcome,
        strict=int(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        collision=int(outcome == "collision"),
        s2_rate=round(ctrl.s2_triggers / max(1, steps), 4),
        mean_raw_du=round(float(np.mean(raw_du_list)), 4) if raw_du_list else 0.0,
        dyn_steps=dyn_steps,
    )


def _coverage_worker(job: dict) -> dict:
    """Measure empirical step-level and episode-level conformal coverage of all moving obstacles
    across future horizon K steps (up to 1.2 T*) on held-out closed-loop rollouts."""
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
    sensor = TrackSensor("exact_repaired", job["delay"], job["seed"])
    pol = _load_pol(job["ckpt"])
    L = inner.drive.parameters.length
    v_max = inner.drive.parameters.v_max
    dt_star = inner.dt
    obs_age = float(job["delay"]) * dt_star
    use_conf = bool(job["delay"] > 0)
    fkw = v2_field_kwargs(obs_age, dt_star, conformal=use_conf, projected=False)
    mcfg = v2_mppi_cfg(obs_age, dt_star, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)
    ctrl = UnifiedScaleFreeController(
        pol, mppi_config=deepcopy(mcfg), seed=job["seed"] + 7_100_000,
        use_guidance=True, use_warm_start=True, use_dyn_screen=True,
        use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
        gate_mode="tier1_tier2", field_kwargs=dict(fkw),
        use_s15_projection=True, s15_cbf_rate="hocbf", s15_dt_hold=0.80,
        s15_hocbf_scale=0.85, s15_cbf_margin=0.025, s15_verify_mode="full",
        use_occlusion_guard=True, occ_v_peek=OCC_V_PEEK, occ_peek_buffer_L=OCC_PEEK_BUF,
    )

    # Record ground-truth world centers & velocities of moving obstacles at every step
    mover_idx = [i for i, b in enumerate(inner.simulator.obstacle_list) if float(np.linalg.norm(b.velocity[:2])) > 1e-4 or getattr(b, "vel_max", np.zeros(1)).max() > 0]
    traj_pos = []  # list of (M, 2) in L units
    traj_vel = []  # list of (M, 2) in v_max units
    while True:
        pos_k = []
        vel_k = []
        for idx_o in mover_idx:
            b = inner.simulator.obstacle_list[idx_o]
            p_w = np.asarray(b.state[:2, 0], dtype=float) / L
            v_w = np.asarray(b.velocity[:2, 0], dtype=float) / v_max
            pos_k.append(p_w); vel_k.append(v_w)
        traj_pos.append(np.asarray(pos_k, dtype=float) if pos_k else np.zeros((0, 2)))
        traj_vel.append(np.asarray(vel_k, dtype=float) if vel_k else np.zeros((0, 2)))

        nav = sensor.observe(inner, inner.navigation_observation())
        obs = network_input(nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin, include_backup_raw=True, **fkw)
        obs["grid_obs_matched"] = False
        act, _ = ctrl.act(obs, model, fp, nav, aspect=inner.footprint_width, min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age)
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break

    # Evaluate prediction errors over horizon K = ceil(1.0 / dt_star) from delayed packet (t0 - delay)
    delay = int(job["delay"])
    K = max(1, int(round(1.0 / dt_star)))
    n_steps = len(traj_pos)
    step_cov = {"zero_buf": [0, 0], "deployed_cap": [0, 0], "uncapped_eq43": [0, 0]}
    ep_viol = {"zero_buf": False, "deployed_cap": False, "uncapped_eq43": False}
    max_err_L = 0.0

    for t0 in range(delay, max(delay, n_steps - K)):
        p_obs = traj_pos[t0 - delay]
        v_obs = traj_vel[t0 - delay]
        if len(p_obs) == 0:
            continue
        # Only check movers actually moving at observation time
        spd = np.linalg.norm(v_obs, axis=-1)
        active = spd >= 0.06
        if not np.any(active):
            continue
        ts = np.arange(1, K + 1, dtype=float) * dt_star
        r_dep = _conformal_radius(ts, dyn_conformal_q=CONFORMAL_Q90, obs_packet_age=obs_age, dt_ref_star=dt_star, dyn_conformal_t_cap=CONFORMAL_T_CAP, dyn_conformal_cap=CONFORMAL_R_CAP)
        r_unc = _conformal_radius(ts, dyn_conformal_q=CONFORMAL_Q90, obs_packet_age=obs_age, dt_ref_star=dt_star, dyn_conformal_t_cap=None, dyn_conformal_cap=None)

        ok_z = ok_d = ok_u = True
        for m_i, m in enumerate(range(1, K + 1)):
            # Prediction from delayed packet t0-delay to future time t0+m has total elapsed time (delay+m)*dt_star
            t_el = (delay + m) * dt_star
            p_pred = p_obs[active] + t_el * v_obs[active]
            p_true = traj_pos[t0 + m][active]
            errs = np.linalg.norm(p_true - p_pred, axis=-1)
            mx = float(np.max(errs))
            max_err_L = max(max_err_L, mx)
            if mx > 1e-6:
                ok_z = False
            if mx > float(r_dep[m_i]) + 1e-9:
                ok_d = False
            if mx > float(r_unc[m_i]) + 1e-9:
                ok_u = False

        for name, ok in (("zero_buf", ok_z), ("deployed_cap", ok_d), ("uncapped_eq43", ok_u)):
            step_cov[name][0] += int(ok)
            step_cov[name][1] += 1
            if not ok:
                ep_viol[name] = True

    return dict(
        delay=delay, course=job["course"], split=job["split"], seed=job["seed"],
        step_cov=step_cov,
        ep_covered={k: int(not v) for k, v in ep_viol.items()},
        has_eval=int(step_cov["zero_buf"][1] > 0),
        max_err_L=round(max_err_L, 4),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p0_vel_cov"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    splits = tuple(HOLDOUTS.keys())
    profs = tuple(PROFILES)

    # 1. Velocity Intervention on turns_visible (72) + B4_delay_loss (72)
    t0 = perf_counter()
    v_jobs = []
    for scope in ("policy_only", "full_system"):
        for vmode in ("true", "zero", "flip"):
            if scope == "full_system" and vmode == "true":
                continue  # identical to policy_only + true
            for s in range(730000, 730008):
                for sp in splits:
                    for c in ("gate_bend", "gate_slalom", "gate_split"):
                        v_jobs.append(dict(bucket="turns_visible", scope=scope, vel_mode=vmode, course=c, split=sp, seed=s, sensor="exact_visible", delay=0, profile=None, ckpt=str(RUNN_CKPT)))
            for idx_s, s in enumerate(range(735000, 735008)):
                for sp in splits:
                    for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                        prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                        v_jobs.append(dict(bucket="B4_delay_loss", scope=scope, vel_mode=vmode, course=c, split=sp, seed=s, sensor="exact_repaired", delay=2, profile=prof, ckpt=str(RUNN_CKPT)))

    print(f"[P0-4 Velocity Control] Running {len(v_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as pool:
        v_rows = list(pool.map(_vel_worker, v_jobs, chunksize=4))
    print(f"  Done in {perf_counter()-t0:.1f}s")

    v_sum = {}
    print("\n=== P0-4 Velocity Intervention (RunN_350_ema, F2^zero, VoR=OFF, fixed P0-2 verifier) ===")
    for bkt in ("turns_visible", "B4_delay_loss"):
        v_sum[bkt] = {}
        print(f"  [{bkt}]")
        for scope, vmode in (("policy_only", "true"), ("policy_only", "zero"), ("policy_only", "flip"), ("full_system", "zero"), ("full_system", "flip")):
            sub = [r for r in v_rows if r["bucket"] == bkt and r["scope"] == scope and r["vel_mode"] == vmode]
            d = dict(
                n=len(sub),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                cr=round(100.0 * np.mean([r["collision"] for r in sub]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                raw_du=round(float(np.mean([r["mean_raw_du"] for r in sub if r["dyn_steps"] > 0])) if any(r["dyn_steps"] > 0 for r in sub) else 0.0, 4),
            )
            v_sum[bkt][f"{scope}_{vmode}"] = d
            print(f"    {scope:11s} {vmode:4s} | Strict={d['strict']:5.2f}% CR={d['cr']:4.2f}% S2={d['s2']:4.1f}% | mean raw_du={d['raw_du']:.4f}")

    # 2. Theorem 4 Empirical Conformal Coverage (delay=0 & delay=2, 144 held-out episodes)
    t1 = perf_counter()
    c_jobs = []
    for delay in (0, 2):
        for idx_s, s in enumerate(range(735000, 735008)):
            for sp in splits:
                for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                    prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                    c_jobs.append(dict(delay=delay, course=c, split=sp, seed=s, profile=prof, ckpt=str(RUNN_CKPT)))

    print(f"\n[P0-2/Thm4 Coverage Audit] Running {len(c_jobs)} held-out episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as pool:
        c_rows = list(pool.map(_coverage_worker, c_jobs, chunksize=4))
    print(f"  Done in {perf_counter()-t1:.1f}s")

    c_sum = {}
    print("\n=== Theorem 4 Empirical Coverage (Held-out Dynamic Crossings, H=1.0 T*) ===")
    for delay in (0, 2):
        sub = [r for r in c_rows if r["delay"] == delay and r["has_eval"] == 1]
        c_sum[f"delay_{delay}"] = {"n_eps": len(sub)}
        print(f"  [delay={delay} steps, n={len(sub)} eps]")
        for k in ("zero_buf", "deployed_cap", "uncapped_eq43"):
            st_ok = sum(r["step_cov"][k][0] for r in sub)
            st_tot = sum(r["step_cov"][k][1] for r in sub)
            ep_ok = sum(r["ep_covered"][k] for r in sub)
            st_pct = round(100.0 * st_ok / max(1, st_tot), 2)
            ep_pct = round(100.0 * ep_ok / max(1, len(sub)), 2)
            c_sum[f"delay_{delay}"][k] = {"step_cov_pct": st_pct, "step_n": st_tot, "ep_cov_pct": ep_pct, "ep_ok": ep_ok}
            print(f"    {k:14s} | Step coverage: {st_pct:6.2f}% ({st_ok}/{st_tot}) | Whole-episode coverage: {ep_pct:6.2f}% ({ep_ok}/{len(sub)})")

    out_json = {"velocity_intervention": v_sum, "conformal_coverage": c_sum}
    (a.out / "summary.json").write_text(json.dumps(out_json, indent=2) + "\n")
    print(f"\n[VELOCITY & COVERAGE AUDIT COMPLETE] -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
