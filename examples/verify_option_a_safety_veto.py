"""Verify Option-A Strict Final Tier-2 Safety Veto on Dual-System Benchmarks.

Re-evaluates:
  1. The exact 3-arm x 216-episode `unseen_combo / dual_v2` benchmark audited by Codex
     in `independent_audit/README.md` §2 (Block A), where previously C had 2,063 uncertified
     returned steps (1,567 with a certified zero-command alternative).
  2. The `RunN_350_ema` dual-system IR-SIM benchmark (`turns_visible`, `B4_delay_loss`,
     `blind_rand_occ`, 72 episodes each = 216 episodes).

On EVERY executed step of EVERY episode, this script:
  - Confirms `act` passed to `env.step(act)` equals `ctrl.last_trace["u_final"]`.
  - Independently re-verifies `act` with `verify_candidate_tier2(...)` to prove zero
    discrepancy between controller certification and independent Tier-2 verification.
  - Whenever `not final_cert_ok`, checks whether `[0, 0]` passes Tier-2 (must be 0!).
  - Reports certified-strict success (strict AND zero uncertified steps) separately from
    overall strict success, veto interventions, recovery steps, and collisions.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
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

from examples.p03_collect import _subsample_nav
from examples.p03_eval_ood import _BundleAdapter
from examples.p03_models import P03RepresentationPolicy, build_co_registered_obs
from examples.study_theory_v2_p3_unified import (
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from scale_free_nav import HOLDOUTS, native
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.field_policy import verify_candidate_tier2
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

_ENV: CapabilityEnv | None = None


def _init_worker() -> None:
    global _ENV
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    _ENV = CapabilityEnv("lidar_vel")


@lru_cache(maxsize=16)
def _load_p03(path: str) -> P03RepresentationPolicy:
    return P03RepresentationPolicy.load(path, device="cpu")


@lru_cache(maxsize=4)
def _load_runn(path: str) -> UnifiedDCSVFPolicy:
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def _audit_step(ctrl, act, nav, model, fp, vmin, tier2_kw):
    tr = ctrl.last_trace
    assert tr is not None
    assert np.allclose(act, tr["u_final"], atol=1e-12)
    indep_ok, _, _ = verify_candidate_tier2(
        act, nav, model, fp, min_linear_command=vmin, **tier2_kw
    )
    # Whenever controller claims final_cert_ok, independent Tier-2 check MUST also pass!
    # (Tier-1 pass implies Tier-2 pass on matched static scenes; Tier-2 pass is identical.)
    cert_mismatch = int(bool(tr["final_cert_ok"]) and not bool(indep_ok))
    uncert = int(not bool(tr["final_cert_ok"]))
    zero_alt = 0
    if uncert:
        z_ok, _, _ = verify_candidate_tier2(
            np.zeros(2), nav, model, fp, min_linear_command=vmin, **tier2_kw
        )
        zero_alt = int(bool(z_ok))
    return cert_mismatch, uncert, zero_alt, int(bool(tr.get("veto_applied", False)))


def _run_p03_dual_job(job: dict) -> dict:
    env = _ENV
    assert env is not None
    env.reset(
        seed=int(job["layout_seed"]),
        options={
            "course": job["course"],
            "split": job["split"],
            "half_width_range": (0.72, 0.88),
            "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    sensor = TrackSensor("exact_visible", 0, int(job["layout_seed"]))
    sweep = SweepLog(inner, 256)
    pol = _load_p03(job["ckpt"])

    mcfg = v2_mppi_cfg(0.0, inner.dt, n_samples=64, n_iters=2, conformal=False, proj=True, proj_cbf_margin=0.032)
    adapter = _BundleAdapter(pol)
    ctrl = UnifiedScaleFreeController(
        adapter,
        mppi_config=deepcopy(mcfg),
        seed=int(job["layout_seed"]) + 7_100_000,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=False,
        use_learned_frontier=False,
        enable_goal_lead=True,
        gate_mode="tier1_tier2",
        field_kwargs={"backup_model": "full"},
        use_s15_projection=True,
        s15_cbf_rate="hocbf",
        s15_dt_hold=0.80,
        s15_hocbf_scale=0.85,
        s15_cbf_margin=0.025,
        s15_verify_mode="full",
        use_occlusion_guard=True,
        occ_v_peek=OCC_V_PEEK,
        occ_peek_buffer_L=OCC_PEEK_BUF,
    )
    tier2_kw = {"backup_model": "full", "obs_packet_age": 0.0}

    gap = float("inf")
    steps = 0
    cert_mismatches = 0
    uncert_steps = 0
    zero_alt_uncert = 0
    veto_steps = 0
    while True:
        nav = sensor.observe(inner, inner.navigation_observation())
        nav32 = _subsample_nav(nav, 32)
        bundle = build_co_registered_obs(
            model, fp, nav32,
            aspect=inner.footprint_width, dt_star=inner.dt, prev_u=inner.previous, min_v=vmin,
        )
        obs_ctrl = {
            "field": bundle["field_c"],
            "aux": bundle["aux"],
            "backup_raw": bundle["backup_raw_c"],
            "grid_obs_matched": False,
        }
        adapter._bundle = bundle
        act, _ = ctrl.act(
            obs_ctrl, model, fp, nav, aspect=inner.footprint_width,
            min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=0.0,
        )
        cm, uc, za, vt = _audit_step(ctrl, act, nav, model, fp, vmin, tier2_kw)
        cert_mismatches += cm
        uncert_steps += uc
        zero_alt_uncert += za
        veto_steps += vt

        _, _, term, trunc, info = env.step(act)
        steps += 1
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    strict = int(outcome == "success" and sw["swept_lo_L"] >= 0.025)
    return dict(
        suite="p03_unseen_combo_dual_v2",
        group=job["rep"],
        train_seed=int(job["train_seed"]),
        split=job["split"],
        course=job["course"],
        layout_seed=int(job["layout_seed"]),
        outcome=outcome,
        strict=strict,
        certified_strict=int(strict and uncert_steps == 0),
        collision=int(outcome == "collision"),
        steps=steps,
        s2_steps=int(ctrl.s2_triggers),
        s2_recovery_steps=int(ctrl.s2_recovery_steps),
        s2_veto_steps=int(veto_steps),
        uncertified_steps=int(uncert_steps),
        zero_alt_on_uncertified=int(zero_alt_uncert),
        cert_mismatches=int(cert_mismatches),
        swept_lo_L=round(float(sw["swept_lo_L"]), 4),
    )


def _run_runn_ir_job(job: dict) -> dict:
    env = _ENV
    assert env is not None
    env.reset(
        seed=int(job["seed"]),
        options={
            "course": job["course"],
            "split": job["split"],
            "half_width_range": (0.72, 0.88),
            "min_linear_command": -1.0,
        },
    )
    inner = env._episode
    model, fp, vmin = inner.drive.model, inner.footprint, inner.min_linear_command
    if job["profile"] is not None:
        inner.obstacle_commands = Traffic(inner, job["profile"], int(job["seed"]))
    sensor = TrackSensor(job["sensor"], int(job["delay"]), int(job["seed"]))
    sweep = SweepLog(inner, 256)
    pol = _load_runn(job["ckpt"])

    obs_age = float(job["delay"]) * inner.dt
    use_conf = bool(job["delay"] > 0)
    fkw = v2_field_kwargs(obs_age, inner.dt, conformal=use_conf, projected=False)
    mcfg = v2_mppi_cfg(obs_age, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)

    ctrl = UnifiedScaleFreeController(
        pol,
        mppi_config=deepcopy(mcfg),
        seed=int(job["seed"]) + 7_100_000,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=False,
        use_learned_frontier=False,
        enable_goal_lead=True,
        gate_mode="tier1_tier2",
        field_kwargs=dict(fkw),
        use_s15_projection=True,
        s15_cbf_rate="hocbf",
        s15_dt_hold=0.80,
        s15_hocbf_scale=0.85,
        s15_cbf_margin=0.025,
        s15_verify_mode="full",
        use_occlusion_guard=True,
        occ_v_peek=OCC_V_PEEK,
        occ_peek_buffer_L=OCC_PEEK_BUF,
    )
    tier2_kw = {
        k: v for k, v in fkw.items()
        if k in (
            "backup_model", "horizon", "steps_per_phase", "terminal_hold",
            "dyn_speed_thresh", "dyn_const_buffer", "dyn_conformal_q",
            "obs_packet_age", "dt_ref_star", "dyn_conformal_t_cap", "dyn_conformal_cap",
        )
    }
    tier2_kw["obs_packet_age"] = obs_age

    gap = float("inf")
    steps = 0
    cert_mismatches = 0
    uncert_steps = 0
    zero_alt_uncert = 0
    veto_steps = 0
    while True:
        nav = sensor.observe(inner, inner.navigation_observation())
        obs = network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, **fkw,
        )
        act, _ = ctrl.act(
            obs, model, fp, nav, aspect=inner.footprint_width,
            min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age,
        )
        cm, uc, za, vt = _audit_step(ctrl, act, nav, model, fp, vmin, tier2_kw)
        cert_mismatches += cm
        uncert_steps += uc
        zero_alt_uncert += za
        veto_steps += vt

        _, _, term, trunc, info = env.step(act)
        steps += 1
        sweep.record(inner)
        for b in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(b.geometry) / inner.drive.parameters.length)
        if term or trunc:
            break

    sw = sweep.finish(gap)
    outcome = "success" if info["is_success"] else ("collision" if info["collision"] else "timeout")
    strict = int(outcome == "success" and sw["swept_lo_L"] >= 0.025)
    return dict(
        suite="runn350ema_irsim_dual_v2_passive",
        group=job["bucket"],
        split=job["split"],
        course=job["course"],
        layout_seed=int(job["seed"]),
        outcome=outcome,
        strict=strict,
        certified_strict=int(strict and uncert_steps == 0),
        collision=int(outcome == "collision"),
        steps=steps,
        s2_steps=int(ctrl.s2_triggers),
        s2_recovery_steps=int(ctrl.s2_recovery_steps),
        s2_veto_steps=int(veto_steps),
        uncertified_steps=int(uncert_steps),
        zero_alt_on_uncertified=int(zero_alt_uncert),
        cert_mismatches=int(cert_mismatches),
        swept_lo_L=round(float(sw["swept_lo_L"]), 4),
    )


def _summarize(rows: list[dict]) -> dict:
    groups = sorted({(r["suite"], r["group"]) for r in rows})
    out = {}
    for suite, grp in groups:
        sub = [r for r in rows if r["suite"] == suite and r["group"] == grp]
        n = len(sub)
        tot_steps = sum(r["steps"] for r in sub)
        uncert = sum(r["uncertified_steps"] for r in sub)
        out[f"{suite}|{grp}"] = dict(
            episodes=n,
            strict=sum(r["strict"] for r in sub),
            strict_pct=round(100.0 * sum(r["strict"] for r in sub) / n, 2),
            certified_strict=sum(r["certified_strict"] for r in sub),
            certified_strict_pct=round(100.0 * sum(r["certified_strict"] for r in sub) / n, 2),
            collisions=sum(r["collision"] for r in sub),
            total_steps=tot_steps,
            s2_steps=sum(r["s2_steps"] for r in sub),
            s2_recovery_steps=sum(r["s2_recovery_steps"] for r in sub),
            s2_veto_steps=sum(r["s2_veto_steps"] for r in sub),
            uncertified_steps=uncert,
            uncertified_step_pct=round(100.0 * uncert / max(1, tot_steps), 4),
            episodes_with_uncertified=sum(1 for r in sub if r["uncertified_steps"] > 0),
            zero_alt_on_uncertified=sum(r["zero_alt_on_uncertified"] for r in sub),
            cert_mismatches=sum(r["cert_mismatches"] for r in sub),
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--p03-models", type=Path, default=Path("runs/theory_v2/p03_models"))
    p.add_argument(
        "--runn-ckpt",
        type=Path,
        default=Path("runs/theory_v2/rl_s1/runN_v4_nochunk_delay/s1_rl_350k_ema.pt"),
    )
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/option_a_veto_eval"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    splits_ho = tuple(HOLDOUTS.keys())
    courses = ("gate_bend", "gate_slalom", "gate_split")
    p03_jobs = []
    if args.p03_models.is_dir():
        for rep in ("A", "B", "C"):
            for sd in (31, 47, 83):
                ckpt = args.p03_models / f"ppo_{rep}_s{sd}_ema.pt"
                if ckpt.is_file():
                    for ls in range(972000, 972008):
                        for sp in splits_ho:
                            for c in courses:
                                p03_jobs.append(dict(
                                    rep=rep, train_seed=sd, split=sp, course=c,
                                    layout_seed=ls, ckpt=str(ckpt),
                                ))

    runn_ckpt = args.runn_ckpt
    if not runn_ckpt.is_file():
        for cand in (
            Path("runs/theory_v2/rl_s1/v2_rl_runN_350_ema.pt"),
            Path("runs/theory_v2/final_v2/runN_350_ema.pt"),
        ):
            if cand.is_file():
                runn_ckpt = cand
                break

    runn_jobs = []
    if runn_ckpt.is_file():
        profs = tuple(PROFILES)
        for s in range(730000, 730008):
            for sp in splits_ho:
                for c in ("gate_bend", "gate_slalom", "gate_split"):
                    runn_jobs.append(dict(
                        bucket="turns_visible", split=sp, course=c,
                        sensor="exact_visible", delay=0, profile=None, seed=s, ckpt=str(runn_ckpt),
                    ))
        for s in range(740000, 740008):
            for sp in splits_ho:
                for j_idx in range(3):
                    runn_jobs.append(dict(
                        bucket="blind_rand_occ", split=sp, course="blind_rand_occ",
                        sensor="exact_visible", delay=0, profile=None, seed=s + j_idx * 100, ckpt=str(runn_ckpt),
                    ))
        for idx_s, s in enumerate(range(735000, 735008)):
            for sp in splits_ho:
                for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                    prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                    runn_jobs.append(dict(
                        bucket="B4_delay_loss", split=sp, course=c,
                        sensor="exact_repaired", delay=2, profile=prof, seed=s, ckpt=str(runn_ckpt),
                    ))

    t0 = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        if p03_jobs:
            print(f"[Option-A Verify] Running {len(p03_jobs)} P0-3 unseen_combo dual_v2 episodes...", flush=True)
            rows.extend(pool.map(_run_p03_dual_job, p03_jobs, chunksize=4))
        if runn_jobs:
            print(f"[Option-A Verify] Running {len(runn_jobs)} RunN_350_ema IR-SIM dual_v2 episodes...", flush=True)
            rows.extend(pool.map(_run_runn_ir_job, runn_jobs, chunksize=4))

    (args.out / "episodes.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    summary = {
        "elapsed_s": round(perf_counter() - t0, 2),
        "groups": _summarize(rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)

    # Hard verification invariants for Option A:
    for k, v in summary["groups"].items():
        assert v["cert_mismatches"] == 0, f"Cert mismatch in {k}: {v}"
        assert v["zero_alt_on_uncertified"] == 0, f"Missed certified [0,0] fallback in {k}: {v}"
    print("[Option-A Verify] ALL INVARIANTS PASSED (0 cert mismatches, 0 missed [0,0] fallbacks).", flush=True)


if __name__ == "__main__":
    main()
