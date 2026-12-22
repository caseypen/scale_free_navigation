"""Stage 0 Fast Decision-Gate Diagnostics (P0-4 Trial 2 + Analytic Attribution + F2^proj Stop-Loss).

Runs three decisive diagnostics using the FIXED P0-2 Tier-2 verifier & Theorem 5.1 MPPI:
  - Diag A: Analytic `field_action` (zero learning) vs `RunN_350_ema` on IR-SIM (216 eps) &
            FleetWorld Limo/Scout (128 eps), both Pure S1+S1.5 and Full S1+S1.5+S2.
  - Diag B: P0-4 Trial 2 Physics Interventions on `RunN_350_ema`:
              (B1) 800x scale invariance of raw policy proposals (3 mm vs 2.4 m);
              (B2) Eq. (2.5) two-regime braking test: low-speed v <= b*tau negative control
                   vs high-speed v > b*tau saturated braking sweep (all unclipped in UNIVERSAL_RANGES);
              (B3) 2x2 Counterfactual (Field sees Pi_strong vs Pi_weak) x (Aux sees Pi_strong vs Pi_weak)
                   measuring raw unmodified neural proposals & Tier-2 margins across approach/turn states.
  - Diag C: Unbiased `F2^proj` vs `F2^zero` stop-loss check under `turns_visible` (72) & `turns_tracked` (72)
            with THREE proposers (`field_action` unbiased, `RunN` proj-trained, `V1` zero-trained)
            sharing the exact same fixed P0-2 verifier & V2 runtime stack.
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

import numpy as np
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_limo_scout_dcsvf import robot_drive_and_fp
from examples.bench_theory_v2_tro_sota import _worker_init
from examples.fleet_scenarios import (
    CLEARANCE,
    DT,
    HardwareMismatchPlant,
    SCENARIO_NAMES,
    load_fleet_world_module,
    make_fleet_scenario,
)
from examples.study_theory_v2_p3_unified import (
    CONFORMAL_Q90,
    CONFORMAL_R_CAP,
    CONFORMAL_T_CAP,
    OCC_PEEK_BUF,
    OCC_V_PEEK,
    v2_field_kwargs,
    v2_mppi_cfg,
)
from examples.study_theory_v2_p4_fleet import PI_KEYS
from scale_free_nav import (
    DimensionlessDrive,
    DriveParameters,
    HOLDOUTS,
    Observation,
    OnlinePlantID,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    project_command_cbf,
    viability_field,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.field_policy import field_action, verify_candidate_tier2
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.traffic import PROFILES, Traffic
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

RUNN_CKPT = REPO_ROOT / "runs" / "theory_v2" / "rl_s1" / "runN_v4_nochunk_delay" / "s1_rl_350k_ema.pt"
V1_CKPT = REPO_ROOT / "runs" / "study" / "sr_unified" / "vfg_gru_s31.pt"


@lru_cache(maxsize=4)
def _load_pol(path: str | None) -> UnifiedDCSVFPolicy | None:
    if not path or path == "analytic":
        return None
    return UnifiedDCSVFPolicy.load(path, device="cpu")


def _act_pure_s1_s15_generic(
    ctrl: UnifiedScaleFreeController,
    obs: dict,
    model: DimensionlessDrive,
    fp: PolygonFootprint,
    nav: Observation,
    *,
    min_v: float,
    prev_u: np.ndarray,
    dt_star: float,
    obs_age: float = 0.0,
) -> np.ndarray:
    """Pure S1 (learned OR analytic field_action) + S1.5 + Occlusion Guard (MPPI OFF)."""
    if ctrl.policy is None:
        u = field_action(obs["field"], model.turn, nav, prev_u, min_v)
    else:
        chunk, _ = ctrl.policy.propose_chunk(obs["field"], obs["aux"], min_linear_command=min_v)
        u = chunk[0]
    if ctrl.use_occlusion_guard:
        u = ctrl._apply_occlusion_guard(u, model, fp, nav, dt_star=dt_star, min_linear_command=min_v)
    ok, _ = ctrl.mppi.certify_sequence(
        model, fp, nav, u[None, :], prev_u=prev_u, min_linear_command=min_v, dt_sim_star=dt_star
    )
    if not ok and ctrl.use_s15_projection:
        u_p, mod, _ = project_command_cbf(
            model, fp, nav, u,
            cbf_rate="hocbf", dt_hold=0.80, hocbf_scale=0.85, cbf_margin=0.025,
            min_linear_command=min_v, obs_packet_age=obs_age,
            dyn_conformal_q=CONFORMAL_Q90, dt_ref_star=dt_star,
            dyn_conformal_t_cap=CONFORMAL_T_CAP, dyn_conformal_cap=CONFORMAL_R_CAP,
        )
        if mod:
            ok_p, _ = ctrl.mppi.certify_sequence(
                model, fp, nav, u_p[None, :], prev_u=prev_u, min_linear_command=min_v, dt_sim_star=dt_star
            )
            if ok_p:
                ctrl.s15_saves += 1
                return u_p
        u_b, _, _ = ctrl.mppi.certify_action_with_brake(
            model, fp, nav, u, min_linear_command=min_v, dt_sim_star=dt_star
        )
        return u_b
    return u


# ===========================================================================
# DIAG B: P0-4 Trial 2 — Scale Invariance, Eq 2.5 Two-Regime, & 2x2 Counterfactual
# ===========================================================================
def run_diag_b(ckpt_path: Path) -> dict:
    native.configure("compiled")
    pol = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu")
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))

    def _build_obs(drive_field: DimensionlessDrive, drive_aux: DimensionlessDrive, nav: Observation, dt_star: float = 0.15, prev_u=None, backup_model="projected_cbf"):
        if prev_u is None:
            prev_u = np.array([nav.velocity[0], nav.velocity[1]], dtype=float)
        fld = viability_field(
            drive_field, fp, nav, steps_per_phase=12, terminal_hold=0.5,
            min_linear_command=-1.0, backup_model=backup_model,
        )
        pi_vals = [float(np.clip(getattr(drive_aux, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
        dist = float(np.linalg.norm(nav.goal))
        hdg = float(np.arctan2(nav.goal[1], nav.goal[0]))
        aux = np.r_[
            nav.velocity, dist, np.sin(hdg), np.cos(hdg),
            pi_vals, 0.50, dt_star, prev_u,
        ].astype(np.float32)
        return fld, aux

    # --- B1: 800x scale invariance of raw policy proposals (3 mm vs 2.4 m) ---
    pi_ref = DimensionlessDrive(1.6, 1.5, 1.4, 2.8, 0.18, 0.14)
    def _make_phys(L, vmax):
        T = L / vmax
        wmax = pi_ref.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi_ref.acceleration * vmax / T, pi_ref.braking * vmax / T,
            pi_ref.angular_acceleration * wmax / T,
            pi_ref.linear_lag * T, pi_ref.angular_lag * T,
        )
    p_mi, p_ma = _make_phys(0.003, 0.006), _make_phys(2.4, 1.8)
    pts_s = np.array([[1.2, 0.12], [1.4, -0.35], [1.8, 0.45], [0.95, 0.55]])
    vel_s = np.array([[-0.35, 0.0], [0.0, 0.25], [0.0, 0.0], [0.0, 0.0]])
    obs_mi = Observation.from_physical(
        p_mi, pts_s * p_mi.length, [0.65 * p_mi.v_max, 0.05 * p_mi.omega_max], [3.2 * p_mi.length, -0.4 * p_mi.length],
        obstacle_velocity=vel_s * p_mi.v_max, safety_clearance=0.025 * p_mi.length,
    )
    obs_ma = Observation.from_physical(
        p_ma, pts_s * p_ma.length, [0.65 * p_ma.v_max, 0.05 * p_ma.omega_max], [3.2 * p_ma.length, -0.4 * p_ma.length],
        obstacle_velocity=vel_s * p_ma.v_max, safety_clearance=0.025 * p_ma.length,
    )
    f_mi, a_mi = _build_obs(p_mi.dimensionless(), p_mi.dimensionless(), obs_mi)
    f_ma, a_ma = _build_obs(p_ma.dimensionless(), p_ma.dimensionless(), obs_ma)
    u_mi, _ = pol.propose_chunk(f_mi.channels, a_mi, min_linear_command=-1.0)
    u_ma, _ = pol.propose_chunk(f_ma.channels, a_ma, min_linear_command=-1.0)
    b1 = {
        "scale_ratio": 800.0,
        "max_field_diff": float(np.max(np.abs(f_mi.channels - f_ma.channels))),
        "max_raw_action_diff": float(np.max(np.abs(u_mi - u_ma))),
        "u0_micro": [round(float(x), 6) for x in u_mi[0]],
        "u0_macro": [round(float(x), 6) for x in u_ma[0]],
    }

    # --- B2: Eq. (2.5) Two-Regime Braking Test (fixed tau_v = 0.25, unclipped b in [0.65, 3.5]) ---
    # Wall dead ahead at x = h0 + 0.5 (so initial nose-to-wall clearance = h0).
    # Low-speed regime: v0 = 0.20 <= b * tau_v for all b >= 0.8 -> d_stop* = v0 * tau_v = 0.05 L (invariant to b!)
    # High-speed regime: v0 = 0.90 > b * tau_v for all b <= 3.6 -> d_stop* = v0^2/(2b) + b*tau^2/2 (strictly shrinking in b!)
    tau_v = 0.25
    b_sweep = [0.65, 0.90, 1.30, 2.00, 3.20]
    b2_low, b2_high = [], []
    wall_y = np.linspace(-1.2, 1.2, 13)

    def _dstop_eq25(v0: float, b: float, tau: float) -> float:
        return v0 * tau + (max(0.0, v0 - b * tau) ** 2) / (2.0 * b)

    # Measure simulated actual braking distance (u=0) + policy raw proposal at critical approach distances
    for regime_name, v0, h0_list, out_list in (
        ("low_speed_neg_ctrl", 0.20, [0.35, 0.55, 0.80], b2_low),
        ("high_speed_saturated", 0.90, [0.55, 0.75, 0.95, 1.20], b2_high),
    ):
        for b_val in b_sweep:
            if regime_name == "low_speed_neg_ctrl" and b_val * tau_v < v0:
                continue  # keep strictly inside v0 <= b * tau_v
            drv = DimensionlessDrive(1.5, 1.5, b_val, 3.0, tau_v, 0.12)
            # Analytic & simulated exact stopping distance under u=0
            d_ana = _dstop_eq25(v0, b_val, tau_v)
            st = np.array([0.0, 0.0, 0.0, v0, 0.0], dtype=float)
            for _ in range(400):
                st = drv.step(st, np.array([0.0, 0.0]), 0.01)
            d_sim = float(st[0])

            # Probe raw neural proposal u_v at critical clearances h0_list (goal behind wall or side exit)
            raw_vs = []
            raw_ws = []
            t2_margins = []
            for h0 in h0_list:
                # Straight wall ahead at x = 0.5 + h0 + 0.025 (so net h0 after safety_clearance=0.025),
                # corridor side walls at y = +-0.90, goal straight ahead at x = 3.5 to test pure braking response
                pts_w = np.vstack([
                    np.column_stack((np.full_like(wall_y, 0.5 + h0 + 0.025), wall_y)),
                    np.column_stack((np.linspace(-0.5, 0.5 + h0, 8), np.full(8, 0.90))),
                    np.column_stack((np.linspace(-0.5, 0.5 + h0, 8), np.full(8, -0.90))),
                ])
                nav = Observation(pts_w, [v0, 0.0], [3.5, 0.0], np.zeros_like(pts_w), 0.025)
                fld, aux = _build_obs(drv, drv, nav)
                u_ch, _ = pol.propose_chunk(fld.channels, aux, min_linear_command=-1.0)
                u0 = u_ch[0]
                ok, b_clr, _ = verify_candidate_tier2(u0, nav, drv, fp, backup_model="full")
                raw_vs.append(float(u0[0]))
                raw_ws.append(float(abs(u0[1])))
                t2_margins.append(float(b_clr))

            # Closed-loop pure-S1 first deceleration distance (moving toward wall from x=0, wall at x=5.0)
            st_cl = np.array([0.0, 0.0, 0.0, v0, 0.0], dtype=float)
            prev_u = np.array([v0, 0.0], dtype=float)
            first_decel_gap = None
            min_gap_cl = float("inf")
            for step_k in range(80):
                gap_now = 5.0 - st_cl[0] - 0.5
                min_gap_cl = min(min_gap_cl, gap_now)
                if gap_now <= 0.0:
                    break
                pts_w = np.vstack([
                    np.column_stack((np.full_like(wall_y, 5.0 - st_cl[0]), wall_y)),
                    np.column_stack((np.linspace(-0.5, min(3.5, 5.0 - st_cl[0]), 8), np.full(8, 0.90))),
                    np.column_stack((np.linspace(-0.5, min(3.5, 5.0 - st_cl[0]), 8), np.full(8, -0.90))),
                ])
                nav = Observation(pts_w, [st_cl[3], st_cl[4]], [6.0 - st_cl[0], 0.0], np.zeros_like(pts_w), 0.025)
                fld, aux = _build_obs(drv, drv, nav, prev_u=prev_u)
                u_ch, _ = pol.propose_chunk(fld.channels, aux, min_linear_command=-1.0)
                u_raw = u_ch[0]
                if first_decel_gap is None and u_raw[0] < v0 - 0.15:
                    first_decel_gap = float(gap_now)
                st_cl = drv.step(st_cl, np.array([u_raw[0], 0.0]), 0.15)
                prev_u = np.array([u_raw[0], 0.0])

            out_list.append(dict(
                b=b_val, b_tau=round(b_val * tau_v, 4),
                d_stop_eq25=round(d_ana, 5), d_stop_sim=round(d_sim, 5),
                mean_raw_u_v=round(float(np.mean(raw_vs)), 4),
                raw_u_v_by_h0=[round(x, 4) for x in raw_vs],
                mean_t2_margin=round(float(np.mean(t2_margins)), 4),
                first_decel_gap_L=None if first_decel_gap is None else round(first_decel_gap, 3),
                min_gap_cl_L=round(min_gap_cl, 3),
            ))

    # --- B3: 2x2 Counterfactual (Field sees Pi_strong vs Pi_weak) x (Aux sees Pi_strong vs Pi_weak) ---
    # Both strictly inside UNIVERSAL_RANGES so ZERO aux clipping confound!
    pi_strong = DimensionlessDrive(1.8, 3.0, 3.2, 4.5, 0.08, 0.06)
    pi_weak = DimensionlessDrive(1.8, 1.0, 0.70, 2.0, 0.38, 0.30)
    rng = np.random.default_rng(20261222)
    cf_cells = {
        ("strong", "strong"): [],
        ("weak", "strong"): [],
        ("strong", "weak"): [],
        ("weak", "weak"): [],
    }
    n_states = 48
    for i in range(n_states):
        v0 = float(rng.uniform(0.55, 0.95))
        w0 = float(rng.uniform(-0.25, 0.25))
        h0 = float(rng.uniform(0.55, 1.45))
        g_y = float(rng.uniform(-1.2, 1.2))
        wall_x = 0.5 + h0 + 0.025
        # Corner wall ahead + side opening so both braking & turning are meaningful
        if i % 2 == 0:
            wy = np.linspace(-1.0, 1.0, 11)
            pts = np.column_stack((np.full_like(wy, wall_x), wy))
        else:
            # L-turn corner: front wall + one side wall
            sgn = 1.0 if g_y < 0 else -1.0
            wy = np.linspace(-0.2, 1.2, 9) * sgn
            wx = np.linspace(-0.3, wall_x, 7)
            pts = np.vstack([
                np.column_stack((np.full_like(wy, wall_x), wy)),
                np.column_stack((wx, np.full_like(wx, 0.65 * sgn))),
            ])
        nav = Observation(pts, [v0, w0], [3.0, g_y], np.zeros_like(pts), 0.025)
        for f_lbl, d_f in (("strong", pi_strong), ("weak", pi_weak)):
            for a_lbl, d_a in (("strong", pi_strong), ("weak", pi_weak)):
                fld, aux = _build_obs(d_f, d_a, nav, prev_u=np.array([v0, w0]))
                u_ch, _ = pol.propose_chunk(fld.channels, aux, min_linear_command=-1.0)
                u0 = u_ch[0]
                ok_s, clr_s, _ = verify_candidate_tier2(u0, nav, pi_strong, fp, backup_model="full")
                ok_w, clr_w, _ = verify_candidate_tier2(u0, nav, pi_weak, fp, backup_model="full")
                cf_cells[(f_lbl, a_lbl)].append((float(u0[0]), float(u0[1]), float(clr_s), float(clr_w), int(ok_s), int(ok_w)))

    def _agg(rows):
        arr = np.asarray(rows, dtype=float)
        return dict(
            mean_u_v=round(float(np.mean(arr[:, 0])), 4),
            mean_abs_u_w=round(float(np.mean(np.abs(arr[:, 1]))), 4),
            mean_clr_on_strong=round(float(np.mean(arr[:, 2])), 4),
            mean_clr_on_weak=round(float(np.mean(arr[:, 3])), 4),
            t2_pass_on_strong_pct=round(100.0 * float(np.mean(arr[:, 4])), 2),
            t2_pass_on_weak_pct=round(100.0 * float(np.mean(arr[:, 5])), 2),
        )

    ss = np.asarray(cf_cells[("strong", "strong")])
    ws = np.asarray(cf_cells[("weak", "strong")])
    sw = np.asarray(cf_cells[("strong", "weak")])
    ww = np.asarray(cf_cells[("weak", "weak")])
    b3 = {
        "n_states": n_states,
        "F_strong_A_strong": _agg(ss),
        "F_weak_A_strong": _agg(ws),
        "F_strong_A_weak": _agg(sw),
        "F_weak_A_weak": _agg(ww),
        "causal_field_effect_dv": round(float(np.mean(ws[:, 0] - ss[:, 0])), 4),
        "causal_aux_effect_dv": round(float(np.mean(sw[:, 0] - ss[:, 0])), 4),
        "causal_total_effect_dv": round(float(np.mean(ww[:, 0] - ss[:, 0])), 4),
        "causal_field_l2_du": round(float(np.mean(np.linalg.norm(ws[:, :2] - ss[:, :2], axis=-1))), 4),
        "causal_aux_l2_du": round(float(np.mean(np.linalg.norm(sw[:, :2] - ss[:, :2], axis=-1))), 4),
        "causal_total_l2_du": round(float(np.mean(np.linalg.norm(ww[:, :2] - ss[:, :2], axis=-1))), 4),
    }

    return {"B1_800x_invariance": b1, "B2_eq25_low_speed_neg_ctrl": b2_low, "B2_eq25_high_speed_saturated": b2_high, "B3_counterfactual_2x2": b3}


# ===========================================================================
# DIAG A & C: IR-SIM & FleetWorld Workers (Analytic vs RunN vs V1; Zero vs Proj)
# ===========================================================================
_IR_ENV: CapabilityEnv | None = None


def _ir_init():
    global _IR_ENV
    _worker_init()
    _IR_ENV = CapabilityEnv("lidar_vel")


def _ir_diag_worker(job: dict) -> dict:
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
    use_s2 = bool(job["use_s2"])
    use_proj = bool(job["use_proj"])
    use_vor = bool(job.get("use_vor", use_s2 and pol is not None and pol.vor_head is not None))

    obs_age = float(job["delay"]) * inner.dt
    use_conf = bool(job["delay"] > 0)
    fkw = v2_field_kwargs(obs_age, inner.dt, conformal=use_conf, projected=use_proj)
    mcfg = v2_mppi_cfg(obs_age, inner.dt, n_samples=64, n_iters=2, conformal=use_conf, proj=True, proj_cbf_margin=0.032)

    ctrl = UnifiedScaleFreeController(
        pol, mppi_config=deepcopy(mcfg), seed=job["seed"] + 7_100_000,
        use_guidance=use_s2, use_warm_start=(use_s2 and pol is not None), use_dyn_screen=True,
        use_vor_gate=use_vor, use_learned_frontier=use_vor, enable_goal_lead=True,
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
        obs = network_input(
            nav, model, fp, inner.footprint_width, inner.dt, inner.previous, vmin,
            include_backup_raw=True, **fkw,
        )
        if use_s2:
            act, _ = ctrl.act(
                obs, model, fp, nav, aspect=inner.footprint_width,
                min_linear_command=vmin, prev_u=inner.previous, dt_star=inner.dt, obs_age_star=obs_age,
            )
        else:
            act = _act_pure_s1_s15_generic(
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
        tag=job["tag"], bucket=job["bucket"], course=job["course"], split=job["split"], seed=job["seed"],
        outcome=outcome,
        strict=bool(outcome == "success" and sw["swept_lo_L"] >= 0.025),
        swept_lo_L=round(float(sw["swept_lo_L"]), 4),
        steps=steps,
        s2_rate=round(ctrl.s2_triggers / max(1, steps), 4) if use_s2 else 0.0,
        s15_rate=round(ctrl.s15_saves / max(1, steps), 4),
        s2_rec_rate=round(ctrl.s2_recovery_steps / max(1, steps), 4) if use_s2 else 0.0,
        p50_ms=round(float(np.median(ms)), 2),
    )


def _fleet_diag_worker(job: dict) -> list[dict]:
    ckpt = job["ckpt"]
    tag = job["tag"]
    use_s2 = bool(job["use_s2"])
    use_proj = bool(job.get("use_proj", True))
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
        b_model = "projected_cbf" if use_proj else "full"
        ctrls = []
        for idx in range(n_rob):
            c_obj = UnifiedScaleFreeController(
                pol, mppi_config=deepcopy(mppi_cfg), seed=seed_ep + 1009 * idx, margin=0.055,
                use_guidance=use_s2, use_warm_start=(use_s2 and pol is not None), use_dyn_screen=True,
                use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=True,
                gate_mode="tier1_tier2", field_kwargs={"backup_model": b_model},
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
                    min_linear_command=min_v_cmd, backup_model=b_model,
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
                    u_norm = _act_pure_s1_s15_generic(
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

        reached = (terminal == "arrival")
        strict_arr = bool(reached and (not unresolved) and (minimum_gap >= CLEARANCE - 1e-9))
        out.append(dict(
            tag=tag, robot=pay["robot_key"], scenario=pay["scenario"], seed=seed_ep,
            strict=strict_arr, nocoll=reached, collided=(terminal == "collision"),
            s2_rate=round(s2_steps / max(1, total_ctrl_steps), 4) if use_s2 else 0.0,
            s15_rate=round(sum(c.s15_saves for c in ctrls) / max(1, total_ctrl_steps), 4),
            p50_ms=round(float(np.median(robot_ms)), 2) if robot_ms else 0.0,
        ))
    return out


def _summarize_ir(rows: list[dict], tag: str, bucket: str) -> dict:
    sub = [r for r in rows if r["tag"] == tag and r["bucket"] == bucket]
    return dict(
        n=len(sub),
        arr=round(100.0 * np.mean([r["outcome"] == "success" for r in sub]), 2),
        strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
        cr=round(100.0 * np.mean([r["outcome"] == "collision" for r in sub]), 2),
        s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
        s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
        steps=round(float(np.mean([r["steps"] for r in sub])), 1),
        p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p0_stage0"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}

    # -----------------------------------------------------------------------
    # 1. Diag B (P0-4 Trial 2 — runs in ~2 seconds!)
    # -----------------------------------------------------------------------
    t0 = perf_counter()
    print("[Diag B] Running 800x invariance, Eq.(2.5) two-regime braking, & 2x2 (Field x Aux) counterfactuals...", flush=True)
    diag_b = run_diag_b(RUNN_CKPT)
    summary["diag_b_physics"] = diag_b
    print(f"  B1 800x max_field_diff={diag_b['B1_800x_invariance']['max_field_diff']:.2e}, max_raw_action_diff={diag_b['B1_800x_invariance']['max_raw_action_diff']:.2e}")
    print("  B2 Eq.(2.5) Low-speed neg ctrl (v0=0.20, tau=0.25, d_stop* should stay 0.050):")
    for r in diag_b["B2_eq25_low_speed_neg_ctrl"]:
        print(f"    b={r['b']:4.2f} (b*tau={r['b_tau']:.2f}) | d_eq25={r['d_stop_eq25']:.4f} d_sim={r['d_stop_sim']:.4f} | raw_u_v={r['mean_raw_u_v']:+.4f} | first_decel={r['first_decel_gap_L']}")
    print("  B2 Eq.(2.5) High-speed saturated (v0=0.90, tau=0.25, d_stop* shrinks with b):")
    for r in diag_b["B2_eq25_high_speed_saturated"]:
        print(f"    b={r['b']:4.2f} (b*tau={r['b_tau']:.2f}) | d_eq25={r['d_stop_eq25']:.4f} d_sim={r['d_stop_sim']:.4f} | raw_u_v={r['mean_raw_u_v']:+.4f} | first_decel={r['first_decel_gap_L']} min_gap={r['min_gap_cl_L']}")
    b3 = diag_b["B3_counterfactual_2x2"]
    print(f"  B3 2x2 Counterfactual (n={b3['n_states']} states, unclipped Pi_strong vs Pi_weak):")
    for k in ("F_strong_A_strong", "F_weak_A_strong", "F_strong_A_weak", "F_weak_A_weak"):
        print(f"    {k:18s}: u_v={b3[k]['mean_u_v']:+.4f} |u_w|={b3[k]['mean_abs_u_w']:.4f} clr_weak={b3[k]['mean_clr_on_weak']:+.4f} t2_weak={b3[k]['t2_pass_on_weak_pct']:5.1f}%")
    print(f"    Causal delta u_v: Field={b3['causal_field_effect_dv']:+.4f}, Aux={b3['causal_aux_effect_dv']:+.4f}, Total={b3['causal_total_effect_dv']:+.4f}")
    print(f"    Causal L2 delta u: Field={b3['causal_field_l2_du']:.4f}, Aux={b3['causal_aux_l2_du']:.4f}, Total={b3['causal_total_l2_du']:.4f} ({perf_counter()-t0:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # 2. Diag A (IR-SIM + FleetWorld: Analytic field_action vs RunN, fixed P0-2 verifier)
    #    & Diag C (IR-SIM turns_visible + turns_tracked: Analytic / RunN / V1 x Zero / Proj)
    # -----------------------------------------------------------------------
    t1 = perf_counter()
    splits = tuple(HOLDOUTS.keys())
    profs = tuple(PROFILES)
    ir_jobs = []

    # Diag A on full IR-SIM (turns_visible 72 + blind_rand_occ 72 + B4_delay_loss 72 = 216 per config)
    diag_a_ir_tags = [
        ("A_analytic_S1_S15", "analytic", False, True, False),
        ("A_analytic_S1_S2", "analytic", True, True, False),
        ("A_runN_S1_S15", str(RUNN_CKPT), False, True, False),
        ("A_runN_S1_S2", str(RUNN_CKPT), True, True, True),
    ]
    for tag, ckpt, use_s2, use_proj, use_vor in diag_a_ir_tags:
        for s in range(730000, 730008):
            for sp in splits:
                for c in ("gate_bend", "gate_slalom", "gate_split"):
                    ir_jobs.append(dict(tag=tag, bucket="turns_visible", course=c, split=sp, seed=s, sensor="exact_visible", delay=0, profile=None, ckpt=ckpt, use_s2=use_s2, use_proj=use_proj, use_vor=use_vor))
        for s in range(740000, 740008):
            for sp in splits:
                for j_idx in range(3):
                    ir_jobs.append(dict(tag=tag, bucket="blind_rand_occ", course="blind_rand_occ", split=sp, seed=s + j_idx * 100, sensor="exact_visible", delay=0, profile=None, ckpt=ckpt, use_s2=use_s2, use_proj=use_proj, use_vor=use_vor))
        for idx_s, s in enumerate(range(735000, 735008)):
            for sp in splits:
                for c in ("fast_cut_in", "dyna_barn", "gate_sync"):
                    prof = profs[idx_s % len(profs)] if c == "gate_sync" else None
                    ir_jobs.append(dict(tag=tag, bucket="B4_delay_loss", course=c, split=sp, seed=s, sensor="exact_repaired", delay=2, profile=prof, ckpt=ckpt, use_s2=use_s2, use_proj=use_proj, use_vor=use_vor))

    # Diag C: 3 proposers (unbiased analytic, proj-trained RunN, zero-trained V1) x 2 backup fields (zero vs proj)
    # on turns_visible (72) AND turns_tracked (72) with unified S1+S1.5+S2 (vor OFF for clean parity!)
    diag_c_tags = [
        ("C_analytic_zero", "analytic", True, False, False),
        ("C_analytic_proj", "analytic", True, True, False),
        ("C_runN_zero", str(RUNN_CKPT), True, False, False),
        ("C_runN_proj", str(RUNN_CKPT), True, True, False),
        ("C_v1_zero", str(V1_CKPT), True, False, False),
        ("C_v1_proj", str(V1_CKPT), True, True, False),
    ]
    for tag, ckpt, use_s2, use_proj, use_vor in diag_c_tags:
        for bkt, sens in (("turns_visible", "exact_visible"), ("turns_tracked", "exact_tracked")):
            for s in range(730000, 730008):
                for sp in splits:
                    for c in ("gate_bend", "gate_slalom", "gate_split"):
                        ir_jobs.append(dict(tag=tag, bucket=bkt, course=c, split=sp, seed=s, sensor=sens, delay=0, profile=None, ckpt=ckpt, use_s2=use_s2, use_proj=use_proj, use_vor=use_vor))

    print(f"\n[Diag A & C — IR-SIM] Running {len(ir_jobs)} episodes on {a.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_ir_init) as pool:
        ir_rows = list(pool.map(_ir_diag_worker, ir_jobs, chunksize=4))
    with (a.out / "irsim_stage0.jsonl").open("w") as f:
        for r in ir_rows:
            f.write(json.dumps(r) + "\n")

    diag_a_ir = {}
    print(f"=== Diag A (IR-SIM, fixed P0-2 verifier, {perf_counter()-t1:.1f}s) ===")
    for tag, *_ in diag_a_ir_tags:
        diag_a_ir[tag] = {bkt: _summarize_ir(ir_rows, tag, bkt) for bkt in ("turns_visible", "blind_rand_occ", "B4_delay_loss")}
        tv = diag_a_ir[tag]["turns_visible"]
        bl = diag_a_ir[tag]["blind_rand_occ"]
        b4 = diag_a_ir[tag]["B4_delay_loss"]
        print(f"  {tag:18s} | vis: {tv['strict']:5.1f}% (S2={tv['s2']:4.1f}%) | blind: {bl['strict']:5.1f}% (S2={bl['s2']:4.1f}%) | B4: {b4['strict']:5.1f}% (S2={b4['s2']:4.1f}%) | p50={tv['p50_ms']}ms")
    summary["diag_a_irsim"] = diag_a_ir

    diag_c = {}
    print("\n=== Diag C (F2^zero vs F2^proj Stop-Loss Check, VoR=OFF, fixed P0-2 verifier) ===")
    for tag, *_ in diag_c_tags:
        diag_c[tag] = {bkt: _summarize_ir(ir_rows, tag, bkt) for bkt in ("turns_visible", "turns_tracked")}
        tv = diag_c[tag]["turns_visible"]
        tt = diag_c[tag]["turns_tracked"]
        print(f"  {tag:18s} | visible: Strict={tv['strict']:5.2f}% Arr={tv['arr']:5.2f}% CR={tv['cr']:4.2f}% S2={tv['s2']:4.1f}% | tracked: Strict={tt['strict']:5.2f}% Arr={tt['arr']:5.2f}% CR={tt['cr']:4.2f}% S2={tt['s2']:4.1f}%")
    summary["diag_c_f2_stoploss"] = diag_c

    # -----------------------------------------------------------------------
    # 3. Diag A — FleetWorld Limo (64) & Scout (64): Analytic vs RunN (fixed P0-2 verifier)
    # -----------------------------------------------------------------------
    t2 = perf_counter()
    f_pays = [make_fleet_scenario(rk, sc, sd) for rk in ("limo", "scout") for sc in SCENARIO_NAMES for sd in range(960000, 960016)]
    f_tags = [
        ("A_analytic_S1_S15", "analytic", False, True),
        ("A_analytic_S1_S2", "analytic", True, True),
        ("A_runN_S1_S15", str(RUNN_CKPT), False, True),
        ("A_runN_S1_S2", str(RUNN_CKPT), True, True),
        ("A_runN_zero_S1_S2", str(RUNN_CKPT), True, False),
    ]
    f_jobs = []
    for tag, ckpt, use_s2, use_proj in f_tags:
        for i in range(0, len(f_pays), 4):
            f_jobs.append(dict(tag=tag, ckpt=ckpt, use_s2=use_s2, use_proj=use_proj, payloads=f_pays[i:i+4]))

    print(f"\n[Diag A — FleetWorld Limo+Scout] Running {len(f_tags)*len(f_pays)} episodes on {a.workers} workers...", flush=True)
    f_rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        for ch in pool.map(_fleet_diag_worker, f_jobs):
            f_rows.extend(ch)
    with (a.out / "fleet_stage0.jsonl").open("w") as f:
        for r in f_rows:
            f.write(json.dumps(r) + "\n")

    diag_a_fleet = {}
    print(f"=== Diag A (FleetWorld, fixed P0-2 verifier, {perf_counter()-t2:.1f}s) ===")
    for tag, *_ in f_tags:
        diag_a_fleet[tag] = {}
        for rk in ("limo", "scout"):
            sub = [r for r in f_rows if r["tag"] == tag and r["robot"] == rk]
            diag_a_fleet[tag][rk] = dict(
                n=len(sub),
                strict=round(100.0 * np.mean([r["strict"] for r in sub]), 2),
                nocoll=round(100.0 * np.mean([r["nocoll"] for r in sub]), 2),
                cr=round(100.0 * np.mean([r["collided"] for r in sub]), 2),
                s2=round(100.0 * np.mean([r["s2_rate"] for r in sub]), 1),
                s15=round(100.0 * np.mean([r["s15_rate"] for r in sub]), 1),
                p50_ms=round(float(np.median([r["p50_ms"] for r in sub])), 2),
            )
        li, sc = diag_a_fleet[tag]["limo"], diag_a_fleet[tag]["scout"]
        print(f"  {tag:18s} | Limo: Strict={li['strict']:5.2f}% CR={li['cr']:4.2f}% S2={li['s2']:4.1f}% p50={li['p50_ms']}ms | Scout: Strict={sc['strict']:5.2f}% CR={sc['cr']:4.2f}% S2={sc['s2']:4.1f}% p50={sc['p50_ms']}ms")
    summary["diag_a_fleet"] = diag_a_fleet

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[STAGE 0 COMPLETE] -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
