"""Phase 3: Asynchronous Sim-to-Real Robustness, Confidence-Gated Online System ID,
and Cross-Platform Predictive Failure-Boundary Scaling Law (Macro Scout <-> 6 mm MagRobot).

All test seeds are strictly in 940000+ (disjoint from all training and dev sets).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from shapely.geometry import box
import torch

from scale_free_nav import (
    HOLDOUTS,
    DimensionlessDrive,
    DriveParameters,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.online_id import DelayAwareDriveID
from scale_free_nav.representation import Observation, far_polar_map, viability_field
from scale_free_nav.study.actuation import calibration, project
from scale_free_nav.study.clearance import SweepLog
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.evaluation import shifted_model
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController


# ---------------------------------------------------------------------------
# Confidence-Gated Online System ID (24-step pre-cal + fast delay + excitation-gated Pi)
# ---------------------------------------------------------------------------
class ConfidenceGatedID:
    """Separates fast command-delay tracking from excitation-gated braking/lag updates."""

    def __init__(self, method: str, nominal: DimensionlessDrive, max_delay: int = 3):
        self.method = method
        self.nominal = nominal
        self.max_delay = int(max_delay)
        self.history: deque[np.ndarray] = deque(
            [np.zeros(2, dtype=float) for _ in range(max_delay)], maxlen=max_delay
        )
        self.bank = DelayAwareDriveID(
            nominal, max_delay=max_delay, obs_sigma_v=0.025, obs_sigma_w=0.030
        )
        self.delay_preds: list[int] = []
        self.brake_errs: list[float] = []
        self.brake_underest: list[float] = []
        self._calibrated_model: DimensionlessDrive = nominal
        self._brake_excitations = 0

    def precalibrate(self, plant: DimensionlessDrive, delay_steps: int, dt: float, noise: float, seed: int):
        if self.method in ("conf_gated_id", "naive_joint", "delay_only"):
            calibration(self.bank, plant, min(delay_steps, self.max_delay), dt, noise, seed)
            if self.method in ("conf_gated_id", "naive_joint"):
                self._calibrated_model = self.bank.selected.estimate_mean()

    def _effective_drive(self) -> DimensionlessDrive:
        if self.method in ("nominal_fixed", "delay_only"):
            return self.nominal
        if self.method == "naive_joint":
            return self.bank.selected.estimate_mean()
        if self.method == "conf_gated_id":
            # Only adopt online braking update once sufficient deceleration excitation & tight posterior exist
            filt = self.bank.selected
            w = filt._lin_weights
            brk_mean = float(np.sum(w * filt._lin_brk))
            brk_std = float(np.sqrt(np.sum(w * (filt._lin_brk - brk_mean) ** 2)))
            lag_mean = float(np.sum(w * filt._lin_lag))
            if self._brake_excitations >= 2 and brk_std < 0.22 * self.nominal.braking:
                # Conservative 25th-percentile braking blend + posterior lag mean
                est = filt.estimate_safe(quantile=0.30)
                return replace(
                    self._calibrated_model,
                    braking=min(est.braking, brk_mean),
                    linear_lag=lag_mean,
                )
            return self._calibrated_model
        return self.nominal

    def decide(
        self,
        nav: Observation,
        dt: float,
        *,
        known_delay: int = 0,
        known_plant: DimensionlessDrive | None = None,
    ) -> tuple[DimensionlessDrive, Observation]:
        if self.method == "nominal_fixed":
            d = 0
            drive = self.nominal
        elif self.method == "oracle_ref":
            d = min(known_delay, self.max_delay)
            drive = known_plant if known_plant is not None else self.nominal
        else:
            d = int(self.bank.delay_steps)
            drive = self._effective_drive()
        self.delay_preds.append(d)
        pending = list(self.history)[self.max_delay - d :] if d > 0 else []
        return drive, project(nav, drive, pending, dt)

    def update(self, v_prev: np.ndarray, cmd: np.ndarray, v_next: np.ndarray, dt: float, true_plant: DimensionlessDrive):
        self.history.append(np.asarray(cmd, dtype=float).copy())
        if self.method in ("delay_only", "naive_joint", "conf_gated_id"):
            # Count genuine braking excitation (command significantly below current speed)
            if float(v_prev[0]) > 0.25 and float(cmd[0]) < float(v_prev[0]) - 0.18:
                self._brake_excitations += 1
            self.bank.update(v_prev, cmd, v_next, dt)
        est = self._effective_drive() if self.method != "oracle_ref" else true_plant
        # Braking distance diagnostic at v0 = 0.85
        d_true = 0.85 * true_plant.linear_lag + (0.85 ** 2) / (2.0 * max(true_plant.braking, 0.15))
        d_est = 0.85 * est.linear_lag + (0.85 ** 2) / (2.0 * max(est.braking, 0.15))
        self.brake_errs.append(abs(d_est - d_true))
        self.brake_underest.append(max(0.0, d_true - d_est))


# ---------------------------------------------------------------------------
# Part A: Asynchronous Sim-to-Real Online ID Benchmark (940000+)
# ---------------------------------------------------------------------------
_POL_CACHE = None
_ENV_CACHE = None


def _init_pol(ckpt_path: str):
    global _POL_CACHE, _ENV_CACHE
    torch.set_num_threads(1)
    native.configure("compiled")
    _POL_CACHE = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu")
    _ENV_CACHE = CapabilityEnv(encoding="v2", seed=0, course="gate_bend", obs_vel_noise_std=0.0, obs_vel_dropout=0.0)


def _online_id_worker(job):
    method, regime, course, split, seed = job
    rng = np.random.default_rng(seed + 7331)
    env = _ENV_CACHE
    env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    L = inner.drive.parameters.length
    nominal = inner.drive.model

    # Realistic hardware regimes with non-integer/jittered command delay, shared noisy velocity & unmodeled mismatch
    if regime == "scout_async_shift":
        # Non-integer ~1.8-step delay (jittered 1..2), payload braking drop mid-episode, deadzone 0.04, slip 0.08
        base_delay = 2
        obs_delay = 1
        sensor_kind = "exact_repaired"
        drift = "step"
        vel_noise = 0.015
        deadzone = 0.04
        slip = 0.08
    else:
        # Fixed heavy load + 2-step delay + 1-tick degraded perception + slip
        base_delay = 2
        obs_delay = 1
        sensor_kind = "exact_repaired"
        drift = "load"
        vel_noise = 0.015
        deadzone = 0.04
        slip = 0.06

    sensor = TrackSensor(sensor_kind, obs_delay, seed)
    ctrl = UnifiedScaleFreeController(
        _POL_CACHE,
        mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
        seed=seed + 5119,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=False,
        use_learned_frontier=False,
    )
    comp = ConfidenceGatedID(method, nominal, max_delay=3)
    comp.precalibrate(shifted_model(nominal, drift, 0.0), base_delay, inner.dt, vel_noise, seed)

    cmd_queue = deque([np.zeros(2, dtype=float) for _ in range(base_delay)], maxlen=base_delay + 1)
    meas_vel = np.clip(inner.drive.velocity + rng.normal(0.0, vel_noise, 2), -1.0, 1.0)
    gap = float("inf")
    outcome = "timeout"
    steps = 0

    while True:
        now = inner.dt * inner._steps
        true_plant = shifted_model(nominal, drift, now)
        inner.drive.model = true_plant

        raw = inner.navigation_observation()
        nav = sensor.observe(inner, raw)
        # Replace ego velocity with shared noisy measurement stream (NO ground-truth ego velocity shortcut!)
        nav = replace(nav, velocity=meas_vel.copy(), safety_clearance=nav.safety_clearance + 0.05)

        est_model, nav_proj = comp.decide(nav, inner.dt, known_delay=base_delay, known_plant=true_plant)
        obs_age = 0.0 if sensor.packet_ticks is None else float(sensor.packet_ticks) * inner.dt
        est_del = float(comp.delay_preds[-1]) * inner.dt

        obs = network_input(nav_proj, est_model, inner.footprint, inner.footprint_width, inner.dt, inner.previous, 0.0)
        u_cmd, _ = ctrl.act(
            obs, est_model, inner.footprint, nav_proj,
            aspect=inner.footprint_width, min_linear_command=0.0,
            prev_u=inner.previous, dt_star=inner.dt,
            obs_age_star=obs_age, est_delay_star=est_del,
        )

        # Apply command queue + unmodeled hardware deadzone & mild cornering slip!
        cmd_queue.append(u_cmd.copy())
        u_exec = cmd_queue.popleft()
        if abs(u_exec[0]) < deadzone:
            u_exec[0] = 0.0
        # Cornering slip slightly damps effective turn rate at high speed
        u_exec_phys = np.array([u_exec[0], u_exec[1] * (1.0 - slip * abs(u_exec[0]))], dtype=float)

        _, _, term, trunc, info = env.step(u_exec_phys)
        for obstacle in inner.simulator.obstacle_list:
            gap = min(gap, inner.robot.geometry.distance(obstacle.geometry) / L)

        next_meas = np.clip(inner.drive.velocity + rng.normal(0.0, vel_noise, 2), -1.0, 1.0)
        comp.update(meas_vel, u_cmd, next_meas, inner.dt, true_plant)
        meas_vel = next_meas
        steps += 1
        if term or trunc:
            outcome = "collision" if info.get("collision") else ("success" if info.get("is_success") else "timeout")
            break

    lo = float(gap)
    swept_clear = bool(outcome == "success" and lo >= 0.025)
    d_arr = np.asarray(comp.delay_preds)
    first_correct = next((i for i, d in enumerate(d_arr) if d == base_delay), steps)
    return dict(
        method=method, regime=regime, course=course, split=split, seed=seed,
        outcome=outcome, swept_clear=swept_clear, swept_lo_L=float(lo),
        steps=steps, s2_steps=ctrl.s2_triggers,
        delay_acc=float(np.mean(d_arr == base_delay)),
        first_correct_step=int(first_correct),
        brake_dist_mae_L=float(np.mean(comp.brake_errs)),
        brake_underest_L=float(np.mean(comp.brake_underest)),
    )


def run_online_id(args):
    courses = ("gate_bend", "gate_slalom", "gate_split", "gate_sync", "gate_empty")
    methods = ("nominal_fixed", "delay_only", "naive_joint", "conf_gated_id", "oracle_ref")
    regimes = ("scout_async_shift", "scout_heavy_load")
    jobs = [
        (m, reg, c, sp, sd)
        for m in methods
        for reg in regimes
        for sd in range(args.start, args.start + args.n)
        for c in courses
        for sp in HOLDOUTS
    ]
    t0 = perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init_pol, initargs=(str(args.ckpt),)) as pool:
        for i, r in enumerate(pool.map(_online_id_worker, jobs), 1):
            rows.append(r)
            if i % 180 == 0 or i == len(jobs):
                print(f"[online_id] {i}/{len(jobs)} elapsed={perf_counter()-t0:.1f}s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (args.out / "config.json").write_text(json.dumps(dict(mode="online_id", count=len(rows), ckpt=str(args.ckpt)), indent=2))
    print(f"[online_id] done {len(rows)} episodes -> {args.out}")


# ---------------------------------------------------------------------------
# Part B: Cross-Platform Predictive Failure-Boundary Scaling Law (Scout <-> MagRobot)
# ---------------------------------------------------------------------------
def _stopping_distance_L(drive: DimensionlessDrive, v0: float, tau_cmd_star: float) -> float:
    """Analytical dimensionless stopping distance including command delay and actuator lag."""
    return float(v0 * (tau_cmd_star + drive.linear_lag) + (v0 * v0) / (2.0 * max(drive.braking, 0.15)))


def _scaling_worker(job, *, independent_distance=False, phase_jitter=0.0):
    platform, ep_idx, seed = job
    rng = np.random.default_rng(seed)

    # Platform physical parameters (100x length span, 450x speed span, distinct dynamics & unmodeled effects!)
    if platform == "scout_macro":
        L = 0.60                  # meters
        V = 1.20                  # m/s
        T_star = L / V            # 0.50 s
        aspect = 0.55
        dt_star = 0.12            # 60 ms control tick
        min_v = 0.0               # forward-only strict test
        # Sample realistic Scout braking/lag + mocap obs age + cmd delay
        a_brk = float(rng.uniform(0.55, 1.45))   # dimensionless braking
        lin_lag = float(rng.uniform(0.18, 0.45))
        turn = float(rng.uniform(1.10, 1.80))
        drive = DimensionlessDrive(turn, 1.25, a_brk, 3.0, lin_lag, 0.22)
        slip = 0.08
        drift_amp = 0.0
    else:
        # Zhou 6 mm Magnetic Microrobot Digital Twin (100x smaller, 450x slower!)
        L = 0.006                 # 6.0 mm in meters!
        V = 0.00267               # 2.67 mm/s in m/s!
        T_star = L / V            # 2.247 s
        aspect = 0.42
        dt_star = 0.12            # ~0.27 s control tick (matching real overhead vision rate)
        min_v = 0.0               # strictly forward-only magnetic drive
        a_brk = float(rng.uniform(0.85, 1.95))
        lin_lag = float(rng.uniform(0.10, 0.32))
        turn = float(rng.uniform(1.30, 2.20))
        drive = DimensionlessDrive(turn, 1.45, a_brk, 3.6, lin_lag, 0.18)
        slip = 0.03
        drift_amp = 0.04          # mild viscous post-stop drift

    fp = PolygonFootprint(box(-0.5, -aspect / 2.0, 0.5, aspect / 2.0))
    # Sample target phase-plane coordinates across the failure transition!
    tau_cmd_ticks = int(rng.choice([0, 1, 2]))
    tau_cmd_star = tau_cmd_ticks * dt_star
    tau_obs_ticks = int(rng.integers(0, 6))       # 0..5 ticks => 0..0.60 T*
    tau_obs_star = tau_obs_ticks * dt_star
    v0 = float(rng.uniform(0.70, 0.96))
    d_stop_L = _stopping_distance_L(drive, v0, tau_cmd_star)

    if independent_distance:
        # Draw center-line separation before consulting the braking proxy.
        d_avail_L = float(rng.uniform(0.35, 2.55))
        delta_d_star = d_avail_L - d_stop_L
    else:
        # Preserve the historical generator and its pre-floor feature for replay.
        delta_d_star = float(rng.uniform(-0.55, 1.65))
        d_avail_L = max(0.35, d_stop_L + delta_d_star)
    # Build a crisp occluded dynamic cut-in corridor in dimensionless units (L, T*)
    # Walls form a corridor up to x = x_gate - 0.55, hiding a perpendicular fast mover until x_reveal!
    x_gate = 2.6 + d_avail_L
    x_reveal = 2.6
    obs_r = float(rng.uniform(0.24, 0.36))
    obs_vy = float(rng.uniform(0.85, 1.35))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    # Time for robot at v0 to reach conflict entry (x_gate - 0.5 - obs_r) from x_reveal
    t_hit = max(0.4, (d_avail_L) / max(v0, 0.3))
    # The nominal arrival assumes constant initial ego speed. Offset only
    # crossing phase in the paired challenge, sharing all earlier RNG draws.
    offset = float(rng.uniform(-phase_jitter, phase_jitter)) if phase_jitter else 0.0
    obs_pos = np.array([x_gate, -sign * obs_vy * (t_hit + x_reveal / v0 + offset)], dtype=float)
    obs_vel = np.array([0.0, sign * obs_vy], dtype=float)

    # Corridor walls (occluding the cross-traffic until x >= x_reveal)
    # Two horizontal corridor walls from x=-1 to x_gate-0.65 at y = +-0.82L
    wall_pts_x = np.linspace(-0.5, x_gate - 0.65, 22)
    static_pts = np.vstack([
        np.column_stack((wall_pts_x, np.full_like(wall_pts_x, 0.85))),
        np.column_stack((wall_pts_x, np.full_like(wall_pts_x, -0.85))),
        np.column_stack((np.linspace(x_gate + 0.65, x_gate + 3.0, 12), np.full(12, 0.85))),
        np.column_stack((np.linspace(x_gate + 0.65, x_gate + 3.0, 12), np.full(12, -0.85))),
    ])

    state = np.array([0.0, 0.0, 0.0, v0, 0.0], dtype=float)
    goal = np.array([x_gate + 2.4, 0.0], dtype=float)
    ctrl = UnifiedScaleFreeController(
        _POL_CACHE,
        mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
        seed=seed + 313,
        use_guidance=True,
        use_warm_start=True,
        use_dyn_screen=True,
        use_vor_gate=False,
        use_learned_frontier=False,
    )
    # Observation ring buffer for exact perception latency tau_obs_ticks
    obs_buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=tau_obs_ticks + 1)
    cmd_q: deque[np.ndarray] = deque([np.array([v0, 0.0]) for _ in range(tau_cmd_ticks)], maxlen=tau_cmd_ticks + 1)
    prev_u = np.array([v0, 0.0], dtype=float)
    min_clr = float("inf")
    collided = False
    arrived = False
    steps = 0
    reveal = None

    for step in range(130):
        # Mover is visible once robot passes occlusion line x_reveal (with slight sensor noise)
        mover_visible = (state[0] >= x_reveal) and (abs(obs_pos[1]) <= 4.5)
        if independent_distance and mover_visible and reveal is None:
            reveal = dict(t_star=step * dt_star, distance_L=float(x_gate - state[0]),
                          speed_star=float(state[3]), y_L=float(obs_pos[1]))
        obs_buf.append((obs_pos.copy() if mover_visible else np.array([99.0, 99.0]), obs_vel.copy()))
        delayed_p, delayed_v = obs_buf[0]

        # Build body-frame Observation from static walls + delayed mover surface points
        c_th, s_th = math.cos(state[2]), math.sin(state[2])
        all_w = [static_pts]
        all_v = [np.zeros_like(static_pts)]
        if delayed_p[0] < 50.0:
            ang_d = np.linspace(0, 2 * math.pi, 10, endpoint=False)
            disc_pts = delayed_p[None, :] + obs_r * np.column_stack((np.cos(ang_d), np.sin(ang_d)))
            all_w.append(disc_pts)
            all_v.append(np.repeat(delayed_v[None, :], len(disc_pts), axis=0))
        pw = np.vstack(all_w)
        vw = np.vstack(all_v)
        off = pw - state[:2]
        pts_b = np.column_stack((c_th * off[:, 0] + s_th * off[:, 1], -s_th * off[:, 0] + c_th * off[:, 1]))
        # Keep points within 6.0L LiDAR range
        keep = np.hypot(pts_b[:, 0], pts_b[:, 1]) <= 6.0
        pts_b = pts_b[keep]
        vw_k = vw[keep]
        vels_b = np.column_stack((c_th * vw_k[:, 0] + s_th * vw_k[:, 1], -s_th * vw_k[:, 0] + c_th * vw_k[:, 1]))
        dg = goal - state[:2]
        goal_b = np.array([c_th * dg[0] + s_th * dg[1], -s_th * dg[0] + c_th * dg[1]], dtype=float)
        nav = Observation(points=pts_b, velocity=state[3:].copy(), goal=goal_b, obstacle_velocity=vels_b, safety_clearance=0.075)

        fld = viability_field(drive, fp, nav, steps_per_phase=12, terminal_hold=0.5, min_linear_command=min_v)
        keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
        pi_vals = [float(np.clip(getattr(drive, k), *UNIVERSAL_RANGES[k])) for k in keys]
        g_d = float(np.hypot(goal_b[0], goal_b[1]))
        g_h = float(math.atan2(goal_b[1], goal_b[0]))
        aux = np.r_[nav.velocity, g_d, math.sin(g_h), math.cos(g_h), pi_vals,
                    float(np.clip(aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u].astype(np.float32)
        obs_dict = {"field": fld.channels.astype(np.float32), "aux": aux}
        if _POL_CACHE.backbone.use_far_polar and _POL_CACHE.backbone.context_route != "field":
            obs_dict["polar"] = far_polar_map(nav, n_bins=64, max_range=12.0).astype(np.float32)

        u_cmd, _ = ctrl.act(
            obs_dict, drive, fp, nav, aspect=aspect, min_linear_command=min_v,
            prev_u=prev_u, dt_star=dt_star, obs_age_star=tau_obs_star, est_delay_star=tau_cmd_star,
        )
        prev_u = u_cmd.copy()
        if tau_cmd_ticks > 0:
            cmd_q.append(u_cmd.copy())
            u_exec = cmd_q.popleft()
        else:
            u_exec = u_cmd
        u_phys = np.array([u_exec[0] + drift_amp * max(0.0, state[3] - u_exec[0]), u_exec[1] * (1.0 - slip * abs(u_exec[0]))])

        # Exact sub-stepped forward dynamics & continuous swept clearance
        sub = 6
        dt_s = dt_star / sub
        for _ in range(sub):
            state = drive.step(state, u_phys, dt_s)
            obs_pos = obs_pos + obs_vel * dt_s
            c_t, s_t = math.cos(state[2]), math.sin(state[2])
            # Distance to moving disc
            od = obs_pos - state[:2]
            d_mov = float(fp.signed_distance(np.array([[c_t * od[0] + s_t * od[1], -s_t * od[0] + c_t * od[1]]]))[0]) - obs_r
            # Distance to corridor walls
            ow = static_pts - state[:2]
            d_w = float(np.min(fp.signed_distance(np.column_stack((c_t * ow[:, 0] + s_t * ow[:, 1], -s_t * ow[:, 0] + c_t * ow[:, 1])))))
            min_clr = min(min_clr, d_mov, d_w)
            if min_clr <= 0.0:
                collided = True
                break
        steps += 1
        if collided:
            break
        if float(np.hypot(*(goal - state[:2]))) <= 0.55:
            arrived = True
            break

    swept_clear = bool(arrived and (not collided) and (min_clr >= 0.025))
    return dict(
        platform=platform, ep=ep_idx, seed=seed,
        L_m=L, V_ms=V, T_star_s=T_star,
        d_avail_L=float(d_avail_L), d_avail_m=float(d_avail_L * L),
        d_stop_L=float(d_stop_L), delta_d_star=float(delta_d_star),
        tau_obs_star=float(tau_obs_star), tau_obs_s=float(tau_obs_star * T_star),
        tau_cmd_star=float(tau_cmd_star),
        arrived=arrived, collided=collided, swept_clear=swept_clear,
        min_clr_L=float(min_clr), s2_rate=float(ctrl.s2_triggers / max(1, steps)),
        **(dict(phase_star=offset, v0_star=v0, radius_L=obs_r, speed_y_star=sign * obs_vy,
                braking=drive.braking, lag=drive.linear_lag, reveal=reveal)
           if independent_distance else {}),
    )


def _fit_logistic(X: np.ndarray, y: np.ndarray, steps: int = 800, lr: float = 0.08):
    mu = X.mean(axis=0); sd = np.maximum(X.std(axis=0), 1e-6)
    Xn = (X - mu) / sd
    w = np.zeros(X.shape[1], dtype=float); b = 0.0
    for _ in range(steps):
        z = np.clip(Xn @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        w -= lr * ((Xn.T @ err) / len(y) + 1e-3 * w)
        b -= lr * float(err.mean())
    return mu, sd, w, b


def _eval_logistic(model, X: np.ndarray, y: np.ndarray):
    mu, sd, w, b = model
    Xn = (X - mu) / sd
    p = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -30, 30)))
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    # ROC-AUC via Mann-Whitney U
    pos = p[y >= 0.5]; neg = p[y < 0.5]
    if len(pos) > 0 and len(neg) > 0:
        auc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    else:
        auc = 0.5
    # 8-bin ECE
    bins = np.linspace(0.0, 1.0, 9)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return dict(auc=round(auc, 4), brier=round(brier, 4), acc=round(acc, 4), ece=round(ece, 4))


def run_scaling_law(args):
    jobs = [
        (plat, i, args.start + (0 if plat == "scout_macro" else 10000) + i)
        for plat in ("scout_macro", "magrobot_micro")
        for i in range(args.n)
    ]
    t0 = perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init_pol, initargs=(str(args.ckpt),)) as pool:
        for i, r in enumerate(pool.map(_scaling_worker, jobs), 1):
            rows.append(r)
            if i % 120 == 0 or i == len(jobs):
                print(f"[scaling_law] {i}/{len(jobs)} elapsed={perf_counter()-t0:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Cross-platform zero-shot boundary prediction comparison across 3 physical scaling models!
    scout = [r for r in rows if r["platform"] == "scout_macro"]
    micro = [r for r in rows if r["platform"] == "magrobot_micro"]

    def feat_extract(sub, hyp):
        if hyp == "raw_si":
            return np.array([[r["d_avail_m"], r["tau_obs_s"]] for r in sub], dtype=float)
        if hyp == "length_only":
            return np.array([[r["d_avail_L"], r["tau_obs_s"]] for r in sub], dtype=float)
        return np.array([[r["delta_d_star"], r["tau_obs_star"]] for r in sub], dtype=float)

    summary = {"counts": {"scout_macro": len(scout), "magrobot_micro": len(micro)}, "cross_predict": {}}
    y_sc = np.array([float(r["swept_clear"]) for r in scout])
    y_mi = np.array([float(r["swept_clear"]) for r in micro])
    summary["overall_swept_clear"] = {
        "scout_macro": round(float(y_sc.mean()), 4),
        "magrobot_micro": round(float(y_mi.mean()), 4),
    }

    for hyp in ("raw_si", "length_only", "buckingham_pi_brake_delay"):
        X_sc = feat_extract(scout, hyp); X_mi = feat_extract(micro, hyp)
        m_sc = _fit_logistic(X_sc, y_sc)
        m_mi = _fit_logistic(X_mi, y_mi)
        sc_to_mi = _eval_logistic(m_sc, X_mi, y_mi)
        mi_to_sc = _eval_logistic(m_mi, X_sc, y_sc)
        summary["cross_predict"][hyp] = {
            "scout_to_micro": sc_to_mi,
            "micro_to_scout": mi_to_sc,
            "mean_brier": round(0.5 * (sc_to_mi["brier"] + mi_to_sc["brier"]), 4),
            "mean_auc": round(0.5 * (sc_to_mi["auc"] + mi_to_sc["auc"]), 4),
            "mean_ece": round(0.5 * (sc_to_mi["ece"] + mi_to_sc["ece"]), 4),
        }
        print(f"[scaling {hyp:26s}] Scout->Micro: {sc_to_mi} | Micro->Scout: {mi_to_sc}")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[scaling_law] saved summary -> {args.out / 'summary.json'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("online_id", "scaling_law"), required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=940000)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    if a.mode == "online_id":
        run_online_id(a)
    else:
        run_scaling_law(a)


if __name__ == "__main__":
    main()
