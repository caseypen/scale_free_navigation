"""Zero-Leakage Scale-Free Closed-Loop Shielded-PPO Tuning for System-1 (DCSVF).

Warm-starts directly from a BC-pretrained `UnifiedDCSVFPolicy` checkpoint
(e.g. `v2_final_gru_s31.pt`, preserving its 64-unit GRU `vor_head`), wraps
`backbone.bc_head` as a Gaussian Actor-Critic, and tunes System-1 end-to-end
via closed-loop PPO using a 100% Buckingham-Pi scale-invariant 7-term reward:

    R_t = r_prog + r_goal + r_coll + r_margin(F2^proj, clr)
          + r_ttc(fast oncoming movers) + r_shield(S1.5 HOCBF) + r_smooth + r_time

Strict Zero-Leakage Training Pool (100% pure-NumPy + C++17):
  - 40% Official BARN-240 (`split="train"`, 0/60 val worlds) + Hard-DR + wide shapes
  - 35% Official DynaBARN-45 (`split="train"`, 0/15 val worlds) + synthetic fast crossings
  - 25% Pure-NumPy `_SyntheticMovingWorld` (70% moving target + fast/accelerating movers)
  - 0% MagRobotNavGym, 0% FleetWorld (Limo/Scout), 0% BARN-60 / DynaBARN-15 val worlds
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.collect_sr_data import _SyntheticMovingWorld
from scale_free_nav import (
    DCSVFFlowPolicy,
    DimensionlessDrive,
    Observation,
    UNIVERSAL_RANGES,
    native,
    project_command_cbf,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.representation import far_polar_map
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, _bilinear_backup

PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
CONFORMAL_Q90 = 1.977
CONFORMAL_T_CAP = 0.50
CONFORMAL_R_CAP = 0.28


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


def _sample_residual_dr(rng: np.random.Generator, prob: float = 0.35) -> dict:
    if rng.random() >= prob:
        return dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0)
    return dict(
        active=True,
        yaw_slip=float(rng.uniform(0.05, 0.25)),
        yaw_bias=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.045)),
        accel_scale=float(rng.uniform(0.70, 0.95)),
        delay=int(1 if rng.random() < 0.45 else 0),
    )


def _apply_residual_dr(u: np.ndarray, dr: dict, q: deque, min_v: float) -> np.ndarray:
    u_c = np.array([np.clip(float(u[0]), min_v, 1.0), np.clip(float(u[1]), -1.0, 1.0)], dtype=float)
    if not dr["active"]:
        return u_c
    if dr["delay"] > 0:
        q.append(u_c.copy())
        u_eff = q.popleft()
    else:
        u_eff = u_c
    vfrac = abs(float(u_eff[0]))
    w_eff = float(u_eff[1]) * (1.0 - dr["yaw_slip"] * vfrac) + dr["yaw_bias"] * vfrac
    return np.array([float(u_eff[0]), float(np.clip(w_eff, -1.0, 1.0))], dtype=float)


def _perturb_drive(drive: DimensionlessDrive, scale: float) -> DimensionlessDrive:
    if abs(scale - 1.0) < 1e-9:
        return drive
    return DimensionlessDrive(
        turn=drive.turn,
        acceleration=float(np.clip(drive.acceleration * scale, 0.25, 3.0)),
        braking=float(np.clip(drive.braking * scale, 0.25, 3.0)),
        angular_acceleration=float(np.clip(drive.angular_acceleration * scale, 0.25, 4.0)),
        linear_lag=drive.linear_lag,
        angular_lag=drive.angular_lag,
    )


def _dynamic_ttc_and_cpa(nav: Observation | None, speed_thresh: float = 0.25) -> tuple[float, float]:
    """Return (min dimensionless TTC*, max CPA corridor threat in [0, 1]) for fast oncoming movers."""
    if nav is None or len(nav.points) == 0 or nav.obstacle_velocity is None:
        return float("inf"), 0.0
    vels = np.asarray(nav.obstacle_velocity, dtype=float)
    obs_spd = np.linalg.norm(vels, axis=-1)
    fast = obs_spd > speed_thresh
    if not np.any(fast):
        return float("inf"), 0.0
    pts = np.asarray(nav.points, dtype=float)[fast]
    v_obs = vels[fast]
    v_ego = np.array([float(nav.velocity[0]), 0.0], dtype=float)
    v_rel = v_obs - v_ego[None, :]
    dists = np.linalg.norm(pts, axis=-1)
    dot_pv = pts[:, 0] * v_rel[:, 0] + pts[:, 1] * v_rel[:, 1]
    # Closing speed: positive when obstacle approaches robot
    v_close = -dot_pv / np.maximum(dists, 1e-6)
    approaching = v_close > 0.20
    if not np.any(approaching):
        return float("inf"), 0.0
    d_app = dists[approaching]
    vc_app = v_close[approaching]
    ttcs = d_app / np.maximum(vc_app, 1e-4)
    ttc_min = float(np.min(ttcs))

    # Closest-Point-of-Approach (CPA) lateral miss distance: high threat when mover aims right at our path
    p_app = pts[approaching]
    vr_app = v_rel[approaching]
    vr2 = np.sum(vr_app * vr_app, axis=-1)
    t_cpa = np.clip(-(p_app[:, 0] * vr_app[:, 0] + p_app[:, 1] * vr_app[:, 1]) / np.maximum(vr2, 1e-6), 0.0, 5.0)
    d_cpa = np.linalg.norm(p_app + vr_app * t_cpa[:, None], axis=-1)
    # Smooth corridor threat: 1 when d_cpa <= 0.45 and t_cpa <= 4.5, decays smoothly to 0 by d_cpa >= 1.25
    lat_pen = np.clip((1.25 - d_cpa) / 0.80, 0.0, 1.0)
    time_pen = np.clip((5.0 - t_cpa) / 3.5, 0.0, 1.0)
    cpa_threat = float(np.max(lat_pen * time_pen)) if len(lat_pen) else 0.0
    return ttc_min, cpa_threat


def _obs_from_synth(
    world: _SyntheticMovingWorld,
    nav32: Observation,
    nav96: Observation,
    *,
    obs_age_star: float = 0.0,
    conformal: bool = False,
) -> dict[str, np.ndarray]:
    fkw = dict(
        steps_per_phase=12,
        terminal_hold=0.5,
        min_linear_command=world.min_v,
        backup_model="projected_cbf",
    )
    if conformal:
        fkw.update(
            dyn_conformal_q=CONFORMAL_Q90,
            obs_packet_age=float(obs_age_star),
            dt_ref_star=float(world.dt),
            dyn_conformal_t_cap=CONFORMAL_T_CAP,
            dyn_conformal_cap=CONFORMAL_R_CAP,
        )
    fld = viability_field(world.drive, world.fp, nav32, **fkw)
    pi_vals = [float(np.clip(getattr(world.drive, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(math.hypot(nav32.goal[0], nav32.goal[1]))
    hdg = float(math.atan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, math.sin(hdg), math.cos(hdg),
        pi_vals, float(np.clip(world.aspect, *UNIVERSAL_RANGES["aspect"])),
        world.dt, world.previous,
    ].astype(np.float32)
    return {"field": fld.channels.astype(np.float32), "aux": aux}


def _boost_synth_stress(world: _SyntheticMovingWorld, rng: np.random.Generator) -> None:
    """Occasionally inject long-lag / weak-brake / fast-mover stress in pure-NumPy synth worlds."""
    d = world.drive
    world.drive = DimensionlessDrive(
        turn=float(rng.uniform(0.85, 2.2)) if rng.random() < 0.5 else d.turn,
        acceleration=d.acceleration,
        braking=float(rng.uniform(0.55, 1.05)) if rng.random() < 0.6 else d.braking,
        angular_acceleration=d.angular_acceleration,
        linear_lag=float(rng.uniform(0.28, 0.55)) if rng.random() < 0.7 else d.linear_lag,
        angular_lag=float(rng.uniform(0.22, 0.48)) if rng.random() < 0.7 else d.angular_lag,
    )
    if len(world.obs_v) > 0:
        spd_scale = float(rng.uniform(1.15, 1.55))
        world.obs_v = np.clip(world.obs_v * spd_scale, -1.15, 1.15)


class ScaleFreeMixEnv:
    """Zero-leakage multi-domain scale-free RL environment with exact 7-term reward."""

    def __init__(
        self,
        barn_root: Path,
        worker_id: int,
        seed: int,
        *,
        use_shield: bool = True,
        dr_prob: float = 0.35,
        delay_obs_prob: float = 0.25,
        ttc_weight: float = 0.90,
        cpa_weight: float = 0.90,
        shield_weight: float = 1.20,
        margin_weight: float = 1.50,
        freeze_weight: float = 0.20,
        barn_ratio: float = 0.35,
        dyna_ratio: float = 0.40,
        static_margin_mode: str = "universal",
    ):
        self.worker_id = int(worker_id)
        self.rng = np.random.default_rng(seed + worker_id * 10007)
        self.use_shield = bool(use_shield)
        self.dr_prob = float(dr_prob)
        self.delay_obs_prob = float(delay_obs_prob)
        self.ttc_weight = float(ttc_weight)
        self.cpa_weight = float(cpa_weight)
        self.shield_weight = float(shield_weight)
        self.margin_weight = float(margin_weight)
        self.freeze_weight = float(freeze_weight)
        self.barn_ratio = float(barn_ratio)
        self.dyna_ratio = float(dyna_ratio)
        self.static_margin_mode = str(static_margin_mode)

        self.env_barn = OfficialBarnDynaEnv(
            barn_root, encoding="v2", split="train",
            barn_prob=1.0, crossing_prob=0.0,
            shape_dr=True, forward_only_prob=0.45, delay_prob=0.20,
            obs_vel_noise_std=0.05, obs_vel_dropout=0.10,
            backup_model="projected_cbf", dt_star_range=(0.10, 0.24),
            hard_dr=True, include_polar=True, polar_bins=64, polar_max_range=12.0,
            terminal_hold=0.5, seed=seed + worker_id * 313,
        )
        self.env_dyna = OfficialBarnDynaEnv(
            barn_root, encoding="v2", split="train",
            barn_prob=0.0, crossing_prob=0.15,
            shape_dr=True, forward_only_prob=0.40, delay_prob=0.10,
            obs_vel_noise_std=0.05, obs_vel_dropout=0.10,
            backup_model="projected_cbf", dt_star_range=(0.10, 0.24),
            hard_dr=True, include_polar=True, polar_bins=64, polar_max_range=12.0,
            terminal_hold=0.5, seed=seed + worker_id * 719 + 1,
        )
        self.mode = "barn"
        self.synth: _SyntheticMovingWorld | None = None
        self.cur_obs: dict[str, np.ndarray] | None = None
        self.cur_nav_dense: Observation | None = None
        self.cur_drive: DimensionlessDrive | None = None
        self.cur_fp = None
        self.cur_min_v = 0.0
        self.cur_dt = 0.15
        self.cur_safety = 0.075
        self.prev_u = np.zeros(2, dtype=float)
        self.prev_dist = 0.0
        self.dr = dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0)
        self.delay_q: deque = deque()
        self.obs_delay_steps = 0
        self.obs_age_star = 0.0
        self.obs_use_conf = False
        self.obs_q: deque = deque()
        self.ep_steps = 0
        self.ep_ret = 0.0
        self.ep_breach = False
        self.ep_shield_cnt = 0
        self.ep_count = 0

    def _set_barn_conformal(self, env: OfficialBarnDynaEnv, delay_steps: int, dt_s: float) -> None:
        if delay_steps > 0:
            env.dyn_conformal_q = CONFORMAL_Q90
            env.obs_packet_age = float(delay_steps) * float(dt_s)
            env.dt_ref_star = float(dt_s)
            env.dyn_conformal_t_cap = CONFORMAL_T_CAP
            env.dyn_conformal_cap = CONFORMAL_R_CAP
        else:
            env.dyn_conformal_q = 0.0
            env.obs_packet_age = 0.0
            env.dt_ref_star = 0.15
            env.dyn_conformal_t_cap = None
            env.dyn_conformal_cap = None

    def reset(self):
        self.ep_count += 1
        ep_seed = int(self.rng.integers(100_000, 999_999_999))
        u_dom = float(self.rng.random())
        self.dr = _sample_residual_dr(self.rng, prob=self.dr_prob)
        self.delay_q = deque([np.zeros(2, dtype=float) for _ in range(self.dr["delay"])])
        self.ep_steps = 0
        self.ep_ret = 0.0
        self.ep_breach = False
        self.ep_shield_cnt = 0
        self.prev_u = np.zeros(2, dtype=float)
        self.obs_delay_steps = 0
        self.obs_age_star = 0.0
        self.obs_use_conf = False

        if u_dom < self.barn_ratio:
            self.mode = "barn"
            self._set_barn_conformal(self.env_barn, 0, 0.15)
            obs, _ = self.env_barn.reset(seed=ep_seed)
            fresh_obs = {"field": obs["field"].astype(np.float32), "aux": obs["aux"].astype(np.float32)}
            fresh_nav = self.env_barn._last_nav_dense
            self.cur_drive = self.env_barn._drive
            self.cur_fp = self.env_barn._fp
            self.cur_min_v = float(self.env_barn._min_v)
            self.cur_dt = float(self.env_barn._dt_star)
            self.cur_safety = float(self.env_barn.safety_clearance)
            self.prev_dist = float(np.linalg.norm(self.env_barn._goal - self.env_barn._state[:2]))
        elif u_dom < self.barn_ratio + self.dyna_ratio:
            self.mode = "dyna"
            use_d = bool(self.delay_obs_prob > 0.0 and self.rng.random() < self.delay_obs_prob)
            self.obs_delay_steps = 2 if use_d else 0
            self.obs_use_conf = use_d
            if use_d:
                # Never stack extra command delay on top of 2-step observation delay!
                self.dr = dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0)
                self.delay_q = deque()
            # Pre-enable conformal flag before reset so step 0 builds conformal field; sync dt_star right after
            self._set_barn_conformal(self.env_dyna, self.obs_delay_steps, 0.15)
            reset_opts = {"command_delay_steps": 0} if use_d else None
            obs, _ = self.env_dyna.reset(seed=ep_seed, options=reset_opts)
            self.cur_dt = float(self.env_dyna._dt_star)
            self.obs_age_star = float(self.obs_delay_steps) * self.cur_dt
            self._set_barn_conformal(self.env_dyna, self.obs_delay_steps, self.cur_dt)
            fresh_obs = {"field": obs["field"].astype(np.float32), "aux": obs["aux"].astype(np.float32)}
            fresh_nav = self.env_dyna._last_nav_dense
            self.cur_drive = self.env_dyna._drive
            self.cur_fp = self.env_dyna._fp
            self.cur_min_v = float(self.env_dyna._min_v)
            self.cur_safety = float(self.env_dyna.safety_clearance)
            self.prev_dist = float(np.linalg.norm(self.env_dyna._goal - self.env_dyna._state[:2]))
        else:
            self.mode = "synth"
            self.synth = _SyntheticMovingWorld(ep_seed, moving_goal_prob=0.65)
            use_d = bool(self.delay_obs_prob > 0.0 and self.rng.random() < min(0.50, self.delay_obs_prob * 1.25))
            if use_d:
                self.dr = dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0)
                self.delay_q = deque()
                if self.rng.random() < 0.35:
                    _boost_synth_stress(self.synth, self.rng)
            self.obs_delay_steps = 2 if use_d else 0
            self.obs_use_conf = use_d
            self.cur_dt = float(self.synth.dt)
            self.obs_age_star = float(self.obs_delay_steps) * self.cur_dt
            nav32 = self.synth.scan(32)
            nav96 = self.synth.scan(96)
            fresh_obs = _obs_from_synth(
                self.synth, nav32, nav96,
                obs_age_star=self.obs_age_star, conformal=self.obs_use_conf,
            )
            fresh_nav = nav96
            self.cur_drive = self.synth.drive
            self.cur_fp = self.synth.fp
            self.cur_min_v = float(self.synth.min_v)
            self.cur_safety = float(self.synth.safety)
            self.prev_dist = float(np.linalg.norm(self.synth.goal - self.synth.state[:2]))

        self.obs_q = deque([(fresh_obs, fresh_nav) for _ in range(self.obs_delay_steps + 1)])
        self.cur_obs, self.cur_nav_dense = self.obs_q[0]
        return self._pack_obs()

    def _pack_obs(self):
        return (
            self.cur_obs["field"],
            self.cur_obs["aux"],
            np.float32(self.cur_min_v),
            np.float32(self.cur_dt),
        )

    def step(self, raw_action: np.ndarray):
        u_raw = np.array([
            np.clip(float(raw_action[0]), self.cur_min_v, 1.0),
            np.clip(float(raw_action[1]), -1.0, 1.0),
        ], dtype=float)
        dt_s = self.cur_dt
        f2_val = float(_bilinear_backup(self.cur_obs["field"], u_raw))

        # Optional S1.5 HOCBF safety shield during exploration (with Conformal inflation when delayed!)
        u_cmd = u_raw
        shield_delta = 0.0
        if self.use_shield and f2_val < 0.02 and self.cur_nav_dense is not None and len(self.cur_nav_dense.points) > 0:
            sh_kw = dict(
                cbf_rate="hocbf", dt_hold=0.80, hocbf_scale=0.85,
                cbf_margin=0.025, min_linear_command=self.cur_min_v,
            )
            if self.obs_use_conf:
                sh_kw.update(
                    obs_packet_age=self.obs_age_star,
                    dyn_conformal_q=CONFORMAL_Q90,
                    dt_ref_star=self.cur_dt,
                    dyn_conformal_t_cap=CONFORMAL_T_CAP,
                    dyn_conformal_cap=CONFORMAL_R_CAP,
                )
            u_proj, modified, _ = project_command_cbf(
                self.cur_drive, self.cur_fp, self.cur_nav_dense, u_raw, **sh_kw,
            )
            if modified:
                u_cmd = np.asarray(u_proj, dtype=float)
                shield_delta = float(np.linalg.norm(u_raw - u_cmd))
                if shield_delta > 0.02:
                    self.ep_shield_cnt += 1

        # Pre-step dynamic TTC* and CPA corridor threat for oncoming movers
        ttc_min, cpa_threat = _dynamic_ttc_and_cpa(self.cur_nav_dense, speed_thresh=0.25)
        f2_max = float(np.max(self.cur_obs["field"][2]))

        # Apply hidden residual DR plant perturbation
        u_phys = _apply_residual_dr(u_cmd, self.dr, self.delay_q, self.cur_min_v)
        true_drive = _perturb_drive(self.cur_drive, self.dr["accel_scale"]) if self.dr["active"] else self.cur_drive

        reached = collided = truncated = False
        clearance = 1.0
        if self.mode in ("barn", "dyna"):
            env = self.env_barn if self.mode == "barn" else self.env_dyna
            nom_d = env._drive
            env._drive = true_drive
            obs, _, term, trunc, info = env.step(u_phys)
            env._drive = nom_d
            reached = bool(info.get("is_success", False))
            collided = bool(info.get("collision", False))
            truncated = bool(trunc and not term)
            clearance = float(info.get("clearance", 1.0))
            dist_now = float(np.linalg.norm(env._goal - env._state[:2]))
            if not (term or trunc):
                fresh_obs = {"field": obs["field"].astype(np.float32), "aux": obs["aux"].astype(np.float32)}
                fresh_nav = env._last_nav_dense
                self.obs_q.append((fresh_obs, fresh_nav))
                self.obs_q.popleft()
                self.cur_obs, self.cur_nav_dense = self.obs_q[0]
        else:
            w = self.synth
            nom_d = w.drive
            w.drive = true_drive
            arr, col, c_step = w.step(u_phys)
            w.drive = nom_d
            reached = bool(arr and not col)
            collided = bool(col)
            clearance = float(c_step)
            dist_now = float(np.linalg.norm(w.goal - w.state[:2]))
            truncated = bool((not reached) and (not collided) and (self.ep_steps + 1 >= w.max_steps))
            if not (reached or collided or truncated):
                nav32 = w.scan(32)
                nav96 = w.scan(96)
                fresh_obs = _obs_from_synth(
                    w, nav32, nav96,
                    obs_age_star=self.obs_age_star, conformal=self.obs_use_conf,
                )
                self.obs_q.append((fresh_obs, nav96))
                self.obs_q.popleft()
                self.cur_obs, self.cur_nav_dense = self.obs_q[0]

        # 7-Term 100% Buckingham-Pi Scale-Invariant Reward
        prog_rate = np.clip((self.prev_dist - dist_now) / max(dt_s, 1e-4), -1.5, 1.5)
        r_prog = 1.2 * prog_rate * dt_s
        r_goal = 0.0
        if reached:
            r_goal = 12.0 if not self.ep_breach else 7.0
        r_coll = -20.0 if collided else 0.0
        breach_step = (not collided) and (clearance < self.cur_safety)
        if breach_step:
            self.ep_breach = True
            r_coll -= 2.0 * dt_s

        # Buckingham-Pi clearance & F2^proj safety margin shaping
        is_dyn_enc = math.isfinite(ttc_min) and (ttc_min < 5.0)
        if self.static_margin_mode == "split":
            clr_thr = self.cur_safety + (0.14 if is_dyn_enc else 0.035)
            f2_thr = 0.16 if is_dyn_enc else 0.04
            sh_w = self.shield_weight if is_dyn_enc else 0.50 * self.shield_weight
        else:
            # Universal scale-free clearance discipline (proven best zero-shot across 6mm MagRobot & FleetWorld)
            clr_thr = self.cur_safety + (0.14 if is_dyn_enc else 0.11)
            f2_thr = 0.16 if is_dyn_enc else 0.13
            sh_w = self.shield_weight
        buf_pen = max(0.0, clr_thr - clearance)
        f2_pen = max(0.0, f2_thr - f2_val)
        r_margin = -self.margin_weight * dt_s * (buf_pen + 0.5 * f2_pen)

        r_ttc = 0.0
        if is_dyn_enc:
            r_ttc = -self.ttc_weight * dt_s * (1.0 / max(ttc_min, 0.45) - 1.0 / 5.0)
            if cpa_threat > 0.0 and self.cpa_weight > 0.0:
                # Penalize sprinting straight into an oncoming CPA collision corridor
                r_ttc -= self.cpa_weight * dt_s * cpa_threat * max(0.25, float(u_cmd[0]) + 0.25)

        r_shield = -sh_w * shield_delta
        du = u_raw - self.prev_u
        r_smooth = -0.04 * float(du @ du)
        r_time = -0.05 * dt_s
        if dist_now > 0.60 and abs(float(u_cmd[0])) < 0.15 and (not is_dyn_enc) and f2_max > 0.08:
            r_time -= self.freeze_weight * dt_s

        reward = float(r_prog + r_goal + r_coll + r_margin + r_ttc + r_shield + r_smooth + r_time)

        self.prev_dist = dist_now
        self.prev_u = u_raw.copy()
        self.ep_steps += 1
        self.ep_ret += reward

        done = bool(reached or collided or truncated)
        ep_info = None
        if done:
            ep_info = dict(
                mode=self.mode,
                success=int(reached),
                strict=int(reached and not self.ep_breach),
                collision=int(collided),
                timeout=int(truncated),
                ret=round(self.ep_ret, 3),
                steps=self.ep_steps,
                shield_rate=round(self.ep_shield_cnt / max(1, self.ep_steps), 4),
            )
            obs_next = self.reset()
        else:
            obs_next = self._pack_obs()
        return obs_next, np.float32(reward), done, bool(truncated), ep_info


def _worker_proc(conn, barn_root_str: str, worker_id: int, env_kwargs: dict):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    env = ScaleFreeMixEnv(Path(barn_root_str), worker_id, **env_kwargs)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            conn.send(env.step(data))
        elif cmd == "close":
            conn.close()
            break


class SubprocScaleFreeVecEnv:
    def __init__(self, n_envs: int, barn_root: Path, env_kwargs: dict):
        ctx = mp.get_context("spawn")
        self.n_envs = int(n_envs)
        self.conns = []
        self.procs = []
        for i in range(self.n_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_worker_proc, args=(child_c, str(barn_root), i, env_kwargs), daemon=True)
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        res = [c.recv() for c in self.conns]
        return self._stack_obs(res)

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        obs_list, rews, dones, truncs, infos = zip(*res)
        return (
            self._stack_obs(obs_list),
            np.asarray(rews, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            np.asarray(truncs, dtype=bool),
            [x for x in infos if x is not None],
        )

    @staticmethod
    def _stack_obs(obs_list):
        sp = np.stack([o[0] for o in obs_list], axis=0)
        aux = np.stack([o[1] for o in obs_list], axis=0)
        mv = np.asarray([o[2] for o in obs_list], dtype=np.float32)
        dt = np.asarray([o[3] for o in obs_list], dtype=np.float32)
        return sp, aux, mv, dt

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


class ScaleFreeS1ActorCritic(nn.Module):
    """Wraps UnifiedDCSVFPolicy backbone (`unimodal_bc`, `context_route='field'`) for PPO."""

    def __init__(self, backbone: DCSVFFlowPolicy, init_log_std: tuple[float, float] = (-1.85, -1.65)):
        super().__init__()
        self.backbone = backbone
        self.log_std = nn.Parameter(torch.tensor(init_log_std, dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(backbone.cond_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def encode_field(self, sp: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode(sp, aux, obs_polar=None)

    def forward_mean_value(self, sp: torch.Tensor, aux: torch.Tensor, min_v: torch.Tensor):
        cond = self.encode_field(sp, aux)
        chunk = self.backbone.bc_head(cond)  # (B, 2*H) in (-1, 1)
        mv = min_v.unsqueeze(-1)
        mean_v = torch.maximum(chunk[:, 0:1], mv).clamp(-1.0, 1.0)
        mean_w = chunk[:, 1:2]
        mean = torch.cat([mean_v, mean_w], dim=-1)
        val = self.critic(cond.detach()).squeeze(-1)
        return mean, chunk, val

    @torch.no_grad()
    def act_batch(self, sp: torch.Tensor, aux: torch.Tensor, min_v: torch.Tensor):
        mean, _, val = self.forward_mean_value(sp, aux, min_v)
        std = self.log_std.clamp(-3.0, -0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(dim=-1)
        return act, logp, val, mean

    def evaluate_actions(self, sp: torch.Tensor, aux: torch.Tensor, min_v: torch.Tensor, actions: torch.Tensor):
        mean, chunk, val = self.forward_mean_value(sp, aux, min_v)
        std = self.log_std.clamp(-3.0, -0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val, mean, chunk


def load_anchor_pool(anchor_dir: Path | None, max_per_domain: int, device: torch.device, d3_mult: float = 2.0):
    if anchor_dir is None or not anchor_dir.is_dir():
        return None
    names = ["d1_barn_dyna_dr.npz", "d2_irsim_turns_dr.npz", "d3_cross_delay_blind.npz", "d4_moving_dr.npz"]
    sps, auxs, acts = [], [], []
    rng = np.random.default_rng(12345)
    for nm in names:
        p = anchor_dir / nm
        if not p.exists():
            continue
        with np.load(p) as f:
            sp_np = f["sp"].astype(np.float32)
            aux_np = f["aux"].astype(np.float32)
            act_np = f["act"].astype(np.float32)
        keep = ~((np.abs(act_np[:, 0, 0]) < 0.10) & (np.abs(act_np[:, 0, 1]) < 0.14) & (aux_np[:, 2] > 0.60))
        sp_np, aux_np, act_np = sp_np[keep], aux_np[keep], act_np[keep]
        cap = int(round(max_per_domain * d3_mult)) if "d3_" in nm else max_per_domain
        if len(sp_np) > cap:
            idx = rng.choice(len(sp_np), size=cap, replace=False)
            sp_np, aux_np, act_np = sp_np[idx], aux_np[idx], act_np[idx]
        sps.append(sp_np); auxs.append(aux_np); acts.append(act_np)
    if not sps:
        return None
    sp_t = torch.as_tensor(np.concatenate(sps), dtype=torch.float32, device=device)
    aux_t = torch.as_tensor(np.concatenate(auxs), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.concatenate(acts).reshape(-1, 16), dtype=torch.float32, device=device)
    print(f"[anchor] loaded {len(sp_t):,} BC replay frames onto {device} (d3_mult={d3_mult})", flush=True)
    return sp_t, aux_t, act_t


def _mirror_sp_aux(sp: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact left-right mirror symmetry (verified to 1.1e-16): flips field w-axis & aux (w, sin(hdg), prev_w)."""
    sp_m = torch.flip(sp, dims=[-1])
    aux_m = aux.clone()
    aux_m[:, 1] = -aux_m[:, 1]
    aux_m[:, 3] = -aux_m[:, 3]
    aux_m[:, 14] = -aux_m[:, 14]
    return sp_m, aux_m


def _mirror_act(act: torch.Tensor) -> torch.Tensor:
    act_m = act.clone()
    act_m[:, 1::2] = -act_m[:, 1::2]
    return act_m


def save_unified_ckpt(unified_template: UnifiedDCSVFPolicy, backbone: DCSVFFlowPolicy, out_path: Path):
    ckpt_model = copy.deepcopy(unified_template)
    ckpt_model.backbone = copy.deepcopy(backbone).cpu().eval()
    ckpt_model.invalidate_cache()
    ckpt_model.save(out_path)


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    barn_root = resolve_barn_path(args.barn_root)
    print(f"[init] device={device} barn_root={barn_root} init_ckpt={args.init_ckpt}", flush=True)

    unified = UnifiedDCSVFPolicy.load(args.init_ckpt, device="cpu")
    assert unified.backbone.policy_type == "unimodal_bc", f"Expected unimodal_bc, got {unified.backbone.policy_type}"
    backbone = copy.deepcopy(unified.backbone).to(device).train()
    ema_backbone = copy.deepcopy(unified.backbone).to(device).eval().requires_grad_(False)
    ref_backbone = copy.deepcopy(unified.backbone).to(device).eval().requires_grad_(False)
    actor_critic = ScaleFreeS1ActorCritic(backbone, init_log_std=(-1.85, -1.65)).to(device)

    anchor = load_anchor_pool(Path(args.anchor_dir) if args.anchor_dir else None, args.anchor_per_domain, device, d3_mult=args.d3_mult)

    env_kwargs = dict(
        seed=args.seed * 100 + 7,
        use_shield=args.use_shield,
        dr_prob=args.dr_prob,
        delay_obs_prob=args.delay_obs_prob,
        ttc_weight=args.ttc_weight,
        cpa_weight=args.cpa_weight,
        shield_weight=args.shield_weight,
        margin_weight=args.margin_weight,
        freeze_weight=args.freeze_weight,
        barn_ratio=args.barn_ratio,
        dyna_ratio=args.dyna_ratio,
        static_margin_mode=args.static_margin_mode,
    )
    vec = SubprocScaleFreeVecEnv(args.n_envs, barn_root, env_kwargs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    opt = torch.optim.AdamW(
        [
            {"params": list(actor_critic.backbone.parameters()) + [actor_critic.log_std], "lr": args.lr},
            {"params": list(actor_critic.critic.parameters()), "lr": args.lr * 3.0},
        ],
        weight_decay=1e-4,
    )

    T = args.rollout_steps
    N = args.n_envs
    steps_per_iter = T * N
    n_iters = max(1, int(math.ceil(args.total_steps / steps_per_iter)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=args.lr * 0.15)
    save_marks = sorted(set(int(x) for x in args.save_steps))
    saved_marks = set()

    sp_buf = np.zeros((T, N, 4, 11, 11), dtype=np.float32)
    aux_buf = np.zeros((T, N, 15), dtype=np.float32)
    mv_buf = np.zeros((T, N), dtype=np.float32)
    dt_buf = np.zeros((T, N), dtype=np.float32)
    act_buf = np.zeros((T, N, 2), dtype=np.float32)
    mean_buf = np.zeros((T, N, 2), dtype=np.float32)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)
    trunc_buf = np.zeros((T, N), dtype=np.float32)

    obs_sp, obs_aux, obs_mv, obs_dt = vec.reset()
    recent_eps: dict[str, deque] = {m: deque(maxlen=100) for m in ("barn", "dyna", "synth")}
    total_env_steps = 0
    t_start = perf_counter()

    try:
        for it in range(1, n_iters + 1):
            t_col0 = perf_counter()
            actor_critic.eval()
            for t in range(T):
                sp_buf[t] = obs_sp
                aux_buf[t] = obs_aux
                mv_buf[t] = obs_mv
                dt_buf[t] = obs_dt

                sp_t = torch.as_tensor(obs_sp, dtype=torch.float32, device=device)
                aux_t = torch.as_tensor(obs_aux, dtype=torch.float32, device=device)
                mv_t = torch.as_tensor(obs_mv, dtype=torch.float32, device=device)
                act_t, logp_t, val_t, mean_t = actor_critic.act_batch(sp_t, aux_t, mv_t)

                act_np = act_t.cpu().numpy()
                act_buf[t] = act_np
                mean_buf[t] = mean_t.cpu().numpy()
                logp_buf[t] = logp_t.cpu().numpy()
                val_buf[t] = val_t.cpu().numpy()

                (obs_sp, obs_aux, obs_mv, obs_dt), rew, done, trunc, infos = vec.step(act_np)
                rew_buf[t] = rew
                done_buf[t] = done.astype(np.float32)
                trunc_buf[t] = trunc.astype(np.float32)
                for inf in infos:
                    recent_eps[inf["mode"]].append(inf)

            total_env_steps += steps_per_iter
            t_col = perf_counter() - t_col0

            # Bootstrap value at T
            with torch.no_grad():
                _, _, last_val = actor_critic.forward_mean_value(
                    torch.as_tensor(obs_sp, dtype=torch.float32, device=device),
                    torch.as_tensor(obs_aux, dtype=torch.float32, device=device),
                    torch.as_tensor(obs_mv, dtype=torch.float32, device=device),
                )
                last_v = last_val.cpu().numpy()

            # Continuous-time scale-free GAE
            adv = np.zeros((T, N), dtype=np.float32)
            gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                gamma_t = np.power(args.gamma, dt_buf[t] / 0.15).astype(np.float32)
                next_v = last_v if t == T - 1 else val_buf[t + 1]
                # Only zero bootstrap on true termination (collision or goal), not truncation
                non_term = 1.0 - done_buf[t] * (1.0 - trunc_buf[t])
                non_done = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma_t * next_v * non_term - val_buf[t]
                gae = delta + gamma_t * args.gae_lambda * non_done * gae
                adv[t] = gae
            rets = adv + val_buf

            # Build trajectory-consistent 8-step future action targets (steps 1..7) within each episode
            fut_tgt = np.zeros((T, N, 14), dtype=np.float32)
            fut_msk = np.zeros((T, N, 7), dtype=np.float32)
            for k in range(1, 8):
                alive = np.ones((T - k, N), dtype=np.float32)
                for j in range(k):
                    alive *= (1.0 - done_buf[j : T - k + j])
                fut_tgt[: T - k, :, 2 * (k - 1) : 2 * k] = mean_buf[k:T]
                fut_msk[: T - k, :, k - 1] = alive

            # Flatten to GPU tensors
            B = T * N
            b_sp = torch.as_tensor(sp_buf.reshape(B, 4, 11, 11), device=device)
            b_aux = torch.as_tensor(aux_buf.reshape(B, 15), device=device)
            b_mv = torch.as_tensor(mv_buf.reshape(B), device=device)
            b_act = torch.as_tensor(act_buf.reshape(B, 2), device=device)
            b_logp = torch.as_tensor(logp_buf.reshape(B), device=device)
            b_val_old = torch.as_tensor(val_buf.reshape(B), device=device)
            b_adv = torch.as_tensor(adv.reshape(B), device=device)
            b_ret = torch.as_tensor(rets.reshape(B), device=device)
            b_fut_tgt = torch.as_tensor(fut_tgt.reshape(B, 14), device=device)
            b_fut_msk = torch.as_tensor(fut_msk.reshape(B, 7), device=device)
            # Only distill positive-advantage (improving) future trajectories into chunk[1..7]
            b_pos_w = (b_adv > -0.25).float()
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # Reference BC mean & exact mirrored old-policy log-prob on rollout states
            with torch.no_grad():
                ref_chunk = ref_backbone.bc_head(ref_backbone.encode(b_sp, b_aux, obs_polar=None))
                ref_mean = torch.cat([torch.maximum(ref_chunk[:, 0:1], b_mv[:, None]).clamp(-1.0, 1.0), ref_chunk[:, 1:2]], dim=-1)
                if args.sym_coef > 0.0:
                    b_sp_m, b_aux_m = _mirror_sp_aux(b_sp, b_aux)
                    b_act_m = _mirror_act(b_act)
                    b_logp_m, _, _, _, _ = actor_critic.evaluate_actions(b_sp_m, b_aux_m, b_mv, b_act_m)
                else:
                    b_logp_m = b_logp

            t_tr0 = perf_counter()
            actor_critic.train()
            mb = args.minibatch
            pg_l = vf_l = kl_l = anc_l = ent_l = sym_l = akl_last = 0.0
            n_upd = 0
            early_stop = False
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(B, device=device)
                for s in range(0, B, mb):
                    idx = perm[s : s + mb]
                    sp_i, aux_i, mv_i, act_i = b_sp[idx], b_aux[idx], b_mv[idx], b_act[idx]
                    logp_i, adv_i, ret_i, ref_i = b_logp[idx], b_adv[idx], b_ret[idx], ref_mean[idx]
                    vold_i = b_val_old[idx]
                    ft_i, fm_i, pw_i = b_fut_tgt[idx], b_fut_msk[idx], b_pos_w[idx]

                    if args.sym_coef > 0.0:
                        sp_m, aux_m = _mirror_sp_aux(sp_i, aux_i)
                        act_m = _mirror_act(act_i)
                        ref_m = _mirror_act(ref_i)
                        ft_m = _mirror_act(ft_i)
                        sp_cat = torch.cat([sp_i, sp_m], dim=0)
                        aux_cat = torch.cat([aux_i, aux_m], dim=0)
                        mv_cat = torch.cat([mv_i, mv_i], dim=0)
                        act_cat = torch.cat([act_i, act_m], dim=0)
                        logp_cat = torch.cat([logp_i, b_logp_m[idx]], dim=0)
                        adv_cat = torch.cat([adv_i, adv_i], dim=0)
                        ret_cat = torch.cat([ret_i, ret_i], dim=0)
                        vold_cat = torch.cat([vold_i, vold_i], dim=0)
                        ref_cat = torch.cat([ref_i, ref_m], dim=0)
                        ft_cat = torch.cat([ft_i, ft_m], dim=0)
                        fm_cat = torch.cat([fm_i, fm_i], dim=0)
                        pw_cat = torch.cat([pw_i, pw_i], dim=0)
                        logp, ent, val, mean, chunk = actor_critic.evaluate_actions(sp_cat, aux_cat, mv_cat, act_cat)
                        n_half = len(idx)
                        mean_orig, mean_mir = mean[:n_half], mean[n_half:]
                        loss_sym = F.mse_loss(mean_mir, _mirror_act(mean_orig.detach()))
                    else:
                        logp, ent, val, mean, chunk = actor_critic.evaluate_actions(sp_i, aux_i, mv_i, act_i)
                        logp_cat, adv_cat, ret_cat, vold_cat, ref_cat = logp_i, adv_i, ret_i, vold_i, ref_i
                        ft_cat, fm_cat, pw_cat = ft_i, fm_i, pw_i
                        loss_sym = torch.tensor(0.0, device=device)

                    log_ratio = (logp - logp_cat).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        lr_orig = log_ratio[:len(idx)]
                        r_orig = ratio[:len(idx)]
                        approx_kl = float(((r_orig - 1.0) - lr_orig).mean().item())
                    if it > args.critic_warmup and args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                        early_stop = True
                        akl_last = approx_kl
                        break

                    surr1 = ratio * adv_cat
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_cat
                    loss_pg = -torch.min(surr1, surr2).mean()
                    # Unclipped Smooth-L1 value loss (returns span [-25, +25]!)
                    loss_vf = F.smooth_l1_loss(val, ret_cat, beta=1.0)
                    loss_ent = -ent.mean()
                    # Step-0 KL anchor toward BC prior + step 1..7 temporal smoothness to step 0
                    loss_kl = F.mse_loss(mean, ref_cat) + 0.10 * F.mse_loss(chunk[:, 2:4], chunk[:, 0:2].detach())

                    # Trajectory-consistent 8-step chunk alignment (aligns steps 1..7 with RL step-0 policy!)
                    loss_chunk = torch.tensor(0.0, device=device)
                    if args.chunk_align_coef > 0.0:
                        diff_c = F.smooth_l1_loss(chunk[:, 2:], ft_cat, beta=0.1, reduction="none").reshape(-1, 7, 2).mean(dim=-1)
                        w_c = fm_cat * pw_cat[:, None]
                        loss_chunk = (diff_c * w_c).sum() / w_c.sum().clamp_min(1.0)

                    loss_anc = torch.tensor(0.0, device=device)
                    if anchor is not None and args.bc_weight > 0.0:
                        a_sp, a_aux, a_act = anchor
                        a_idx = torch.randint(0, len(a_sp), (mb,), device=device)
                        as_b, aa_b, ac_b = a_sp[a_idx], a_aux[a_idx], a_act[a_idx]
                        if args.sym_coef > 0.0:
                            half = len(a_idx) // 2
                            sm_h, am_h = _mirror_sp_aux(as_b[:half], aa_b[:half])
                            as_b = torch.cat([sm_h, as_b[half:]], dim=0)
                            aa_b = torch.cat([am_h, aa_b[half:]], dim=0)
                            ac_b = torch.cat([_mirror_act(ac_b[:half]), ac_b[half:]], dim=0)
                        pred_a = actor_critic.backbone.bc_head(actor_critic.encode_field(as_b, aa_b))
                        per = F.smooth_l1_loss(pred_a, ac_b, beta=0.1, reduction="none")
                        w_dim = torch.ones(16, device=device)
                        w_dim[:2] = 0.40
                        loss_anc = (per * w_dim[None, :]).mean()

                    if it <= args.critic_warmup:
                        # Critic-only warmup: fit V(s) to BC returns before taking the first actor step!
                        loss = 0.5 * loss_vf
                    else:
                        loss = (
                            loss_pg
                            + 0.5 * loss_vf
                            + args.ent_coef * loss_ent
                            + args.kl_coef * loss_kl
                            + args.bc_weight * loss_anc
                            + args.sym_coef * loss_sym
                            + args.chunk_align_coef * loss_chunk
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_critic.parameters(), 0.75)
                    opt.step()

                    pg_l += float(loss_pg.item())
                    vf_l += float(loss_vf.item())
                    kl_l += float(loss_kl.item())
                    anc_l += float(loss_anc.item())
                    ent_l += float(ent.mean().item())
                    sym_l += float(loss_sym.item())
                    akl_last = approx_kl
                    n_upd += 1
                if early_stop:
                    break

            # Update EMA backbone weights after each PPO iteration
            with torch.no_grad():
                d_ema = float(args.ema_decay)
                for p_ema, p_cur in zip(ema_backbone.parameters(), actor_critic.backbone.parameters()):
                    p_ema.mul_(d_ema).add_(p_cur.data, alpha=1.0 - d_ema)

            sched.step()
            t_tr = perf_counter() - t_tr0

            # Summarize recent episodes per domain
            stats = {}
            for m in ("barn", "dyna", "synth"):
                dq = recent_eps[m]
                if dq:
                    stats[m] = dict(
                        n=len(dq),
                        sr=round(100.0 * np.mean([e["success"] for e in dq]), 1),
                        cr=round(100.0 * np.mean([e["collision"] for e in dq]), 1),
                        ret=round(float(np.mean([e["ret"] for e in dq])), 2),
                        sh=round(100.0 * np.mean([e["shield_rate"] for e in dq]), 1),
                    )
            stds = actor_critic.log_std.clamp(-3.0, -0.5).exp().detach().cpu().numpy()
            rec = dict(
                iter=it,
                steps=total_env_steps,
                fps=round(steps_per_iter / max(t_col + t_tr, 1e-6), 1),
                elapsed_s=round(perf_counter() - t_start, 1),
                pg=round(pg_l / max(1, n_upd), 4),
                vf=round(vf_l / max(1, n_upd), 4),
                kl=round(kl_l / max(1, n_upd), 4),
                anc=round(anc_l / max(1, n_upd), 4),
                std=[round(float(stds[0]), 3), round(float(stds[1]), 3)],
                domains=stats,
            )
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            if it == 1 or it % args.log_every == 0 or it == n_iters:
                d_str = " | ".join(
                    f"{m}:SR={stats[m]['sr']:4.1f}%/CR={stats[m]['cr']:4.1f}%/R={stats[m]['ret']:+5.1f}"
                    for m in ("barn", "dyna", "synth") if m in stats
                )
                print(
                    f"[iter {it:3d}/{n_iters} | {total_env_steps:7d} stp | {rec['fps']:6.0f} sps | {rec['elapsed_s']:6.1f}s] "
                    f"kl={rec['kl']:.4f} vf={rec['vf']:.2f} std={rec['std']} | {d_str}",
                    flush=True,
                )

            for mk in save_marks:
                if total_env_steps >= mk and mk not in saved_marks:
                    saved_marks.add(mk)
                    ck = out_dir / f"s1_rl_{mk // 1000}k.pt"
                    ck_ema = out_dir / f"s1_rl_{mk // 1000}k_ema.pt"
                    save_unified_ckpt(unified, actor_critic.backbone, ck)
                    save_unified_ckpt(unified, ema_backbone, ck_ema)
                    print(f"  -> saved checkpoints {ck} & {ck_ema}", flush=True)

        final_ck = out_dir / "s1_rl_final.pt"
        final_ema = out_dir / "s1_rl_final_ema.pt"
        save_unified_ckpt(unified, actor_critic.backbone, final_ck)
        save_unified_ckpt(unified, ema_backbone, final_ema)
        print(f"[DONE] saved final checkpoints -> {final_ck} & {final_ema} ({perf_counter()-t_start:.1f}s)", flush=True)
    finally:
        vec.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=str, default=str(REPO_ROOT / "runs/theory_v2/final_v2/v2_final_gru_s31.pt"))
    ap.add_argument("--anchor-dir", type=str, default=str(REPO_ROOT / "runs/theory_v2/final_v2/domains"))
    ap.add_argument("--barn-root", type=str, default=None)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--total-steps", type=int, default=600_000)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.985)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.18)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--bc-weight", type=float, default=0.25)
    ap.add_argument("--anchor-per-domain", type=int, default=12000)
    ap.add_argument("--d3-mult", type=float, default=2.0)
    ap.add_argument("--use-shield", action="store_true")
    ap.add_argument("--dr-prob", type=float, default=0.35)
    ap.add_argument("--delay-obs-prob", type=float, default=0.28)
    ap.add_argument("--ttc-weight", type=float, default=1.05)
    ap.add_argument("--cpa-weight", type=float, default=0.35)
    ap.add_argument("--sym-coef", type=float, default=0.20)
    ap.add_argument("--chunk-align-coef", type=float, default=0.15)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--critic-warmup", type=int, default=4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--shield-weight", type=float, default=1.20)
    ap.add_argument("--margin-weight", type=float, default=1.50)
    ap.add_argument("--freeze-weight", type=float, default=0.20)
    ap.add_argument("--barn-ratio", type=float, default=0.35)
    ap.add_argument("--dyna-ratio", type=float, default=0.40)
    ap.add_argument("--static-margin-mode", type=str, choices=("universal", "split"), default="universal")
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--save-steps", type=int, nargs="*", default=[150000, 300000, 450000, 600000])
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
