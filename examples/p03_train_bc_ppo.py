"""P0-3 Equal-Budget Co-Registered Training Pipeline (BC Gate + 350k Shielded-PPO).

Trains three strictly controlled, parameter-matched representations:
  - A: RawPoints (32x7) + FootprintVertices (8x3) PointNet/DeepSets + two-stage Pi-FiLM + unclipped log-Pi aux
  - B: Pure-Kinematic 4x11x11 Action Grid CNN + Pi-FiLM + unclipped log-Pi aux
  - C: Full Dynamics 4x11x11 Passive DCSVF (F2^zero) CNN + Pi-FiLM + unclipped log-Pi aux

Guarantees:
  - Exact same co-registered expert frames, filtering, domain weights, mirror symmetry, batch/steps, optimizer, seeds.
  - Strictly decoupled RL environment (`P03ScaleFreeMixEnv`): identical state transitions, S1.5 shield,
    and Buckingham-Pi 7-term reward across A, B, and C (verified bit-identically by `--verify-env-parity`).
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
from examples.p03_collect import _subsample_nav, resolve_barn_path
from examples.p03_models import (
    AUX_P03_DIM,
    FP_VERT_DIM,
    MAX_FP_VERTS,
    MAX_RAW_PTS,
    P03RepresentationPolicy,
    RAW_PT_DIM,
    build_co_registered_obs,
    mirror_p03_batch,
)
from examples.train_s1_rl_ppo import (
    CONFORMAL_Q90,
    CONFORMAL_R_CAP,
    CONFORMAL_T_CAP,
    _apply_residual_dr,
    _boost_synth_stress,
    _dynamic_ttc_and_cpa,
    _perturb_drive,
    _sample_residual_dr,
)
from scale_free_nav import (
    DimensionlessDrive,
    Observation,
    native,
    project_command_cbf,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv
from scale_free_nav.study.vor_network import _bilinear_backup

DOMAIN_FILES = (
    ("d1_barn_dyna.npz", 0.30),
    ("d2_irsim_turns.npz", 0.25),
    ("d3_cross_delay.npz", 0.25),
    ("d4_moving.npz", 0.20),
)


# ===========================================================================
# Stage 1: Equal-Budget BC Trainer
# ===========================================================================
def load_co_registered_domains(data_dir: Path, rep: str, device: torch.device):
    """Load exact same filtered frames for rep in ('A', 'B', 'C') onto device."""
    main_key = {"A": "raw_pts", "B": "field_b", "C": "field_c"}[rep]
    mains, fps, auxs, acts, weights = [], [], [], [], []
    all_aux_for_stats = []
    for fname, w in DOMAIN_FILES:
        p = data_dir / fname
        if not p.exists():
            raise FileNotFoundError(p)
        with np.load(p) as d:
            m_np = d[main_key].astype(np.float32)
            fp_np = d["fp_verts"].astype(np.float32) if rep == "A" else None
            aux_np = d["aux"].astype(np.float32)
            act_np = d["act"].astype(np.float32)
        keep = ~((np.abs(act_np[:, 0, 0]) < 0.10) & (np.abs(act_np[:, 0, 1]) < 0.14) & (aux_np[:, 2] > 0.60))
        m_np, aux_np, act_np = m_np[keep], aux_np[keep], act_np[keep]
        if fp_np is not None:
            fp_np = fp_np[keep]
        all_aux_for_stats.append(aux_np)
        mains.append(torch.as_tensor(m_np, dtype=torch.float32, device=device))
        fps.append(None if fp_np is None else torch.as_tensor(fp_np, dtype=torch.float32, device=device))
        auxs.append(torch.as_tensor(aux_np, dtype=torch.float32, device=device))
        acts.append(torch.as_tensor(act_np.reshape(-1, 16), dtype=torch.float32, device=device))
        weights.append(float(w))
    aux_cat = np.concatenate(all_aux_for_stats, axis=0)
    aux_mean = aux_cat.mean(axis=0).astype(np.float32)
    aux_std = np.maximum(aux_cat.std(axis=0), 1e-3).astype(np.float32)
    return mains, fps, auxs, acts, weights, aux_mean, aux_std


def train_bc_single(
    rep: str,
    seed: int,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    steps: int = 8000,
    batch_size: int = 512,
    lr: float = 5e-4,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = perf_counter()
    mains, fps, auxs, acts, weights, aux_mean, aux_std = load_co_registered_domains(data_dir, rep, device)
    total_frames = sum(len(x) for x in auxs)
    model = P03RepresentationPolicy(rep).to(device)
    model.set_aux_stats(aux_mean, aux_std)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    dom_counts = [max(1, int(round(batch_size * w))) for w in weights]
    dom_counts[0] += batch_size - sum(dom_counts)
    losses_hist = []

    model.train()
    for step in range(1, steps + 1):
        mb_m, mb_fp, mb_a, mb_u = [], [], [], []
        for d_i, cnt in enumerate(dom_counts):
            idx = torch.randint(0, len(auxs[d_i]), (cnt,), device=device)
            mb_m.append(mains[d_i][idx])
            if rep == "A":
                mb_fp.append(fps[d_i][idx])
            mb_a.append(auxs[d_i][idx])
            mb_u.append(acts[d_i][idx])
        m_b = torch.cat(mb_m, dim=0)
        fp_b = torch.cat(mb_fp, dim=0) if rep == "A" else None
        a_b = torch.cat(mb_a, dim=0)
        u_b = torch.cat(mb_u, dim=0)

        # Exact 50% left-right mirror augmentation identically for A, B, and C
        half = batch_size // 2
        m_m, a_m, fp_m, u_m = mirror_p03_batch(
            rep, m_b[half:], a_b[half:], None if fp_b is None else fp_b[half:], u_b[half:]
        )
        m_b = torch.cat([m_b[:half], m_m], dim=0)
        a_b = torch.cat([a_b[:half], a_m], dim=0)
        fp_b = None if fp_b is None else torch.cat([fp_b[:half], fp_m], dim=0)
        u_b = torch.cat([u_b[:half], u_m], dim=0)

        pred = model.forward_chunk(m_b, a_b, fp_b)
        # Emphasize first step slightly while fitting full 8-step chunk identically across A/B/C
        diff2 = (pred - u_b) ** 2
        loss = diff2.mean() + 0.5 * diff2[:, :2].mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 1000 == 0 or step == steps:
            losses_hist.append(round(float(loss.item()), 5))

    elapsed = perf_counter() - t0
    ckpt_path = out_dir / f"bc_{rep}_s{seed}.pt"
    model.eval()
    model.save(ckpt_path)
    meta = {
        "stage": "p03_bc",
        "rep": rep,
        "seed": seed,
        "n_params": n_params,
        "total_frames": total_frames,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "losses": losses_hist,
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / f"bc_{rep}_s{seed}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  [BC {rep} s{seed}] params={n_params:,} final_loss={losses_hist[-1]:.5f} ({elapsed:.1f}s) -> {ckpt_path.name}", flush=True)
    return ckpt_path


# ===========================================================================
# Stage 2: Decoupled Equal-Budget Shielded-PPO Environment & Trainer
# ===========================================================================
class P03ScaleFreeMixEnv:
    """Zero-leakage RL environment where reward, S1.5 shield, and physics transitions
    are 100% IDENTICAL across representations A, B, and C (only the policy observation differs!)."""

    def __init__(
        self,
        barn_root: Path,
        worker_id: int,
        seed: int,
        rep: str,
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
    ):
        self.worker_id = int(worker_id)
        self.rep = str(rep)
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

        self.env_barn = OfficialBarnDynaEnv(
            barn_root, encoding="v2", split="train",
            barn_prob=1.0, crossing_prob=0.0,
            shape_dr=True, forward_only_prob=0.45, delay_prob=0.20,
            obs_vel_noise_std=0.05, obs_vel_dropout=0.10,
            backup_model="full", dt_star_range=(0.10, 0.24),
            hard_dr=True, include_polar=True, polar_bins=64, polar_max_range=12.0,
            terminal_hold=0.5, seed=seed + worker_id * 313,
        )
        self.env_dyna = OfficialBarnDynaEnv(
            barn_root, encoding="v2", split="train",
            barn_prob=0.0, crossing_prob=0.15,
            shape_dr=True, forward_only_prob=0.40, delay_prob=0.10,
            obs_vel_noise_std=0.05, obs_vel_dropout=0.10,
            backup_model="full", dt_star_range=(0.10, 0.24),
            hard_dr=True, include_polar=True, polar_bins=64, polar_max_range=12.0,
            terminal_hold=0.5, seed=seed + worker_id * 719 + 1,
        )
        self.mode = "barn"
        self.synth: _SyntheticMovingWorld | None = None
        self.cur_bundle: dict[str, np.ndarray] | None = None
        self.cur_nav_dense: Observation | None = None
        self.cur_drive: DimensionlessDrive | None = None
        self.cur_fp = None
        self.cur_aspect = 0.5
        self.cur_min_v = 0.0
        self.cur_dt = 0.15
        self.cur_safety = 0.025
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

    def _build_bundle(self, nav32: Observation) -> dict[str, np.ndarray]:
        return build_co_registered_obs(
            self.cur_drive,
            self.cur_fp,
            nav32,
            aspect=self.cur_aspect,
            dt_star=self.cur_dt,
            prev_u=self.prev_u,
            min_v=self.cur_min_v,
            dyn_conformal_q=CONFORMAL_Q90 if self.obs_use_conf else 0.0,
            obs_packet_age=self.obs_age_star,
            dt_ref_star=self.cur_dt,
            dyn_conformal_t_cap=CONFORMAL_T_CAP if self.obs_use_conf else None,
            dyn_conformal_cap=CONFORMAL_R_CAP if self.obs_use_conf else None,
        )

    def reset(self):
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
            self.env_barn.reset(seed=ep_seed)
            self.cur_drive = self.env_barn._drive
            self.cur_fp = self.env_barn._fp
            self.cur_aspect = float(self.env_barn._aspect)
            self.cur_min_v = float(self.env_barn._min_v)
            self.cur_dt = float(self.env_barn._dt_star)
            self.cur_safety = float(self.env_barn.safety_clearance)
            self.prev_dist = float(np.linalg.norm(self.env_barn._goal - self.env_barn._state[:2]))
            fresh_nav = self.env_barn._last_nav_dense
            fresh_bundle = self._build_bundle(_subsample_nav(fresh_nav, 32))
        elif u_dom < self.barn_ratio + self.dyna_ratio:
            self.mode = "dyna"
            use_d = bool(self.delay_obs_prob > 0.0 and self.rng.random() < self.delay_obs_prob)
            self.obs_delay_steps = 2 if use_d else 0
            self.obs_use_conf = use_d
            if use_d:
                self.dr = dict(active=False, yaw_slip=0.0, yaw_bias=0.0, accel_scale=1.0, delay=0)
                self.delay_q = deque()
            reset_opts = {"command_delay_steps": 0} if use_d else None
            self.env_dyna.reset(seed=ep_seed, options=reset_opts)
            self.cur_drive = self.env_dyna._drive
            self.cur_fp = self.env_dyna._fp
            self.cur_aspect = float(self.env_dyna._aspect)
            self.cur_min_v = float(self.env_dyna._min_v)
            self.cur_dt = float(self.env_dyna._dt_star)
            self.obs_age_star = float(self.obs_delay_steps) * self.cur_dt
            self.cur_safety = float(self.env_dyna.safety_clearance)
            self.prev_dist = float(np.linalg.norm(self.env_dyna._goal - self.env_dyna._state[:2]))
            fresh_nav = self.env_dyna._last_nav_dense
            fresh_bundle = self._build_bundle(_subsample_nav(fresh_nav, 32))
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
            self.cur_drive = self.synth.drive
            self.cur_fp = self.synth.fp
            self.cur_aspect = float(self.synth.aspect)
            self.cur_min_v = float(self.synth.min_v)
            self.cur_dt = float(self.synth.dt)
            self.obs_age_star = float(self.obs_delay_steps) * self.cur_dt
            self.cur_safety = float(self.synth.safety)
            self.prev_dist = float(np.linalg.norm(self.synth.goal - self.synth.state[:2]))
            nav32 = self.synth.scan(32)
            fresh_nav = self.synth.scan(96)
            fresh_bundle = self._build_bundle(nav32)

        self.obs_q = deque([(fresh_bundle, fresh_nav) for _ in range(self.obs_delay_steps + 1)])
        self.cur_bundle, self.cur_nav_dense = self.obs_q[0]
        return self._pack_obs()

    def _pack_obs(self):
        b = self.cur_bundle
        if self.rep == "A":
            main_obs = b["raw_pts"]
            fp_obs = b["fp_verts"]
        elif self.rep == "B":
            main_obs = b["field_b"]
            fp_obs = np.zeros((1,), dtype=np.float32)
        else:
            main_obs = b["field_c"]
            fp_obs = np.zeros((1,), dtype=np.float32)
        return (main_obs, fp_obs, b["aux"], np.float32(self.cur_min_v), np.float32(self.cur_dt))

    def step(self, raw_action: np.ndarray):
        u_raw = np.array([
            np.clip(float(raw_action[0]), self.cur_min_v, 1.0),
            np.clip(float(raw_action[1]), -1.0, 1.0),
        ], dtype=float)
        dt_s = self.cur_dt
        # Shared physics F2^zero used identically for shield & reward across A, B, and C!
        f2_field = self.cur_bundle["field_c"]
        f2_val = float(_bilinear_backup(f2_field, u_raw))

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

        ttc_min, cpa_threat = _dynamic_ttc_and_cpa(self.cur_nav_dense, speed_thresh=0.25)
        f2_max = float(np.max(f2_field[2]))

        u_phys = _apply_residual_dr(u_cmd, self.dr, self.delay_q, self.cur_min_v)
        true_drive = _perturb_drive(self.cur_drive, self.dr["accel_scale"]) if self.dr["active"] else self.cur_drive

        reached = collided = truncated = False
        clearance = 1.0
        if self.mode in ("barn", "dyna"):
            env = self.env_barn if self.mode == "barn" else self.env_dyna
            nom_d = env._drive
            env._drive = true_drive
            _, _, term, trunc, info = env.step(u_phys)
            env._drive = nom_d
            reached = bool(info.get("is_success", False))
            collided = bool(info.get("collision", False))
            truncated = bool(trunc and not term)
            clearance = float(info.get("clearance", 1.0))
            dist_now = float(np.linalg.norm(env._goal - env._state[:2]))
            self.prev_u = u_raw.copy()
            if not (term or trunc):
                fresh_nav = env._last_nav_dense
                fresh_bundle = self._build_bundle(_subsample_nav(fresh_nav, 32))
                self.obs_q.append((fresh_bundle, fresh_nav))
                self.obs_q.popleft()
                self.cur_bundle, self.cur_nav_dense = self.obs_q[0]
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
            self.prev_u = u_raw.copy()
            if not (reached or collided or truncated):
                nav32 = w.scan(32)
                fresh_nav = w.scan(96)
                fresh_bundle = self._build_bundle(nav32)
                self.obs_q.append((fresh_bundle, fresh_nav))
                self.obs_q.popleft()
                self.cur_bundle, self.cur_nav_dense = self.obs_q[0]

        prog_rate = np.clip((self.prev_dist - dist_now) / max(dt_s, 1e-4), -1.5, 1.5)
        r_prog = 1.2 * prog_rate * dt_s
        r_goal = (12.0 if not self.ep_breach else 7.0) if reached else 0.0
        r_coll = -20.0 if collided else 0.0
        if (not collided) and (clearance < self.cur_safety):
            self.ep_breach = True
            r_coll -= 2.0 * dt_s

        is_dyn_enc = math.isfinite(ttc_min) and (ttc_min < 5.0)
        clr_thr = self.cur_safety + (0.14 if is_dyn_enc else 0.11)
        f2_thr = 0.16 if is_dyn_enc else 0.13
        buf_pen = max(0.0, clr_thr - clearance)
        f2_pen = max(0.0, f2_thr - f2_val)
        r_margin = -self.margin_weight * dt_s * (buf_pen + 0.5 * f2_pen)

        r_ttc = 0.0
        if is_dyn_enc:
            r_ttc = -self.ttc_weight * dt_s * (1.0 / max(ttc_min, 0.45) - 1.0 / 5.0)
            if cpa_threat > 0.0 and self.cpa_weight > 0.0:
                r_ttc -= self.cpa_weight * dt_s * cpa_threat * max(0.25, float(u_cmd[0]) + 0.25)

        r_shield = -self.shield_weight * shield_delta
        du = u_raw - self.prev_u
        r_smooth = -0.04 * float(du @ du)
        r_time = -0.05 * dt_s
        if dist_now > 0.60 and abs(float(u_cmd[0])) < 0.15 and (not is_dyn_enc) and f2_max > 0.08:
            r_time -= self.freeze_weight * dt_s

        reward = float(r_prog + r_goal + r_coll + r_margin + r_ttc + r_shield + r_smooth + r_time)
        self.prev_dist = dist_now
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


def verify_env_parity(barn_root: Path) -> None:
    """Assert bit-identical rewards, aux states, and termination across A, B, and C for identical actions."""
    native.configure("compiled")
    envs = {r: P03ScaleFreeMixEnv(barn_root, worker_id=0, seed=12345, rep=r) for r in ("A", "B", "C")}
    obs0 = {r: e.reset() for r, e in envs.items()}
    np.testing.assert_allclose(obs0["A"][2], obs0["C"][2], atol=0.0)
    np.testing.assert_allclose(obs0["B"][2], obs0["C"][2], atol=0.0)
    rng = np.random.default_rng(999)
    max_rew_diff = 0.0
    max_aux_diff = 0.0
    for _ in range(60):
        act = rng.uniform(-0.8, 0.8, size=2)
        outs = {r: e.step(act) for r, e in envs.items()}
        for r in ("A", "B"):
            max_rew_diff = max(max_rew_diff, abs(float(outs[r][1]) - float(outs["C"][1])))
            max_aux_diff = max(max_aux_diff, float(np.max(np.abs(outs[r][0][2] - outs["C"][0][2]))))
            assert outs[r][2] == outs["C"][2] and outs[r][3] == outs["C"][3]
    print(f"[PARITY PASS] 60-step A/B/C env check: max_rew_diff={max_rew_diff:.2e}, max_aux_diff={max_aux_diff:.2e}", flush=True)
    assert max_rew_diff == 0.0 and max_aux_diff == 0.0


def _worker_proc(conn, barn_root_str: str, worker_id: int, env_kwargs: dict):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    native.configure("compiled")
    env = P03ScaleFreeMixEnv(Path(barn_root_str), worker_id, **env_kwargs)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            conn.send(env.step(data))
        elif cmd == "close":
            conn.close()
            break


class SubprocP03VecEnv:
    def __init__(self, n_envs: int, barn_root: Path, env_kwargs: dict):
        ctx = mp.get_context("spawn")
        self.n_envs = int(n_envs)
        self.conns, self.procs = [], []
        for i in range(self.n_envs):
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_worker_proc, args=(cc, str(barn_root), i, env_kwargs), daemon=True)
            p.start()
            cc.close()
            self.conns.append(pc)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return self._stack([c.recv() for c in self.conns])

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        obs_l, rews, dones, truncs, infos = zip(*res)
        return (
            self._stack(obs_l),
            np.asarray(rews, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            np.asarray(truncs, dtype=bool),
            [x for x in infos if x is not None],
        )

    @staticmethod
    def _stack(obs_list):
        main = np.stack([o[0] for o in obs_list], axis=0)
        fp = np.stack([o[1] for o in obs_list], axis=0)
        aux = np.stack([o[2] for o in obs_list], axis=0)
        mv = np.asarray([o[3] for o in obs_list], dtype=np.float32)
        dt = np.asarray([o[4] for o in obs_list], dtype=np.float32)
        return main, fp, aux, mv, dt

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


class P03ActorCritic(nn.Module):
    def __init__(self, policy: P03RepresentationPolicy, init_log_std: tuple[float, float] = (-1.85, -1.65)):
        super().__init__()
        self.policy = policy
        self.log_std = nn.Parameter(torch.tensor(init_log_std, dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(policy.cond_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def forward_mean_value(self, main: torch.Tensor, fp: torch.Tensor | None, aux: torch.Tensor, min_v: torch.Tensor):
        cond = self.policy.encode(main, aux, fp)
        chunk = self.policy.bc_head(cond)
        mv = min_v.unsqueeze(-1)
        mean_v = torch.maximum(chunk[:, 0:1], mv).clamp(-1.0, 1.0)
        mean = torch.cat([mean_v, chunk[:, 1:2]], dim=-1)
        val = self.critic(cond.detach()).squeeze(-1)
        return mean, chunk, val

    @torch.no_grad()
    def act_batch(self, main: torch.Tensor, fp: torch.Tensor | None, aux: torch.Tensor, min_v: torch.Tensor):
        mean, _, val = self.forward_mean_value(main, fp, aux, min_v)
        std = self.log_std.clamp(-3.0, -0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        act = dist.sample()
        return act, dist.log_prob(act).sum(dim=-1), val, mean

    def evaluate_actions(self, main: torch.Tensor, fp: torch.Tensor | None, aux: torch.Tensor, min_v: torch.Tensor, actions: torch.Tensor):
        mean, chunk, val = self.forward_mean_value(main, fp, aux, min_v)
        std = self.log_std.clamp(-3.0, -0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), val, mean, chunk


def load_p03_anchor_pool(data_dir: Path, rep: str, max_per_domain: int, device: torch.device):
    main_key = {"A": "raw_pts", "B": "field_b", "C": "field_c"}[rep]
    rng = np.random.default_rng(12345)
    ms, fps, auxs, acts = [], [], [], []
    for fname, _ in DOMAIN_FILES:
        p = data_dir / fname
        if not p.exists():
            continue
        with np.load(p) as d:
            m_np = d[main_key].astype(np.float32)
            fp_np = d["fp_verts"].astype(np.float32) if rep == "A" else None
            aux_np = d["aux"].astype(np.float32)
            act_np = d["act"].astype(np.float32)
        keep = ~((np.abs(act_np[:, 0, 0]) < 0.10) & (np.abs(act_np[:, 0, 1]) < 0.14) & (aux_np[:, 2] > 0.60))
        m_np, aux_np, act_np = m_np[keep], aux_np[keep], act_np[keep]
        if fp_np is not None:
            fp_np = fp_np[keep]
        cap = int(round(max_per_domain * 1.5)) if "d3_" in fname else max_per_domain
        if len(m_np) > cap:
            idx = rng.choice(len(m_np), size=cap, replace=False)
            m_np, aux_np, act_np = m_np[idx], aux_np[idx], act_np[idx]
            if fp_np is not None:
                fp_np = fp_np[idx]
        ms.append(m_np); auxs.append(aux_np); acts.append(act_np)
        if fp_np is not None:
            fps.append(fp_np)
    m_t = torch.as_tensor(np.concatenate(ms), dtype=torch.float32, device=device)
    fp_t = torch.as_tensor(np.concatenate(fps), dtype=torch.float32, device=device) if rep == "A" else None
    aux_t = torch.as_tensor(np.concatenate(auxs), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.concatenate(acts).reshape(-1, 16), dtype=torch.float32, device=device)
    return m_t, fp_t, aux_t, act_t


def train_ppo_single(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    barn_root = resolve_barn_path(args.barn_root)

    base_pol = P03RepresentationPolicy.load(args.init_ckpt, device="cpu")
    assert base_pol.rep == args.rep
    policy = copy.deepcopy(base_pol).to(device).train()
    ema_policy = copy.deepcopy(base_pol).to(device).eval().requires_grad_(False)
    ref_policy = copy.deepcopy(base_pol).to(device).eval().requires_grad_(False)
    ac = P03ActorCritic(policy).to(device)

    anc_m, anc_fp, anc_aux, anc_act = load_p03_anchor_pool(Path(args.data_dir), args.rep, args.anchor_per_domain, device)

    env_kwargs = dict(
        seed=args.seed * 100 + 7,
        rep=args.rep,
        use_shield=True,
        dr_prob=0.35,
        delay_obs_prob=0.25,
    )
    vec = SubprocP03VecEnv(args.n_envs, barn_root, env_kwargs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"ppo_{args.rep}_s{args.seed}_log.jsonl"

    opt = torch.optim.AdamW(
        [
            {"params": list(ac.policy.parameters()) + [ac.log_std], "lr": args.lr},
            {"params": list(ac.critic.parameters()), "lr": args.lr * 3.0},
        ],
        weight_decay=1e-4,
    )
    T, N = args.rollout_steps, args.n_envs
    steps_per_iter = T * N
    n_iters = max(1, int(math.ceil(args.total_steps / steps_per_iter)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=args.lr * 0.15)

    main_shape = (MAX_RAW_PTS, RAW_PT_DIM) if args.rep == "A" else (4, 11, 11)
    fp_shape = (MAX_FP_VERTS, FP_VERT_DIM) if args.rep == "A" else (1,)
    m_buf = np.zeros((T, N, *main_shape), dtype=np.float32)
    fp_buf = np.zeros((T, N, *fp_shape), dtype=np.float32)
    aux_buf = np.zeros((T, N, AUX_P03_DIM), dtype=np.float32)
    mv_buf = np.zeros((T, N), dtype=np.float32)
    dt_buf = np.zeros((T, N), dtype=np.float32)
    act_buf = np.zeros((T, N, 2), dtype=np.float32)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)
    trunc_buf = np.zeros((T, N), dtype=np.float32)

    obs_m, obs_fp, obs_aux, obs_mv, obs_dt = vec.reset()
    recent = {m: deque(maxlen=80) for m in ("barn", "dyna", "synth")}
    total_env_steps = 0
    t_start = perf_counter()

    try:
        for it in range(1, n_iters + 1):
            ac.eval()
            for t in range(T):
                m_buf[t] = obs_m
                fp_buf[t] = obs_fp
                aux_buf[t] = obs_aux
                mv_buf[t] = obs_mv
                dt_buf[t] = obs_dt

                m_t = torch.as_tensor(obs_m, dtype=torch.float32, device=device)
                fp_t = torch.as_tensor(obs_fp, dtype=torch.float32, device=device) if args.rep == "A" else None
                a_t = torch.as_tensor(obs_aux, dtype=torch.float32, device=device)
                mv_t = torch.as_tensor(obs_mv, dtype=torch.float32, device=device)
                act_t, logp_t, val_t, _ = ac.act_batch(m_t, fp_t, a_t, mv_t)

                act_np = act_t.cpu().numpy()
                act_buf[t] = act_np
                logp_buf[t] = logp_t.cpu().numpy()
                val_buf[t] = val_t.cpu().numpy()

                (obs_m, obs_fp, obs_aux, obs_mv, obs_dt), rew, done, trunc, infos = vec.step(act_np)
                rew_buf[t] = rew
                done_buf[t] = done.astype(np.float32)
                trunc_buf[t] = trunc.astype(np.float32)
                for inf in infos:
                    recent[inf["mode"]].append(inf)

            total_env_steps += steps_per_iter

            with torch.no_grad():
                _, _, last_val = ac.forward_mean_value(
                    torch.as_tensor(obs_m, dtype=torch.float32, device=device),
                    torch.as_tensor(obs_fp, dtype=torch.float32, device=device) if args.rep == "A" else None,
                    torch.as_tensor(obs_aux, dtype=torch.float32, device=device),
                    torch.as_tensor(obs_mv, dtype=torch.float32, device=device),
                )
                last_v = last_val.cpu().numpy()

            adv = np.zeros((T, N), dtype=np.float32)
            gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                gamma_t = np.power(0.98, dt_buf[t] / 0.15).astype(np.float32)
                next_v = last_v if t == T - 1 else val_buf[t + 1]
                non_term = 1.0 - done_buf[t] * (1.0 - trunc_buf[t])
                non_done = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma_t * next_v * non_term - val_buf[t]
                gae = delta + gamma_t * 0.95 * non_done * gae
                adv[t] = gae
            ret = adv + val_buf

            # Flatten rollout batch
            B = T * N
            b_m = torch.as_tensor(m_buf.reshape(B, *main_shape), dtype=torch.float32, device=device)
            b_fp = torch.as_tensor(fp_buf.reshape(B, *fp_shape), dtype=torch.float32, device=device) if args.rep == "A" else None
            b_aux = torch.as_tensor(aux_buf.reshape(B, AUX_P03_DIM), dtype=torch.float32, device=device)
            b_mv = torch.as_tensor(mv_buf.reshape(B), dtype=torch.float32, device=device)
            b_act = torch.as_tensor(act_buf.reshape(B, 2), dtype=torch.float32, device=device)
            b_logp = torch.as_tensor(logp_buf.reshape(B), dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(adv.reshape(B), dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(ret.reshape(B), dtype=torch.float32, device=device)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            with torch.no_grad():
                ref_chunk = ref_policy.forward_chunk(b_m, b_aux, b_fp)
                ref_u0 = torch.cat([torch.maximum(ref_chunk[:, 0:1], b_mv[:, None]).clamp(-1.0, 1.0), ref_chunk[:, 1:2]], dim=-1)

            ac.train()
            mb_size = 512
            for _ in range(4):
                perm = torch.randperm(B, device=device)
                for s0 in range(0, B, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    mm = b_m[idx]
                    fp_mb = None if b_fp is None else b_fp[idx]
                    aa = b_aux[idx]
                    mv_mb = b_mv[idx]
                    ac_mb = b_act[idx]
                    # 50% exact mirror augmentation on PPO batch (identical for A, B, C)
                    half = len(idx) // 2
                    if half > 0:
                        m_mir, a_mir, fp_mir, u_mir = mirror_p03_batch(
                            args.rep, mm[half:], aa[half:], None if fp_mb is None else fp_mb[half:], ac_mb[half:]
                        )
                        mm = torch.cat([mm[:half], m_mir], dim=0)
                        aa = torch.cat([aa[:half], a_mir], dim=0)
                        fp_mb = None if fp_mb is None else torch.cat([fp_mb[:half], fp_mir], dim=0)
                        ac_mb = torch.cat([ac_mb[:half], u_mir], dim=0)
                        ru_mir = ref_u0[idx[half:]].clone()
                        ru_mir[:, 1] = -ru_mir[:, 1]
                        ru_mb = torch.cat([ref_u0[idx[:half]], ru_mir], dim=0)
                    else:
                        ru_mb = ref_u0[idx]

                    logp_new, ent, val_new, mean_new, _ = ac.evaluate_actions(mm, fp_mb, aa, mv_mb, ac_mb)
                    ratio = (logp_new - b_logp[idx]).exp()
                    surr1 = ratio * b_adv[idx]
                    surr2 = ratio.clamp(0.85, 1.15) * b_adv[idx]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    vf_loss = 0.5 * F.mse_loss(val_new, b_ret[idx])
                    kl_loss = F.mse_loss(mean_new, ru_mb)

                    # Co-registered BC anchor replay (identical budget for A, B, C)
                    a_idx = torch.randint(0, len(anc_aux), (256,), device=device)
                    am, afp, aaux, aact = anc_m[a_idx], (None if anc_fp is None else anc_fp[a_idx]), anc_aux[a_idx], anc_act[a_idx]
                    am_m, aaux_m, afp_m, aact_m = mirror_p03_batch(args.rep, am[128:], aaux[128:], None if afp is None else afp[128:], aact[128:])
                    am = torch.cat([am[:128], am_m], dim=0)
                    aaux = torch.cat([aaux[:128], aaux_m], dim=0)
                    afp = None if afp is None else torch.cat([afp[:128], afp_m], dim=0)
                    aact = torch.cat([aact[:128], aact_m], dim=0)
                    pred_anc = ac.policy.forward_chunk(am, aaux, afp)
                    anc_loss = F.mse_loss(pred_anc, aact)

                    loss = pg_loss + 0.5 * vf_loss - 0.002 * ent.mean() + 0.30 * kl_loss + 0.35 * anc_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                    opt.step()

                    with torch.no_grad():
                        for pe, p_cur in zip(ema_policy.parameters(), ac.policy.parameters()):
                            pe.data.mul_(0.995).add_(p_cur.data, alpha=0.005)
            sched.step()

            if it % 10 == 0 or it == n_iters:
                dom_s = {}
                for k, dq in recent.items():
                    if dq:
                        dom_s[k] = {
                            "n": len(dq),
                            "sr": round(100.0 * np.mean([x["success"] for x in dq]), 1),
                            "strict": round(100.0 * np.mean([x["strict"] for x in dq]), 1),
                            "cr": round(100.0 * np.mean([x["collision"] for x in dq]), 1),
                        }
                rec = {"iter": it, "steps": total_env_steps, "elapsed_s": round(perf_counter() - t_start, 1), "domains": dom_s}
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                if it % 20 == 0 or it == n_iters:
                    print(f"  [PPO {args.rep} s{args.seed}] step={total_env_steps:,}/{args.total_steps:,} ({rec['elapsed_s']:.0f}s) {dom_s}", flush=True)

        ema_policy.cpu().eval().save(out_dir / f"ppo_{args.rep}_s{args.seed}_ema.pt")
        ac.policy.cpu().eval().save(out_dir / f"ppo_{args.rep}_s{args.seed}_raw.pt")
        print(f"[PPO {args.rep} s{args.seed} DONE] -> {out_dir / f'ppo_{args.rep}_s{args.seed}_ema.pt'}", flush=True)
    finally:
        vec.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("verify", "bc", "ppo"), required=True)
    p.add_argument("--data-dir", type=Path, default=Path("runs/theory_v2/p03_data"))
    p.add_argument("--out", type=Path, default=Path("runs/theory_v2/p03_models"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--barn-root", type=str, default=None)
    # BC options
    p.add_argument("--reps", nargs="+", default=["A", "B", "C"])
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 47, 83])
    p.add_argument("--bc-steps", type=int, default=8000)
    # PPO options
    p.add_argument("--rep", choices=("A", "B", "C"), default="C")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=350000)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--anchor-per-domain", type=int, default=12000)
    a = p.parse_args()

    if a.stage == "verify":
        verify_env_parity(resolve_barn_path(a.barn_root))
        return

    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "bc":
        dev = torch.device(a.device)
        for rep in a.reps:
            for sd in a.seeds:
                train_bc_single(rep, sd, a.data_dir, a.out, dev, steps=a.bc_steps)
    elif a.stage == "ppo":
        if a.init_ckpt is None:
            a.init_ckpt = a.out / f"bc_{a.rep}_s{a.seed}.pt"
        train_ppo_single(a)


if __name__ == "__main__":
    main()
