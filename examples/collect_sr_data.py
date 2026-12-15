"""Collect disjoint multi-domain training pools and same-state counterfactual branches.

All training seeds live strictly in 636000-639999 (disjoint from 631xxx crossings,
635xxx old turns, 8xx/9xx test splits, MagRobotNavGym, and DynaBARN validation worlds).

Modes:
  1. turns          : Guided-teacher strict swept-clearance (>=0.025L) IR-SIM turns (636000+).
  2. moving_target  : Pure-NumPy dimensionless moving-goal + dynamic-crowd pursuit (637000+).
                      Uses ZERO MagRobotNavGym code so MagRobot stays 100% zero-shot.
  3. counterfactual : Same-state counterfactual rollouts (S1 vs S2 per frontier candidate)
                      for supervising the 64-unit GRU / MLP Frontier Selector & VoR Head.
"""

from __future__ import annotations

import argparse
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
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    sample_universal_capability,
)
from scale_free_nav.geometry import PolygonFootprint
from scale_free_nav.representation import Observation, far_polar_map, viability_field
from scale_free_nav.study.evaluation import Trial, _env, run_trial
from scale_free_nav.study.field_policy import accepts
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.vor_network import (
    CAND_DIM,
    HIST_DIM,
    MAX_CANDS,
    TemporalTracker,
    UnifiedDCSVFPolicy,
    _bilinear_backup,
)


# ---------------------------------------------------------------------------
# 1. Guided-teacher strict-clearance IR-SIM turns (636000+)
# ---------------------------------------------------------------------------
def _turn_worker(job):
    course, split, seed, ckpt_path = job
    torch.set_num_threads(1)
    trial = Trial(
        course=course,
        split=split,
        seed=seed,
        policy="vfg_analytic",
        sensor="exact_tracked",
        samples=64,
        iterations=2,
        forward=True,
        planner_seed=seed + 41291,
        padding=0.05,
        sweep=512,
    )
    samples = []
    row = run_trial(_env(), trial, ckpt_path, supervision=samples)
    if row["outcome"] == "success" and row.get("swept_lo_L", -1.0) >= 0.025 and len(samples) >= 8:
        n = len(samples) - 7
        obs = [s for s, _ in samples[:n]]
        acts = np.asarray([a for _, a in samples], dtype=np.float32)
        return (
            np.asarray([o["field"] for o in obs], dtype=np.float32),
            np.asarray([o["aux"] for o in obs], dtype=np.float32),
            np.asarray([o["polar"] for o in obs], dtype=np.float32),
            np.asarray([acts[i : i + 8] for i in range(n)], dtype=np.float32),
            np.full(n, seed, dtype=np.int64),
            1,
        )
    return None


def collect_turns(args):
    courses = ("gate_bend", "gate_slalom", "gate_split")
    jobs = [
        (c, sp, sd, str(args.ckpt))
        for sd in range(args.start, args.start + args.n)
        for c in courses
        for sp in HOLDOUTS
    ]
    t0 = perf_counter()
    sps, auxs, pols, acts, seeds = [], [], [], [], []
    kept = 0
    with ProcessPoolExecutor(
        args.workers, initializer=native.configure, initargs=("compiled",)
    ) as pool:
        for i, res in enumerate(pool.map(_turn_worker, jobs), 1):
            if res is not None:
                sps.append(res[0]); auxs.append(res[1]); pols.append(res[2])
                acts.append(res[3]); seeds.append(res[4]); kept += res[5]
            if i % 72 == 0 or i == len(jobs):
                print(f"[turns] {i}/{len(jobs)} kept={kept} elapsed={perf_counter()-t0:.1f}s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "dataset.npz",
        sp=np.concatenate(sps),
        aux=np.concatenate(auxs),
        polar=np.concatenate(pols),
        act=np.concatenate(acts),
        seed=np.concatenate(seeds),
    )
    meta = dict(mode="turns", start=args.start, n=args.n, total_eps=len(jobs), kept_eps=kept,
                frames=int(sum(len(x) for x in sps)), ckpt=str(args.ckpt))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[turns] saved {meta['frames']} frames from {kept}/{len(jobs)} strict episodes -> {args.out}")


# ---------------------------------------------------------------------------
# 2. Pure-NumPy dimensionless moving-target & dynamic-crowd pursuit (637000+)
# ---------------------------------------------------------------------------
class _SyntheticMovingWorld:
    """Purely dimensionless abstract world with moving discs and a moving/static goal."""

    def __init__(self, seed: int, moving_goal_prob: float = 0.70):
        rng = np.random.default_rng(seed)
        cap = sample_universal_capability(rng)
        self.drive = cap.drive_parameters().dimensionless()
        self.aspect = float(np.clip(cap.aspect, 0.28, 0.90))
        self.fp = PolygonFootprint(box(-0.5, -self.aspect / 2.0, 0.5, self.aspect / 2.0))
        self.min_v = 0.0 if rng.random() < 0.70 else -1.0
        self.dt = float(rng.uniform(0.10, 0.22))
        self.safety = float(rng.uniform(0.06, 0.11))

        # Arena [-6, 6] x [-6, 6] in L units
        self.half_box = 6.2
        self.state = np.array([
            rng.uniform(-4.0, -1.5), rng.uniform(-3.0, 3.0),
            rng.uniform(-math.pi, math.pi), 0.0, 0.0
        ], dtype=float)
        # Goal starts 3.5..7.5L away, possibly behind/beside robot!
        g_ang = rng.uniform(-math.pi, math.pi)
        g_dist = rng.uniform(3.5, 7.0)
        self.goal = np.clip(self.state[:2] + g_dist * np.array([math.cos(g_ang), math.sin(g_ang)]), -4.8, 4.8)
        self.goal_moving = bool(rng.random() < moving_goal_prob)
        if self.goal_moving:
            gv_ang = rng.uniform(-math.pi, math.pi)
            gv_spd = rng.uniform(0.18, 0.52)
            self.goal_vel = gv_spd * np.array([math.cos(gv_ang), math.sin(gv_ang)])
            self.goal_turn = float(rng.uniform(-0.35, 0.35))
        else:
            self.goal_vel = np.zeros(2)
            self.goal_turn = 0.0

        # 8..14 circular obstacles (mix of moving and static)
        n_obs = int(rng.integers(8, 15))
        centers, radii, vels = [], [], []
        for _ in range(n_obs * 8):
            if len(centers) >= n_obs:
                break
            r = float(rng.uniform(0.22, 0.48))
            p = rng.uniform(-5.2, 5.2, size=2)
            if np.hypot(*(p - self.state[:2])) < r + 1.15:
                continue
            if np.hypot(*(p - self.goal)) < r + 0.70:
                continue
            if any(np.hypot(*(p - c)) < r + cr + 0.35 for c, cr in zip(centers, radii)):
                continue
            if rng.random() < 0.80:
                va = rng.uniform(-math.pi, math.pi)
                vs = rng.uniform(0.15, 0.65)
                v = vs * np.array([math.cos(va), math.sin(va)])
            else:
                v = np.zeros(2)
            centers.append(p); radii.append(r); vels.append(v)
        self.obs_p = np.asarray(centers, dtype=float) if centers else np.zeros((0, 2))
        self.obs_r = np.asarray(radii, dtype=float) if radii else np.zeros((0,))
        self.obs_v = np.asarray(vels, dtype=float) if vels else np.zeros((0, 2))
        self.previous = np.zeros(2, dtype=float)
        self.steps = 0
        self.max_steps = 170

    def clone_state(self):
        return (
            self.state.copy(), self.goal.copy(), self.goal_vel.copy(),
            self.obs_p.copy(), self.obs_v.copy(), self.previous.copy(), self.steps
        )

    def restore_state(self, snap):
        s, g, gv, op, ov, prev, st = snap
        self.state = s.copy(); self.goal = g.copy(); self.goal_vel = gv.copy()
        self.obs_p = op.copy(); self.obs_v = ov.copy(); self.previous = prev.copy(); self.steps = st

    def scan(self, n_rays: int = 32, max_range: float = 8.0) -> Observation:
        x, y, th = self.state[:3]
        angs = np.linspace(-math.pi, math.pi, n_rays, endpoint=False) + th
        dx = np.cos(angs); dy = np.sin(angs)
        best_t = np.full(n_rays, max_range, dtype=float)
        best_v = np.zeros((n_rays, 2), dtype=float)

        # Arena box walls at +-half_box
        hb = self.half_box
        for coord, d_c in ((x, dx), (y, dy)):
            pos_m = d_c > 1e-8
            neg_m = d_c < -1e-8
            t_hi = np.where(pos_m, (hb - coord) / np.where(pos_m, d_c, 1.0), max_range)
            t_lo = np.where(neg_m, (-hb - coord) / np.where(neg_m, d_c, -1.0), max_range)
            best_t = np.minimum(best_t, np.minimum(t_hi, t_lo))

        # Ray-circle intersection (vectorized)
        if len(self.obs_p) > 0:
            ocx = x - self.obs_p[:, 0]  # (M,)
            ocy = y - self.obs_p[:, 1]
            b = ocx[None, :] * dx[:, None] + ocy[None, :] * dy[:, None]  # (R, M)
            c = ocx * ocx + ocy * ocy - self.obs_r * self.obs_r          # (M,)
            disc = b * b - c[None, :]
            hit = disc >= 0.0
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            t1 = -b - sqrt_d
            t_hit = np.where(hit & (t1 > 0.02), t1, np.inf)
            idx_min = np.argmin(t_hit, axis=1)
            val_min = t_hit[np.arange(n_rays), idx_min]
            closer = val_min < best_t
            best_t = np.where(closer, val_min, best_t)
            best_v[closer] = self.obs_v[idx_min[closer]]

        hit_mask = best_t < max_range - 1e-3
        c_th, s_th = math.cos(th), math.sin(th)
        local_angs = angs[hit_mask] - th
        pts_b = np.column_stack((best_t[hit_mask] * np.cos(local_angs), best_t[hit_mask] * np.sin(local_angs)))
        vw = best_v[hit_mask]
        vels_b = np.column_stack((c_th * vw[:, 0] + s_th * vw[:, 1], -s_th * vw[:, 0] + c_th * vw[:, 1]))
        dg = self.goal - self.state[:2]
        goal_b = np.array([c_th * dg[0] + s_th * dg[1], -s_th * dg[0] + c_th * dg[1]], dtype=float)
        return Observation(
            points=pts_b, velocity=self.state[3:].copy(), goal=goal_b,
            obstacle_velocity=vels_b, safety_clearance=self.safety,
        )

    def min_clearance(self) -> float:
        x, y, th = self.state[:3]
        c_th, s_th = math.cos(th), math.sin(th)
        # Wall clearance
        r_bound = 0.5 * math.hypot(1.0, self.aspect)
        clr = min(self.half_box - abs(x), self.half_box - abs(y)) - r_bound
        if len(self.obs_p) > 0:
            off = self.obs_p - self.state[:2]
            lx = c_th * off[:, 0] + s_th * off[:, 1]
            ly = -s_th * off[:, 0] + c_th * off[:, 1]
            d = self.fp.signed_distance(np.column_stack((lx, ly))) - self.obs_r
            clr = min(clr, float(np.min(d)))
        return float(clr)

    def step(self, u: np.ndarray) -> tuple[bool, bool, float]:
        u_c = np.array([np.clip(float(u[0]), self.min_v, 1.0), np.clip(float(u[1]), -1.0, 1.0)])
        sub = 4
        dt_s = self.dt / sub
        min_c = float("inf")
        for _ in range(sub):
            self.state = self.drive.step(self.state, u_c, dt_s)
            if len(self.obs_p) > 0:
                self.obs_p += self.obs_v * dt_s
                for d_i in range(2):
                    over = self.obs_p[:, d_i] > self.half_box - self.obs_r - 0.1
                    under = self.obs_p[:, d_i] < -(self.half_box - self.obs_r - 0.1)
                    self.obs_v[over, d_i] = -abs(self.obs_v[over, d_i])
                    self.obs_v[under, d_i] = abs(self.obs_v[under, d_i])
            if self.goal_moving:
                ca, sa = math.cos(self.goal_turn * dt_s), math.sin(self.goal_turn * dt_s)
                self.goal_vel = np.array([ca * self.goal_vel[0] - sa * self.goal_vel[1],
                                          sa * self.goal_vel[0] + ca * self.goal_vel[1]])
                self.goal += self.goal_vel * dt_s
                for d_i in range(2):
                    if self.goal[d_i] > 4.9:
                        self.goal[d_i] = 4.9; self.goal_vel[d_i] = -abs(self.goal_vel[d_i])
                    elif self.goal[d_i] < -4.9:
                        self.goal[d_i] = -4.9; self.goal_vel[d_i] = abs(self.goal_vel[d_i])
            min_c = min(min_c, self.min_clearance())
            if min_c <= 0.0:
                self.previous = u_c; self.steps += 1
                return False, True, min_c
        self.previous = u_c; self.steps += 1
        arrived = float(np.hypot(*(self.goal - self.state[:2]))) <= 0.55
        return arrived, False, min_c

    def obs_dict(self, nav32: Observation, nav_dense: Observation | None = None) -> dict[str, np.ndarray]:
        fld = viability_field(
            self.drive, self.fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=self.min_v
        )
        keys = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
        pi_vals = [float(np.clip(getattr(self.drive, k), *UNIVERSAL_RANGES[k])) for k in keys]
        dist = float(np.hypot(nav32.goal[0], nav32.goal[1]))
        heading = float(math.atan2(nav32.goal[1], nav32.goal[0]))
        aux = np.r_[
            nav32.velocity, dist, math.sin(heading), math.cos(heading),
            pi_vals, float(np.clip(self.aspect, *UNIVERSAL_RANGES["aspect"])),
            self.dt, self.previous
        ].astype(np.float32)
        pol = far_polar_map(nav_dense if nav_dense is not None else nav32, n_bins=64, max_range=12.0).astype(np.float32)
        return {"field": fld.channels.astype(np.float32), "aux": aux, "polar": pol}


def _moving_worker(seed: int):
    torch.set_num_threads(1)
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.70)
    mppi = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=96, n_iters=2), seed=seed + 17)
    guide = LocalGeodesicGuidance(enable_goal_lead=True)
    prev_seq = None
    samples = []
    min_ep_clr = float("inf")
    for _ in range(world.max_steps):
        nav32 = world.scan(32)
        nav96 = world.scan(96)
        eff_goal = guide.observe(nav96, turn_rate=world.drive.turn, aspect=world.aspect, dt_star=world.dt)
        obs = world.obs_dict(nav32, nav96)
        g_goal = eff_goal if not np.allclose(eff_goal, nav96.goal) else None
        plan = mppi.solve(
            world.drive, world.fp, nav96,
            min_linear_command=world.min_v, prev_u=world.previous,
            warm_start=prev_seq, dt_sim_star=world.dt, guide_goal=g_goal,
        )
        u, _, _ = mppi.certify_action_with_brake(
            world.drive, world.fp, nav96, plan["action"],
            dt_sim_star=world.dt, min_linear_command=world.min_v,
            extra_candidates=plan["candidate_actions"],
        )
        prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        samples.append((obs, u))
        arr, col, c_step = world.step(u)
        min_ep_clr = min(min_ep_clr, c_step)
        if col:
            return None
        if arr:
            if min_ep_clr >= 0.025 and len(samples) >= 8:
                n = len(samples) - 7
                obs_l = [s for s, _ in samples[:n]]
                acts = np.asarray([a for _, a in samples], dtype=np.float32)
                return (
                    np.asarray([o["field"] for o in obs_l], dtype=np.float32),
                    np.asarray([o["aux"] for o in obs_l], dtype=np.float32),
                    np.asarray([o["polar"] for o in obs_l], dtype=np.float32),
                    np.asarray([acts[i : i + 8] for i in range(n)], dtype=np.float32),
                    np.full(n, seed, dtype=np.int64),
                    1,
                )
            return None
    return None


def collect_moving(args):
    seeds_in = list(range(args.start, args.start + args.n))
    t0 = perf_counter()
    sps, auxs, pols, acts, seeds = [], [], [], [], []
    kept = 0
    with ProcessPoolExecutor(
        args.workers, initializer=native.configure, initargs=("compiled",)
    ) as pool:
        for i, res in enumerate(pool.map(_moving_worker, seeds_in), 1):
            if res is not None:
                sps.append(res[0]); auxs.append(res[1]); pols.append(res[2])
                acts.append(res[3]); seeds.append(res[4]); kept += res[5]
            if i % 64 == 0 or i == len(seeds_in):
                print(f"[moving_target] {i}/{len(seeds_in)} kept={kept} elapsed={perf_counter()-t0:.1f}s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "dataset.npz",
        sp=np.concatenate(sps),
        aux=np.concatenate(auxs),
        polar=np.concatenate(pols),
        act=np.concatenate(acts),
        seed=np.concatenate(seeds),
    )
    meta = dict(mode="moving_target", start=args.start, n=args.n, kept_eps=kept,
                frames=int(sum(len(x) for x in sps)))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[moving_target] saved {meta['frames']} frames from {kept}/{len(seeds_in)} episodes -> {args.out}")


# ---------------------------------------------------------------------------
# 3. Same-state counterfactual branching for GRU / MLP Frontier & VoR Head
# ---------------------------------------------------------------------------
_CF_POL = None


def _cf_init(ckpt_path: str):
    global _CF_POL
    torch.set_num_threads(1)
    native.configure("compiled")
    _CF_POL = UnifiedDCSVFPolicy.load(ckpt_path, device="cpu")


def _cf_moving_worker(seed: int):
    """Roll out frozen student on synthetic moving-target/crowd world & branch counterfactually."""
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.75)
    mppi = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2), seed=seed + 99)
    guide = LocalGeodesicGuidance(enable_goal_lead=True)
    tracker = TemporalTracker()
    prev_seq = None

    seq_sp, seq_aux, seq_hist, seq_u, seq_bclr = [], [], [], [], []
    seq_cfeats, seq_cmask = [], []
    seq_vor_mask, seq_risk_y, seq_prog_y, seq_cost_y = [], [], [], []
    seq_fr_mask, seq_fr_y = [], []

    H_CF = 7
    for step in range(min(world.max_steps, 140)):
        nav32 = world.scan(32)
        nav96 = world.scan(96)
        eff_goal = guide.observe(nav96, turn_rate=world.drive.turn, aspect=world.aspect, dt_star=world.dt)
        hist = tracker.step_features(nav96, world.dt)
        obs = world.obs_dict(nav32, nav96)
        chunk, cond_t = _CF_POL.propose_chunk(
            obs["field"], obs["aux"], obs_polar=obs["polar"], min_linear_command=world.min_v
        )
        u_s1 = chunk[0]
        b_clr = _bilinear_backup(obs["field"], u_s1)
        gres = guide.query()

        # Decide whether to run counterfactual branch at this decision point
        g_dist0 = float(np.hypot(*(world.goal - world.state[:2])))
        phys_ok = accepts(obs["field"], u_s1, nav96)
        do_cf = (step % 4 == 0) or (not phys_ok) or gres.occluded or (tracker._stall_ticks >= 3)

        vor_m = 0.0; risk_y = 0.0; prog_y = 0.0; cost_y = 0.25
        fr_m = 0.0; fr_y = 0

        if do_cf:
            snap = world.clone_state()
            # Branch 0: Execute S1 now, then continue S1 for H_CF-1 steps
            def eval_branch(first_u, use_mppi_guide=None):
                world.restore_state(snap)
                m_c = float("inf")
                arr_b = col_b = False
                p_seq = None
                for k in range(H_CF):
                    if k == 0:
                        uk = first_u
                    else:
                        n32 = world.scan(32); n96 = world.scan(96)
                        if use_mppi_guide is not None and k <= 2:
                            pl = mppi.solve(world.drive, world.fp, n96, min_linear_command=world.min_v,
                                            prev_u=world.previous, warm_start=p_seq, dt_sim_star=world.dt,
                                            guide_goal=use_mppi_guide)
                            uk, _, _ = mppi.certify_action_with_brake(
                                world.drive, world.fp, n96, pl["action"], dt_sim_star=world.dt,
                                min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"])
                            p_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
                        else:
                            ob = world.obs_dict(n32, n96)
                            ck, _ = _CF_POL.propose_chunk(ob["field"], ob["aux"], obs_polar=ob["polar"], min_linear_command=world.min_v)
                            uk = ck[0]
                    ar, co, cs = world.step(uk)
                    m_c = min(m_c, cs)
                    if co: col_b = True; break
                    if ar: arr_b = True; break
                g_end = 0.0 if arr_b else float(np.hypot(*(world.goal - world.state[:2])))
                prog = (g_dist0 - g_end) / max(1.0, H_CF * world.dt)
                return (not col_b), m_c, prog, arr_b

            safe_s1, clr_s1, prog_s1, _ = eval_branch(u_s1, None)

            # Branch S2 for each valid frontier candidate (or eff_goal when open)
            valid_ks = np.flatnonzero(gres.valid_mask)
            if len(valid_ks) == 0:
                valid_ks = np.array([0])
            best_score = -1e9
            best_k = 0
            best_s2 = (False, -1.0, -1.0, False)
            for k in valid_ks:
                g_cand = gres.candidates[k] if gres.occluded else (eff_goal if not np.allclose(eff_goal, nav96.goal) else None)
                world.restore_state(snap)
                pl = mppi.solve(world.drive, world.fp, nav96, min_linear_command=world.min_v,
                                prev_u=world.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                                dt_sim_star=world.dt, guide_goal=g_cand)
                u_s2, _, _ = mppi.certify_action_with_brake(
                    world.drive, world.fp, nav96, pl["action"], dt_sim_star=world.dt,
                    min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"])
                res_k = eval_branch(u_s2, g_cand)
                sc_k = 10.0 * float(res_k[0]) + 2.5 * res_k[2] + 1.5 * min(res_k[1], 0.35) + 4.0 * float(res_k[3])
                if sc_k > best_score:
                    best_score = sc_k; best_k = int(k); best_s2 = res_k
            world.restore_state(snap)

            vor_m = 1.0
            risk_y = 1.0 if ((not safe_s1 and best_s2[0]) or (clr_s1 < 0.04 and best_s2[1] > clr_s1 + 0.06)) else 0.0
            prog_y = float(np.clip(best_s2[2] - prog_s1, -1.0, 1.0))
            cost_y = 0.0 if (risk_y > 0.5 or prog_y > 0.25) else 1.0
            if gres.occluded and len(valid_ks) >= 2:
                fr_m = 1.0; fr_y = best_k

        seq_sp.append(obs["field"].astype(np.float32))
        seq_aux.append(obs["aux"].astype(np.float32))
        seq_hist.append(hist)
        seq_u.append(u_s1.astype(np.float32))
        seq_bclr.append(np.float32(b_clr))
        seq_cfeats.append(gres.features.astype(np.float32))
        seq_cmask.append(gres.valid_mask.astype(bool))
        seq_vor_mask.append(np.float32(vor_m))
        seq_risk_y.append(np.float32(risk_y))
        seq_prog_y.append(np.float32(prog_y))
        seq_cost_y.append(np.float32(cost_y))
        seq_fr_mask.append(np.float32(fr_m))
        seq_fr_y.append(np.int64(fr_y))

        # Advance main trajectory using physics-gated guided MPPI so we visit realistic states!
        if phys_ok and (tracker._stall_ticks < 4):
            u_exec = u_s1; used = False
            prev_seq = np.vstack([chunk[1:], chunk[-1:]])
        else:
            g_use = gres.guide_goal if (gres.occluded or not np.allclose(eff_goal, nav96.goal)) else None
            pl = mppi.solve(world.drive, world.fp, nav96, min_linear_command=world.min_v,
                            prev_u=world.previous, warm_start=prev_seq, proposals=chunk[None, :, :],
                            dt_sim_star=world.dt, guide_goal=g_use)
            u_exec, _, _ = mppi.certify_action_with_brake(
                world.drive, world.fp, nav96, pl["action"], dt_sim_star=world.dt,
                min_linear_command=world.min_v, extra_candidates=pl["candidate_actions"])
            prev_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
            used = True
        next_st = world.drive.step(np.r_[0.0, 0.0, 0.0, nav96.velocity], u_exec, world.dt)
        tracker.record_execution(used, next_st[3:])
        arr, col, _ = world.step(u_exec)
        if arr or col:
            break

    if len(seq_sp) < 8:
        return None
    return dict(
        sp=np.asarray(seq_sp), aux=np.asarray(seq_aux), hist=np.asarray(seq_hist), u=np.asarray(seq_u),
        bclr=np.asarray(seq_bclr), cfeats=np.asarray(seq_cfeats), cmask=np.asarray(seq_cmask),
        vor_mask=np.asarray(seq_vor_mask), risk_y=np.asarray(seq_risk_y),
        prog_y=np.asarray(seq_prog_y), cost_y=np.asarray(seq_cost_y),
        fr_mask=np.asarray(seq_fr_mask), fr_y=np.asarray(seq_fr_y),
    )


def _cf_irsim_worker(job):
    """Roll out frozen student on IR-SIM turns/crossings & compute fast horizon-matched CF labels."""
    course, split, seed = job
    env = _env()
    env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    sensor = TrackSensor("exact_tracked", 0, seed)
    model = inner.drive.model
    mppi = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2), seed=seed + 77)
    guide = LocalGeodesicGuidance(enable_goal_lead=False)
    tracker = TemporalTracker()
    prev_seq = None

    seq_sp, seq_aux, seq_hist, seq_u, seq_bclr = [], [], [], [], []
    seq_cfeats, seq_cmask = [], []
    seq_vor_mask, seq_risk_y, seq_prog_y, seq_cost_y = [], [], [], []
    seq_fr_mask, seq_fr_y = [], []

    for step in range(180):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav = replace(nav, safety_clearance=nav.safety_clearance + 0.05)
        guide.observe(nav, turn_rate=model.turn, aspect=inner.footprint_width, dt_star=inner.dt)
        hist = tracker.step_features(nav, inner.dt)
        from scale_free_nav.study.crossings import network_input
        obs = network_input(nav, model, inner.footprint, inner.footprint_width, inner.dt, inner.previous, 0.0)
        chunk, cond_t = _CF_POL.propose_chunk(
            obs["field"], obs["aux"], obs_polar=obs["polar"], min_linear_command=0.0
        )
        u_s1 = chunk[0]
        b_clr = _bilinear_backup(obs["field"], u_s1)
        gres = guide.query()
        phys_ok = accepts(obs["field"], u_s1, nav)

        do_cf = (step % 4 == 0) or (not phys_ok) or gres.occluded
        vor_m = 0.0; risk_y = 0.0; prog_y = 0.0; cost_y = 0.25
        fr_m = 0.0; fr_y = 0

        if do_cf:
            # Fast exact 8-step physical rollout comparison (same-state counterfactual in dynamics model!)
            safe_s1, clr_s1 = mppi.certify_sequence(
                model, inner.footprint, nav, chunk, prev_u=inner.previous,
                min_linear_command=0.0, dt_sim_star=inner.dt
            )
            # Compute S1 endpoint progress toward geodesic target (or true goal if visible)
            eval_target = gres.guide_goal if gres.occluded else nav.goal
            st_s1 = np.r_[0.0, 0.0, 0.0, nav.velocity]
            for k in range(len(chunk)):
                st_s1 = model.step(st_s1, chunk[k], inner.dt)
            g0 = float(np.hypot(eval_target[0], eval_target[1]))
            prog_s1 = (g0 - float(np.hypot(*(eval_target - st_s1[:2])))) / max(1.0, len(chunk) * inner.dt)

            valid_ks = np.flatnonzero(gres.valid_mask)
            if len(valid_ks) == 0:
                valid_ks = np.array([0])
            best_sc = -1e9; best_k = 0; best_s2 = (False, -1.0, -1.0)
            for k in valid_ks:
                g_c = gres.candidates[k] if gres.occluded else None
                pl = mppi.solve(
                    model, inner.footprint, nav, min_linear_command=0.0, prev_u=inner.previous,
                    warm_start=prev_seq, proposals=chunk[None, :, :], dt_sim_star=inner.dt, guide_goal=g_c
                )
                st_k = np.r_[0.0, 0.0, 0.0, nav.velocity]
                for j in range(len(pl["sequence"])):
                    st_k = model.step(st_k, pl["sequence"][j], inner.dt)
                prog_k = (g0 - float(np.hypot(*(eval_target - st_k[:2])))) / max(1.0, len(pl["sequence"]) * inner.dt)
                # Prefer candidates with high geodesic alignment (k==0 is shortest geodesic path) + safe high progress
                geo_bonus = 0.8 if (k == 0 and gres.occluded) else 0.0
                sc_k = 10.0 * float(pl["clear"]) + 2.5 * prog_k + 1.2 * min(float(pl["min_clr"]), 0.35) + geo_bonus
                if sc_k > best_sc:
                    best_sc = sc_k; best_k = int(k); best_s2 = (bool(pl["clear"]), float(pl["min_clr"]), prog_k)

            vor_m = 1.0
            risk_y = 1.0 if ((not safe_s1 and best_s2[0]) or (clr_s1 < 0.03 and best_s2[1] > clr_s1 + 0.06)) else 0.0
            prog_y = float(np.clip(best_s2[2] - prog_s1, -1.0, 1.0))
            cost_y = 0.0 if (risk_y > 0.5 or prog_y > 0.25) else 1.0
            if gres.occluded and len(valid_ks) >= 2:
                fr_m = 1.0; fr_y = best_k

        seq_sp.append(obs["field"].astype(np.float32))
        seq_aux.append(obs["aux"].astype(np.float32))
        seq_hist.append(hist)
        seq_u.append(u_s1.astype(np.float32))
        seq_bclr.append(np.float32(b_clr))
        seq_cfeats.append(gres.features.astype(np.float32))
        seq_cmask.append(gres.valid_mask.astype(bool))
        seq_vor_mask.append(np.float32(vor_m))
        seq_risk_y.append(np.float32(risk_y))
        seq_prog_y.append(np.float32(prog_y))
        seq_cost_y.append(np.float32(cost_y))
        seq_fr_mask.append(np.float32(fr_m))
        seq_fr_y.append(np.int64(fr_y))

        if phys_ok:
            u_exec = u_s1; used = False; prev_seq = np.vstack([chunk[1:], chunk[-1:]])
        else:
            g_use = gres.guide_goal if gres.occluded else None
            pl = mppi.solve(model, inner.footprint, nav, min_linear_command=0.0, prev_u=inner.previous,
                            warm_start=prev_seq, proposals=chunk[None, :, :], dt_sim_star=inner.dt, guide_goal=g_use)
            u_exec, _, _ = mppi.certify_action_with_brake(
                model, inner.footprint, nav, pl["action"], dt_sim_star=inner.dt,
                min_linear_command=0.0, extra_candidates=pl["candidate_actions"])
            prev_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]]); used = True

        next_st = model.step(np.r_[0.0, 0.0, 0.0, nav.velocity], u_exec, inner.dt)
        tracker.record_execution(used, next_st[3:])
        _, _, term, trunc, _ = env.step(u_exec)
        if term or trunc:
            break

    if len(seq_sp) < 8:
        return None
    return dict(
        sp=np.asarray(seq_sp), aux=np.asarray(seq_aux), hist=np.asarray(seq_hist), u=np.asarray(seq_u),
        bclr=np.asarray(seq_bclr), cfeats=np.asarray(seq_cfeats), cmask=np.asarray(seq_cmask),
        vor_mask=np.asarray(seq_vor_mask), risk_y=np.asarray(seq_risk_y),
        prog_y=np.asarray(seq_prog_y), cost_y=np.asarray(seq_cost_y),
        fr_mask=np.asarray(seq_fr_mask), fr_y=np.asarray(seq_fr_y),
    )


def collect_counterfactual(args):
    t0 = perf_counter()
    ir_jobs = [
        (c, sp, sd)
        for sd in range(638000, 638000 + args.n_irsim)
        for c in ("gate_bend", "gate_slalom", "gate_split", "gate_sync")
        for sp in HOLDOUTS
    ]
    mv_jobs = list(range(638500, 638500 + args.n_moving))
    episodes = []
    with ProcessPoolExecutor(
        args.workers, initializer=_cf_init, initargs=(str(args.ckpt),)
    ) as pool:
        for i, res in enumerate(pool.map(_cf_irsim_worker, ir_jobs), 1):
            if res is not None:
                episodes.append(res)
            if i % 64 == 0 or i == len(ir_jobs):
                print(f"[cf-irsim] {i}/{len(ir_jobs)} eps={len(episodes)} elapsed={perf_counter()-t0:.1f}s", flush=True)
        for i, res in enumerate(pool.map(_cf_moving_worker, mv_jobs), 1):
            if res is not None:
                episodes.append(res)
            if i % 48 == 0 or i == len(mv_jobs):
                print(f"[cf-moving] {i}/{len(mv_jobs)} eps={len(episodes)} elapsed={perf_counter()-t0:.1f}s", flush=True)

    # Pack variable-length sequences into padded (E, T_max, ...) arrays for fast GPU GRU training
    T_max = max(len(e["sp"]) for e in episodes)
    E = len(episodes)
    out = dict(
        lengths=np.array([len(e["sp"]) for e in episodes], dtype=np.int32),
        sp=np.zeros((E, T_max, 4, 11, 11), dtype=np.float32),
        aux=np.zeros((E, T_max, 15), dtype=np.float32),
        hist=np.zeros((E, T_max, HIST_DIM), dtype=np.float32),
        u=np.zeros((E, T_max, 2), dtype=np.float32),
        bclr=np.zeros((E, T_max), dtype=np.float32),
        cfeats=np.zeros((E, T_max, MAX_CANDS, CAND_DIM), dtype=np.float32),
        cmask=np.zeros((E, T_max, MAX_CANDS), dtype=bool),
        vor_mask=np.zeros((E, T_max), dtype=np.float32),
        risk_y=np.zeros((E, T_max), dtype=np.float32),
        prog_y=np.zeros((E, T_max), dtype=np.float32),
        cost_y=np.zeros((E, T_max), dtype=np.float32),
        fr_mask=np.zeros((E, T_max), dtype=np.float32),
        fr_y=np.zeros((E, T_max), dtype=np.int64),
    )
    for i, e in enumerate(episodes):
        L = len(e["sp"])
        for k in out:
            if k != "lengths":
                out[k][i, :L] = e[k]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "cf_sequences.npz", **out)
    meta = dict(
        mode="counterfactual", episodes=E, T_max=T_max,
        vor_labels=int(out["vor_mask"].sum()),
        risk_pos=int((out["risk_y"] * out["vor_mask"]).sum()),
        fr_labels=int(out["fr_mask"].sum()),
        ckpt=str(args.ckpt),
    )
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[cf] saved {meta} -> {args.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("turns", "moving_target", "counterfactual"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=Path("runs/study/route13/field_s31.pt"))
    p.add_argument("--start", type=int, default=636000)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--n-irsim", type=int, default=32)
    p.add_argument("--n-moving", type=int, default=192)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    if a.mode == "turns":
        collect_turns(a)
    elif a.mode == "moving_target":
        collect_moving(a)
    else:
        collect_counterfactual(a)


if __name__ == "__main__":
    main()
