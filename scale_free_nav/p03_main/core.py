"""Frozen design, common sensing, split and episode construction."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from examples.collect_sr_data import _SyntheticMovingWorld
from examples.p03_collect import _subsample_nav, resolve_barn_path
from examples.p03_models import build_aux_p03, build_raw_points_p03

from scale_free_nav import (
    RANGES,
    Capability,
    native,
    sample_universal_capability,
    viability_field,
)
from scale_free_nav.envs.barn_env import OfficialBarnDynaEnv

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "design.json").read_text())["formal"]
SEEDS = CFG["training_seeds"]
COURSES = CFG["courses"]
CELLS = ("strong_short", "strong_long", "weak_short", "weak_long")
ARMS = "ABC"  # B is the matched-clock intervention here
VERTICES = 16
ROOT = Path("runs/theory_v2/p03_main_v2/20261222_01")
DOMAINS = ("d1_barn_dyna", "d2_irsim_guided", "d3_cross_delay", "d4_moving")


def init():
    torch.set_num_threads(1)
    native.configure("compiled")


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def held(b, lag):
    h = CFG["holdout"]
    return (b <= h["braking_lte"]) & (lag >= h["linear_lag_gte"])


def train_check(drive):
    b, lag = drive.braking, drive.linear_lag
    if held(b, lag) or held(*np.exp(np.log([b, lag]).astype(np.float32).astype(float))):
        raise ValueError(f"held-out drive {drive}")


def factorial(root, block):
    rng = np.random.default_rng([root, block])
    values = {k: rng.uniform(*r) for k, r in RANGES.items()}
    b = {k: rng.uniform(*r) for k, r in CFG["braking"].items()}
    l = {k: rng.uniform(*r) for k, r in CFG["linear_lag"].items()}
    return {
        k: Capability(
            **{
                **values,
                "braking": b[k.split("_")[0]],
                "linear_lag": l[k.split("_")[1]],
            }
        )
        for k in CELLS
    }


def train_cap(seed, ir=False):
    rng = np.random.default_rng([seed, 8041])
    while True:
        cap = (
            Capability(**{k: rng.uniform(*r) for k, r in RANGES.items()})
            if ir
            else sample_universal_capability(rng)
        )
        if not held(cap.braking, cap.linear_lag):
            train_check(cap)
            return cap


def synthetic(seed):
    # Leave geometry, aspect and all other latent variables on the original stream.
    world = _SyntheticMovingWorld(seed, moving_goal_prob=0.65)
    cap = sample_universal_capability(np.random.default_rng(seed))
    assert world.drive == cap.drive_parameters().dimensionless()
    if held(cap.braking, cap.linear_lag):
        draw = train_cap(seed)
        cap = replace(cap, braking=draw.braking, linear_lag=draw.linear_lag)
        world.drive = cap.drive_parameters().dimensionless()
    train_check(world.drive)
    return world, cap


class Barn(OfficialBarnDynaEnv):
    min_gap = float("inf")

    def _body_clearance_exact(self, *args, **kwargs):
        gap = super()._body_clearance_exact(*args, **kwargs)
        # The simulator culls cylinders farther than 1.5 L from the
        # bounding circle, returning +inf if nothing else is in range.
        if np.isnan(gap) or np.isneginf(gap):
            raise ArithmeticError("invalid collision geometry")
        self.min_gap = min(self.min_gap, float(gap), 1.5)
        return gap

    def step(self, action):
        self.min_gap = float("inf")
        result = super().step(action)
        if not np.isfinite(self.min_gap):
            raise ArithmeticError("missing geometric clearance")
        return result


def barn(mode):
    prob, cross, forward = {
        "mix": (0.45, 0.15, 0.50),
        "barn": (1.0, 0.0, 0.45),
        "dyna": (0.0, 0.15, 0.40),
    }[mode]
    return Barn(
        resolve_barn_path(),
        encoding="lidar_vel",
        split="train",
        barn_prob=prob,
        crossing_prob=cross,
        shape_dr=True,
        forward_only_prob=forward,
        delay_prob=0.0,
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
        dt_star_range=(0.10, 0.24),
        hard_dr=True,
        include_polar=True,
        polar_bins=64,
        polar_max_range=12.0,
        terminal_hold=0.5,
        seed=17,
    )


def encode(arm, drive, fp, nav, aspect, dt, prev, mv):
    if len(nav.points) > 32 or len(fp._start) > VERTICES:
        raise ValueError("geometry would be truncated")
    aux = build_aux_p03(nav, drive, aspect, dt, prev, mv)
    result = {"aux": aux}
    if arm in ("all", "A"):
        pts, verts = build_raw_points_p03(nav, fp, max_verts=VERTICES)
        # Use raw values, including points outside the legacy feature clipping range.
        n = len(nav.points)
        pts[:n, :2] = nav.points
        pts[:n, 2:4] = nav.obstacle_velocity
        pts[:n, 5] = nav.safety_clearance
        result.update(raw_pts=pts, fp_verts=verts)
    for r in ("B", "C") if arm == "all" else (arm,):
        if r == "A":
            continue
        assert r in ("B", "C")
        fld = viability_field(
            drive,
            fp,
            nav,
            grid_size=11,
            horizon=0.8,
            steps_per_phase=12,
            terminal_hold=0.5,
            min_linear_command=mv,
            backup_model="full",
            ideal_motion_on_backup_clock=(r == "B"),
        )
        result["field_" + r.lower()] = fld.channels.astype(np.float32)
    return result


def inputs(arm, drive, fp, nav, aspect, dt, prev, mv):
    features = encode(arm, drive, fp, _subsample_nav(nav, 32), aspect, dt, prev, mv)
    key = {"A": "raw_pts", "B": "field_b", "C": "field_c"}[arm]
    return features[key], features.get("fp_verts", None), features["aux"]
