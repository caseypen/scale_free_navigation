"""Record 6 publication-grade challenging demo GIFs (Static + Dynamic across all 3 simulators).

Uses the EXACT SAME frozen Meta-Foundation v4 checkpoint (`checkpoints/flow_meta_v4_s4.pt`)
to generate 6 challenging animated GIFs for README.md:
  1. `assets/demo_barn_static.gif`       — Official Jackal BARN Hard Static Slalom (world #290, 2.0 m/s)
  2. `assets/demo_barn_dynamic.gif`      — Official Jackal DynaBARN Hard Crowd (world #54, 23 moving obs)
  3. `assets/demo_irsim_static.gif`      — IR-SIM 9.6x Scale x 3.3x Aspect Static Clutter (0.25m vs 2.40m)
  4. `assets/demo_irsim_dynamic.gif`     — IR-SIM 9.6x Scale x 3.3x Aspect Dynamic Clutter (0.25m vs 2.40m)
  5. `assets/demo_magrobot_static.gif`   — Zhou 6.0 mm Magnetic Microrobot Static Clutter (Schema-3 orig100)
  6. `assets/demo_magrobot_dynamic.gif`  — Zhou 6.0 mm Microrobot (10 Moving Obs + Moving Goal, scan_diff)

Usage:
  python examples/record_demo_gifs.py --barn-root /path/to/barn_official
  python examples/record_demo_gifs.py --skip-barn   # generates IR-SIM + MagRobot GIFs without BARN
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

from scale_free_nav import (
    DEFAULT_CHECKPOINT,
    Capability,
    DCSVFFlowPolicy,
    FlowMPPIController,
    Observation,
    ScaleFreeMPPIConfig,
    ensure_simulators_on_path,
    resolve_barn_root,
)
from scale_free_nav.envs.irsim_env import CapabilityEnv, make_irsim_controller
from scale_free_nav.envs.magrobot_env import (
    FlowMicroController,
    extract_scan,
    make_magrobot_schema_env,
    make_magrobot_stress_env,
)

ensure_simulators_on_path()

BG = "#f8fafc"
C_ROBOT = "#005b96"
C_S1 = "#0284c7"
C_S2 = "#be185d"
C_DYN = "#dc2626"
C_STAT = "#475569"
C_WALL = "#1e293b"
C_GOAL = "#d97706"
C_RAY = "#06b6d4"


def _fig_to_pil(fig, dpi: int = 96) -> Image.Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    buf.close()
    return im


def _save_gif(frames: list[Image.Image], path: Path, fps: int = 12, hold_end: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    all_frames = frames + [frames[-1]] * hold_end
    q_frames = [
        f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for f in all_frames
    ]
    q_frames[0].save(
        path,
        save_all=True,
        append_images=q_frames[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )
    kb = path.stat().st_size / 1024.0
    print(f"Saved {path} ({len(all_frames)} frames, {kb:.0f} KB)", flush=True)


def _rect_poly(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    hl, hw = 0.5 * length, 0.5 * width
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return corners @ R.T + np.array([x, y])


def _draw_trail(ax, xs, ys, s2_flags):
    if len(xs) < 2:
        return
    for i in range(len(xs) - 1):
        col = C_S2 if s2_flags[i] else C_S1
        ax.plot([xs[i], xs[i + 1]], [ys[i], ys[i + 1]], color=col, lw=2.2, alpha=0.88, zorder=5)


def record_barn_static(ckpt_path: Path, barn_root: Path, world_idx: int, out_path: Path) -> None:
    """Record a hard Official BARN static dense slalom world (2.0 m/s, tight gaps)."""
    import run_case_barn as rcb
    from barn_loader import _barn_world as bw

    torch.set_num_threads(1)
    world = bw.load_world(barn_root / "worlds" / "BARN", world_idx)
    pose = bw.START.copy()
    goal_w = bw.GOAL[:2].copy()
    max_steps = int(round(bw.TIME_LIMIT / bw.DT))

    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
    mppi_cfg = ScaleFreeMPPIConfig(horizon=12, dt_star=0.24, substeps=3, n_samples=64, n_iters=2)
    ctrl = FlowMPPIController(policy, mppi_config=mppi_cfg, use_system2=True, k_proposals=16, n_ode_steps=4, seed=202)
    dt_star = bw.DT / rcb._JACKAL_DRIVE_PHYS.time_scale

    actual_vel = np.zeros(2, dtype=float)
    prev_u = np.zeros(2, dtype=float)
    snaps = []
    min_gap = float("inf")
    arrived = False

    for k in range(max_steps):
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            arrived = True
            break
        pts_w, _ = world.scan(pose)
        vels_w = np.zeros_like(pts_w)
        pts_b, vels_b = rcb._world_to_body_pts_vels(pose, pts_w, vels_w) if len(pts_w) else (np.zeros((0, 2)), np.zeros((0, 2)))
        target_w = rcb._subgoal_world(world, pose)
        c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
        dg = target_w - pose[:2]
        goal_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
        nav_dense = Observation.from_physical(
            rcb._JACKAL_DRIVE_PHYS, pts_b, actual_vel, goal_b,
            obstacle_velocity=vels_b, safety_clearance=bw.CLEARANCE,
        )
        obs_dict = rcb._build_flow_obs(
            nav_dense, pts_b, vels_b, prev_u, policy.encoding,
            include_polar=policy.use_far_polar, polar_bins=policy.polar_bins, polar_max_range=policy.polar_max_range,
        )
        u, used_s2 = ctrl.act(
            obs_dict, rcb._JACKAL_DRIVE_DIMLESS, rcb._JACKAL_FP_NORM, nav_dense,
            min_linear_command=rcb._JACKAL_MIN_V, prev_u=prev_u, dt_star=dt_star,
        )
        cmd_raw = np.array([
            np.clip(u[0] * bw.FORWARD_SPEED, bw.REVERSE_SPEED, bw.FORWARD_SPEED),
            np.clip(u[1] * bw.MAX_YAW_SPEED, -bw.MAX_YAW_SPEED, bw.MAX_YAW_SPEED),
        ], dtype=float)
        lo = np.maximum([bw.REVERSE_SPEED, -bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
        hi = np.minimum([bw.FORWARD_SPEED, bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
        wire = np.clip(cmd_raw, lo, hi)
        prev_u = np.array([wire[0] / bw.FORWARD_SPEED, wire[1] / bw.MAX_YAW_SPEED], dtype=float)
        actual_vel = wire.copy()
        gap_m, is_coll, _, _ = bw.hold_check(world, pose, wire)
        min_gap = min(min_gap, float(gap_m))
        snaps.append({
            "k": k, "pose": pose.copy(), "pts_w": pts_w.copy(),
            "v": float(wire[0]), "gap": float(gap_m), "min_gap": min_gap, "used_s2": bool(used_s2),
        })
        if is_coll:
            break
        pose = bw.transform_pose(pose, wire, bw.DT)

    print(f"[GIF BARN Static world_{world_idx}] arrived={arrived}, steps={len(snaps)}, min_gap={min_gap:.3f}m", flush=True)
    stride = max(1, int(np.ceil(len(snaps) / 58)))
    idxs = list(range(0, len(snaps), stride))
    if idxs[-1] != len(snaps) - 1:
        idxs.append(len(snaps) - 1)

    # Plot BARN horizontally (corridor progress Y along horizontal axis, -X along vertical)
    # so the slalom fills a crisp widescreen canvas with zero HUD overlap!
    frames = []
    fig, ax = plt.subplots(figsize=(6.8, 4.4), facecolor=BG)
    xs_all = [s["pose"][1] for s in snaps]
    ys_all = [-s["pose"][0] for s in snaps]
    s2_all = [s["used_s2"] for s in snaps]
    nav_path = world.navigation_path[:, :2]
    xmin = min(float(np.min(world.centers[:, 1])), float(np.min(xs_all))) - 0.5
    xmax = max(float(np.max(world.centers[:, 1])), float(np.max(xs_all)), float(goal_w[1])) + 0.9
    ymin = min(float(np.min(-world.centers[:, 0])), float(np.min(ys_all))) - 0.8
    ymax = max(float(np.max(-world.centers[:, 0])), float(np.max(ys_all))) + 1.2

    for idx in idxs:
        sn = snaps[idx]
        ax.clear()
        ax.set_facecolor("#ffffff")
        for (ox, oy), rad in zip(world.centers, world.radii):
            ax.add_patch(patches.Circle((oy, -ox), rad, facecolor="#94a3b8", edgecolor=C_WALL, lw=0.7, zorder=2))
        ax.plot(nav_path[:, 1], -nav_path[:, 0], ":", color="#64748b", lw=1.2, alpha=0.65, zorder=3)
        rx, ry, ryaw = sn["pose"]
        px, py = ry, -rx
        if len(sn["pts_w"]):
            for p in sn["pts_w"][::3]:
                ax.plot([px, p[1]], [py, -p[0]], color=C_RAY, alpha=0.16, lw=0.7, zorder=3)
        _draw_trail(ax, xs_all[: idx + 1], ys_all[: idx + 1], s2_all[: idx + 1])
        ax.scatter([bw.START[1]], [-bw.START[0]], s=50, c="#10b981", edgecolor="white", lw=1.1, zorder=6)
        ax.scatter([goal_w[1]], [-goal_w[0]], s=190, marker="*", c=C_GOAL, edgecolor="#78350f", lw=0.9, zorder=7)
        poly = _rect_poly(rx, ry, ryaw, bw.BODY_LENGTH, bw.BODY_WIDTH)
        poly_rot = np.column_stack((poly[:, 1], -poly[:, 0]))
        ax.add_patch(patches.Polygon(poly_rot, closed=True, facecolor=C_ROBOT, edgecolor="white", lw=1.2, zorder=8))
        ax.arrow(px, py, 0.50 * np.sin(ryaw), -0.50 * np.cos(ryaw), head_width=0.14, head_length=0.16, fc="#38bdf8", ec="#0c4a6e", lw=0.6, zorder=9)

        mode_txt = "S2 Flow-MPPI" if sn["used_s2"] else "S1 Flow"
        mode_col = C_S2 if sn["used_s2"] else C_S1
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xlabel("Corridor Progress Y (m)", fontsize=9, color="#334155")
        ax.set_ylabel("Lateral -X (m)", fontsize=9, color="#334155")
        ax.grid(True, alpha=0.20, lw=0.6)
        ax.set_title(
            f"Official BARN Static World #{world_idx} (Hard Slalom, 2.0 m/s) — Zero-Shot CPU",
            fontsize=9.8, fontweight="bold", color="#0f172a", pad=7,
        )
        ax.text(
            0.015, 0.96,
            f"t = {sn['k']*bw.DT:4.1f} s | v = {sn['v']:4.2f} m/s | min gap = {sn['min_gap']*100:.1f} cm",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.1, fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.93), zorder=10,
        )
        ax.text(
            0.985, 0.96, mode_txt,
            transform=ax.transAxes, va="top", ha="right", fontsize=8.1, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=mode_col, edgecolor="none", alpha=0.93), zorder=10,
        )
        if idx == idxs[-1] and arrived:
            ax.text(
                0.50, 0.04, "GOAL REACHED — STRICT NO-CONTACT (0 COLLISION)",
                transform=ax.transAxes, va="bottom", ha="center", fontsize=8.3, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#059669", edgecolor="none", alpha=0.95), zorder=11,
            )
        fig.tight_layout(pad=0.5)
        frames.append(_fig_to_pil(fig, dpi=96))
    plt.close(fig)
    _save_gif(frames, out_path, fps=12, hold_end=12)


def record_jackal_dynabarn(ckpt_path: Path, barn_root: Path, world_idx: int, out_path: Path) -> None:
    """Record a challenging hard Official DynaBARN world (2.0 m/s dynamic crowd)."""
    import run_case_barn as rcb
    from barn_loader import _barn_world as bw, _dyna_world as dw

    torch.set_num_threads(1)
    world = dw.load_world(barn_root, world_idx)
    pose = dw.START.copy()
    goal_w = dw.GOAL[:2].copy()
    max_steps = int(round(dw.TIME_LIMIT / bw.DT))

    policy = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
    mppi_cfg = ScaleFreeMPPIConfig(horizon=12, dt_star=0.24, substeps=3, n_samples=64, n_iters=2)
    ctrl = FlowMPPIController(policy, mppi_config=mppi_cfg, use_system2=True, k_proposals=16, n_ode_steps=4, seed=202)
    dt_star = bw.DT / rcb._JACKAL_DRIVE_PHYS.time_scale

    actual_vel = np.zeros(2, dtype=float)
    prev_u = np.zeros(2, dtype=float)
    snaps = []
    min_gap = float("inf")
    arrived = False

    for k in range(max_steps):
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            arrived = True
            break
        pts_all, mask, entities = world.scan(pose, k, rcb._FULL_CIRCLE_HALF)
        vels_all = np.zeros_like(pts_all)
        acc_all = np.zeros(len(pts_all), dtype=float)
        tube_all = np.zeros(len(pts_all), dtype=float)
        dyn_mask = mask & (entities >= len(world.wall_names))
        if np.any(dyn_mask):
            idx_obs = entities[dyn_mask] - len(world.wall_names)
            vels_all[dyn_mask] = world.velocities[k * dw.HOLD_TICKS, idx_obs]
            acc_all[dyn_mask] = world.accel_bound[k, idx_obs]
            tube_all[dyn_mask] = world.tube_radius[k, idx_obs]
        pts_w, vels_w = pts_all[mask], vels_all[mask]
        acc_w, tube_w = acc_all[mask], tube_all[mask]
        pts_b, vels_b = rcb._world_to_body_pts_vels(pose, pts_w, vels_w) if len(pts_w) else (np.zeros((0, 2)), np.zeros((0, 2)))
        target_w = rcb._subgoal_world(world, pose)
        c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
        dg = target_w - pose[:2]
        goal_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
        nav_dense = Observation.from_physical(
            rcb._JACKAL_DRIVE_PHYS, pts_b, actual_vel, goal_b,
            obstacle_velocity=vels_b, safety_clearance=bw.CLEARANCE,
            obstacle_accel=acc_w, obstacle_tube=tube_w,
        )
        obs_dict = rcb._build_flow_obs(
            nav_dense, pts_b, vels_b, prev_u, policy.encoding,
            include_polar=policy.use_far_polar, polar_bins=policy.polar_bins, polar_max_range=policy.polar_max_range,
        )
        u, used_s2 = ctrl.act(
            obs_dict, rcb._JACKAL_DRIVE_DIMLESS, rcb._JACKAL_FP_NORM, nav_dense,
            min_linear_command=rcb._JACKAL_MIN_V, prev_u=prev_u, dt_star=dt_star,
        )
        cmd_raw = np.array([
            np.clip(u[0] * bw.FORWARD_SPEED, bw.REVERSE_SPEED, bw.FORWARD_SPEED),
            np.clip(u[1] * bw.MAX_YAW_SPEED, -bw.MAX_YAW_SPEED, bw.MAX_YAW_SPEED),
        ], dtype=float)
        lo = np.maximum([bw.REVERSE_SPEED, -bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
        hi = np.minimum([bw.FORWARD_SPEED, bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
        wire = np.clip(cmd_raw, lo, hi)
        prev_u = np.array([wire[0] / bw.FORWARD_SPEED, wire[1] / bw.MAX_YAW_SPEED], dtype=float)
        actual_vel = wire.copy()
        hres = dw.hold_result(world, k, pose, wire)
        gap_now = float(hres["gap_m"])
        min_gap = min(min_gap, gap_now)
        snaps.append({
            "k": k, "pose": pose.copy(), "pts_w": pts_w.copy(), "v": float(wire[0]),
            "gap": gap_now, "min_gap": min_gap, "used_s2": bool(used_s2),
            "obs_pos": world.positions[k * dw.HOLD_TICKS].copy(),
            "obs_vel": world.velocities[k * dw.HOLD_TICKS].copy(),
        })
        if hres["entity"] is not None:
            break
        pose = hres["pose_end"].copy()

    print(f"[GIF DynaBARN Dynamic world_{world_idx}] arrived={arrived}, steps={len(snaps)}, min_gap={min_gap:.3f}m", flush=True)
    stride = max(1, int(np.ceil(len(snaps) / 60)))
    idxs = list(range(0, len(snaps), stride))
    if idxs[-1] != len(snaps) - 1:
        idxs.append(len(snaps) - 1)

    frames = []
    fig, ax = plt.subplots(figsize=(6.8, 4.6), facecolor=BG)
    xs_all = [s["pose"][0] for s in snaps]
    ys_all = [s["pose"][1] for s in snaps]
    s2_all = [s["used_s2"] for s in snaps]

    for idx in idxs:
        sn = snaps[idx]
        ax.clear()
        ax.set_facecolor("#ffffff")
        for wc, wh in zip(world.wall_centers, world.wall_half):
            rect = patches.Rectangle((wc[0] - wh[0], wc[1] - wh[1]), 2 * wh[0], 2 * wh[1], facecolor=C_WALL, edgecolor="none", zorder=2)
            ax.add_patch(rect)
        t_start = max(0, idx - 7)
        for j in range(len(world.radii)):
            tx = [snaps[ti]["obs_pos"][j, 0] for ti in range(t_start, idx + 1)]
            ty = [snaps[ti]["obs_pos"][j, 1] for ti in range(t_start, idx + 1)]
            ax.plot(tx, ty, color=C_DYN, alpha=0.22, lw=1.5, zorder=2)
            ox, oy = sn["obs_pos"][j]
            vx, vy = sn["obs_vel"][j]
            ax.add_patch(patches.Circle((ox, oy), world.radii[j], facecolor="#fca5a5", edgecolor=C_DYN, lw=1.1, zorder=3))
            if np.hypot(vx, vy) > 0.15:
                ax.arrow(ox, oy, 0.45 * vx, 0.45 * vy, head_width=0.16, head_length=0.18, fc=C_DYN, ec=C_DYN, alpha=0.85, zorder=4)
        rx, ry, ryaw = sn["pose"]
        if len(sn["pts_w"]):
            for p in sn["pts_w"][::3]:
                ax.plot([rx, p[0]], [ry, p[1]], color=C_RAY, alpha=0.14, lw=0.7, zorder=2)
        _draw_trail(ax, xs_all[: idx + 1], ys_all[: idx + 1], s2_all[: idx + 1])
        ax.scatter([dw.START[0]], [dw.START[1]], s=50, c="#10b981", edgecolor="white", lw=1.1, zorder=6)
        ax.scatter([goal_w[0]], [goal_w[1]], s=190, marker="*", c=C_GOAL, edgecolor="#78350f", lw=0.9, zorder=7)
        poly = _rect_poly(rx, ry, ryaw, bw.BODY_LENGTH, bw.BODY_WIDTH)
        ax.add_patch(patches.Polygon(poly, closed=True, facecolor=C_ROBOT, edgecolor="white", lw=1.2, zorder=8))
        ax.arrow(rx, ry, 0.52 * np.cos(ryaw), 0.52 * np.sin(ryaw), head_width=0.15, head_length=0.17, fc="#38bdf8", ec="#0c4a6e", lw=0.6, zorder=9)

        mode_txt = "S2 Flow-MPPI" if sn["used_s2"] else "S1 Flow"
        mode_col = C_S2 if sn["used_s2"] else C_S1
        ax.set_xlim(-10.2, 12.2)
        ax.set_ylim(-6.8, 6.8)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)", fontsize=9, color="#334155")
        ax.set_ylabel("Y (m)", fontsize=9, color="#334155")
        ax.grid(True, alpha=0.20, lw=0.6)
        ax.set_title(
            f"Official DynaBARN World #{world_idx} (Hard Crowd, 2.0 m/s) — Zero-Shot CPU",
            fontsize=9.8, fontweight="bold", color="#0f172a", pad=7,
        )
        ax.text(
            0.015, 0.96,
            f"t = {sn['k']*bw.DT:4.1f} s | v = {sn['v']:4.2f} m/s | min gap = {sn['min_gap']*100:.1f} cm",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.1, fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.93), zorder=10,
        )
        ax.text(
            0.985, 0.96, mode_txt,
            transform=ax.transAxes, va="top", ha="right", fontsize=8.1, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=mode_col, edgecolor="none", alpha=0.93), zorder=10,
        )
        if idx == idxs[-1] and arrived:
            ax.text(
                0.50, 0.05, "GOAL REACHED — STRICT NO-CONTACT (0 COLLISION)",
                transform=ax.transAxes, va="bottom", ha="center", fontsize=8.3, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#059669", edgecolor="none", alpha=0.95), zorder=11,
            )
        fig.tight_layout(pad=0.5)
        frames.append(_fig_to_pil(fig, dpi=96))
    plt.close(fig)
    _save_gif(frames, out_path, fps=12, hold_end=12)


def _rollout_irsim_trace(ckpt_path: Path, length_m: float, aspect: float, seed: int, course: str):
    torch.set_num_threads(1)
    ctrl = make_irsim_controller("flow", ckpt_path, mppi_samples=64, use_system2=True)
    env = CapabilityEnv("v2", seed=4, course="open", backup_model="full", terminal_hold=0.5)
    diag_ref = 0.60 * float(np.hypot(1.0, aspect))
    hw = (max(0.41, 0.5 * diag_ref + 0.08), max(0.48, 0.5 * diag_ref + 0.14))
    v_nom = 0.80 * float(np.sqrt(length_m / 0.60))
    cap = Capability(
        length=length_m, speed=v_nom, turn=1.45, acceleration=1.35, braking=1.30,
        angular_acceleration=2.6, linear_lag=0.20, angular_lag=0.14, aspect=aspect,
    )
    snaps = []
    arrived = False
    try:
        obs, _ = env.reset(seed=seed, options={"course": course, "capability": cap, "half_width_range": hw})
        ctrl.reset()
        inner = env._episode
        sim = inner.simulator
        w_w, w_h = float(sim._world.width), float(sim._world.height)
        goal = inner.robot.goal.ravel()[:2].copy()
        start = inner.robot.state.ravel()[:2].copy()
        while True:
            nav = inner.navigation_observation()
            u, used_s2 = ctrl.act(
                obs, inner.perceived_model, inner.footprint, nav,
                min_linear_command=-1.0, prev_u=inner.previous, dt_star=inner.dt,
            )
            pose = inner.robot.state.ravel().copy()
            obs_snaps = []
            for ob in sim.obstacle_list:
                vel = ob.velocity_xy.ravel().copy() if hasattr(ob, "velocity_xy") else np.zeros(2)
                obs_snaps.append({
                    "verts": ob.vertices.T.copy(),
                    "pos": ob.state.ravel()[:2].copy(),
                    "vel": vel,
                    "static": bool(ob.static),
                })
            c, s = np.cos(pose[2]), np.sin(pose[2])
            R = np.array([[c, -s], [s, c]])
            pts_w = (nav.points * length_m) @ R.T + pose[:2] if len(nav.points) else np.zeros((0, 2))
            snaps.append({
                "pose": pose, "robot_verts": inner.robot.vertices.T.copy(),
                "obs": obs_snaps, "pts_w": pts_w, "used_s2": bool(used_s2),
                "v_phys": float(inner.drive.velocity[0] * cap.speed),
            })
            obs, _, term, trunc, info = env.step(u)
            if term or trunc:
                arrived = bool(info.get("is_success"))
                break
    finally:
        env.close()
    print(f"[GIF IR-SIM {course} L={length_m:.2f}m W/L={aspect:.2f} seed={seed}] arrived={arrived}, steps={len(snaps)}", flush=True)
    return {"length_m": length_m, "aspect": aspect, "w": w_w, "h": w_h, "start": start, "goal": goal, "arrived": arrived, "snaps": snaps}


def record_irsim_pair(ckpt_path: Path, course: str, seed_small: int, seed_large: int, header: str, out_path: Path) -> None:
    """Record side-by-side 0.25m slender vs 2.40m heavy square in IR-SIM (static or dynamic)."""
    tr_s = _rollout_irsim_trace(ckpt_path, 0.25, 0.30, seed_small, course=course)
    tr_l = _rollout_irsim_trace(ckpt_path, 2.40, 1.00, seed_large, course=course)

    n_frames = 58
    frames = []
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), facecolor=BG)
    traces = [tr_s, tr_l]
    titles = [
        "Tiny Slender: L = 0.25 m, W/L = 0.30",
        "Massive Square: L = 2.40 m, W/L = 1.00 (9.6x)",
    ]

    for fi in range(n_frames):
        frac = fi / max(1, n_frames - 1)
        for ax, tr, title in zip(axes, traces, titles):
            snaps = tr["snaps"]
            idx = min(len(snaps) - 1, int(round(frac * (len(snaps) - 1))))
            sn = snaps[idx]
            ax.clear()
            ax.set_facecolor("#ffffff")
            ax.add_patch(patches.Rectangle((0, 0), tr["w"], tr["h"], fill=False, edgecolor=C_WALL, lw=1.8, zorder=2))
            for ob in sn["obs"]:
                fc = "#cbd5e1" if ob["static"] else "#fca5a5"
                ec = C_STAT if ob["static"] else C_DYN
                ax.add_patch(patches.Polygon(ob["verts"], closed=True, facecolor=fc, edgecolor=ec, lw=1.1, zorder=3))
                if not ob["static"] and np.hypot(*ob["vel"]) > 0.05:
                    ax.arrow(
                        ob["pos"][0], ob["pos"][1],
                        0.45 * ob["vel"][0], 0.45 * ob["vel"][1],
                        head_width=0.22 * tr["length_m"], head_length=0.25 * tr["length_m"],
                        fc=C_DYN, ec=C_DYN, alpha=0.85, zorder=4,
                    )
            rx, ry, ryaw = sn["pose"]
            if len(sn["pts_w"]):
                for p in sn["pts_w"][::2]:
                    ax.plot([rx, p[0]], [ry, p[1]], color=C_RAY, alpha=0.18, lw=0.7, zorder=2)
            xs = [snaps[i]["pose"][0] for i in range(idx + 1)]
            ys = [snaps[i]["pose"][1] for i in range(idx + 1)]
            s2f = [snaps[i]["used_s2"] for i in range(idx + 1)]
            _draw_trail(ax, xs, ys, s2f)
            ax.scatter([tr["start"][0]], [tr["start"][1]], s=40, c="#10b981", edgecolor="white", lw=1.0, zorder=6)
            ax.scatter([tr["goal"][0]], [tr["goal"][1]], s=165, marker="*", c=C_GOAL, edgecolor="#78350f", lw=0.8, zorder=7)
            ax.add_patch(patches.Polygon(sn["robot_verts"], closed=True, facecolor=C_ROBOT, edgecolor="white", lw=1.1, zorder=8))
            ax.arrow(
                rx, ry, 0.62 * tr["length_m"] * np.cos(ryaw), 0.62 * tr["length_m"] * np.sin(ryaw),
                head_width=0.20 * tr["length_m"], head_length=0.22 * tr["length_m"],
                fc="#38bdf8", ec="#0c4a6e", lw=0.6, zorder=9,
            )
            ax.set_xlim(-0.04 * tr["w"], 1.04 * tr["w"])
            ax.set_ylim(-0.05 * tr["h"], 1.05 * tr["h"])
            ax.set_aspect("equal")
            ax.set_xlabel("X (m)", fontsize=8.5, color="#334155")
            ax.set_ylabel("Y (m)", fontsize=8.5, color="#334155")
            ax.grid(True, alpha=0.20, lw=0.6)
            ax.set_title(title, fontsize=9.2, fontweight="bold", color="#0f172a", pad=5)
            mode_txt = "S2 Flow-MPPI" if sn["used_s2"] else "S1 Flow"
            mode_col = C_S2 if sn["used_s2"] else C_S1
            ax.text(
                0.02, 0.96, f"t = {idx*0.1:4.1f} s | v = {sn['v_phys']:4.2f} m/s",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.8, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92), zorder=10,
            )
            ax.text(
                0.98, 0.96, mode_txt,
                transform=ax.transAxes, va="top", ha="right", fontsize=7.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=mode_col, edgecolor="none", alpha=0.92), zorder=10,
            )
            if idx == len(snaps) - 1 and tr["arrived"]:
                ax.text(
                    0.50, 0.05, "ARRIVED (0 COLLISION)",
                    transform=ax.transAxes, va="bottom", ha="center", fontsize=8.0, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.24", facecolor="#059669", edgecolor="none", alpha=0.94), zorder=11,
                )
        fig.suptitle(header, fontsize=9.8, fontweight="bold", color="#0b192c", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94], pad=0.5)
        frames.append(_fig_to_pil(fig, dpi=94))
    plt.close(fig)
    _save_gif(frames, out_path, fps=12, hold_end=12)


def record_magrobot_case(ckpt_path: Path, mode: str, seed: int, out_path: Path) -> None:
    """Record Zhou 6.0 mm magnetic microrobot static (orig100) or dynamic (10 moving obs + moving goal)."""
    torch.set_num_threads(1)
    is_dyn = (mode == "dynamic")
    if is_dyn:
        env = make_magrobot_stress_env(is_static=False, obstacle_num=10, robot_scale=1.0, dynamic_goal=True)
        base = env
        ctrl = FlowMicroController(ckpt_path, kind="flow", vel_mode="scan_diff", use_system2=True, mppi_samples=64)
    else:
        env, base = make_magrobot_schema_env()
        ctrl = FlowMicroController(ckpt_path, kind="flow", vel_mode="none", use_system2=True, mppi_samples=64)

    snaps = []
    arrived = False
    try:
        if is_dyn:
            obs, _ = env.reset(seed=seed, obstacle_num=10, dynamic_goal=True)
        else:
            obs, _ = env.reset(seed=seed)
        ctrl.reset()
        cx, cy = base.tank_center
        R_tank = float(base.tank_radius)
        L_mm, W_mm = float(base.robot_length), float(base.robot_width)
        start = np.array([base.robot.x, base.robot.y])
        steps = 0
        prev_s2 = 0
        while True:
            pts_b, _, _, _ = extract_scan(base, n_rays=48, vel_mode="none")
            c, s = np.cos(base.robot.yaw), np.sin(base.robot.yaw)
            R = np.array([[c, -s], [s, c]])
            pts_w = pts_b @ R.T + np.array([base.robot.x, base.robot.y]) if len(pts_b) else np.zeros((0, 2))
            act = ctrl.predict(obs, base)
            used_s2 = ctrl.ctrl.s2_triggers > prev_s2
            prev_s2 = ctrl.ctrl.s2_triggers
            snaps.append({
                "pose": np.array([base.robot.x, base.robot.y, base.robot.yaw]),
                "v": float(base.robot.vx),
                "goal": np.array([base.goal.x, base.goal.y]),
                "obs": [(o.x, o.y, o.radius, getattr(o, "vx", 0.0), getattr(o, "vy", 0.0)) for o in base.obstacles],
                "pts_w": pts_w,
                "used_s2": bool(used_s2),
            })
            obs, _, term, trunc, info = env.step(act)
            steps += 1
            if term or trunc or steps >= base.max_episode_steps:
                arrived = bool(info.get("is_success", False))
                break
    finally:
        env.close()

    print(f"[GIF MagRobot 6.0mm {mode} seed={seed}] arrived={arrived}, steps={len(snaps)}", flush=True)
    stride = max(1, int(np.ceil(len(snaps) / 60)))
    idxs = list(range(0, len(snaps), stride))
    if idxs[-1] != len(snaps) - 1:
        idxs.append(len(snaps) - 1)

    frames = []
    fig, ax = plt.subplots(figsize=(5.5, 5.4), facecolor=BG)
    xs_all = [s["pose"][0] for s in snaps]
    ys_all = [s["pose"][1] for s in snaps]
    s2_all = [s["used_s2"] for s in snaps]
    gx_all = [s["goal"][0] for s in snaps]
    gy_all = [s["goal"][1] for s in snaps]

    for idx in idxs:
        sn = snaps[idx]
        ax.clear()
        ax.set_facecolor("#ffffff")
        ax.add_patch(patches.Circle((cx, cy), R_tank, facecolor="#f8fafc", edgecolor=C_WALL, lw=2.2, zorder=1))
        t_start = max(0, idx - 6)
        for j in range(len(sn["obs"])):
            ox, oy, rad, vx, vy = sn["obs"][j]
            if is_dyn:
                tx = [snaps[ti]["obs"][j][0] for ti in range(t_start, idx + 1)]
                ty = [snaps[ti]["obs"][j][1] for ti in range(t_start, idx + 1)]
                ax.plot(tx, ty, color=C_DYN, alpha=0.25, lw=1.4, zorder=2)
                ax.add_patch(patches.Circle((ox, oy), rad, facecolor="#fca5a5", edgecolor=C_DYN, lw=1.1, zorder=3))
                if np.hypot(vx, vy) > 0.08:
                    ax.arrow(ox, oy, 2.2 * vx, 2.2 * vy, head_width=0.52, head_length=0.62, fc=C_DYN, ec=C_DYN, alpha=0.85, zorder=4)
            else:
                ax.add_patch(patches.Circle((ox, oy), rad, facecolor="#cbd5e1", edgecolor=C_STAT, lw=1.1, zorder=3))
        rx, ry, ryaw = sn["pose"]
        if len(sn["pts_w"]):
            for p in sn["pts_w"][::2]:
                ax.plot([rx, p[0]], [ry, p[1]], color=C_RAY, alpha=0.16, lw=0.7, zorder=2)
        if is_dyn:
            ax.plot(gx_all[: idx + 1], gy_all[: idx + 1], "--", color=C_GOAL, alpha=0.65, lw=1.6, zorder=4)
        ax.scatter([sn["goal"][0]], [sn["goal"][1]], s=210, marker="*", c=C_GOAL, edgecolor="#78350f", lw=0.9, zorder=7)
        _draw_trail(ax, xs_all[: idx + 1], ys_all[: idx + 1], s2_all[: idx + 1])
        ax.scatter([start[0]], [start[1]], s=48, c="#10b981", edgecolor="white", lw=1.1, zorder=6)
        poly = _rect_poly(rx, ry, ryaw, L_mm, W_mm)
        ax.add_patch(patches.Polygon(poly, closed=True, facecolor=C_ROBOT, edgecolor="white", lw=1.3, zorder=8))
        ax.arrow(rx, ry, 4.0 * np.cos(ryaw), 4.0 * np.sin(ryaw), head_width=0.88, head_length=1.0, fc="#38bdf8", ec="#0c4a6e", lw=0.6, zorder=9)

        ax.set_xlim(cx - R_tank - 2.0, cx + R_tank + 2.0)
        ax.set_ylim(cy - R_tank - 2.0, cy + R_tank + 2.0)
        ax.set_aspect("equal")
        ax.set_xlabel("X (mm)  [100x smaller than macro rover]", fontsize=8.8, color="#334155")
        ax.set_ylabel("Y (mm)", fontsize=8.8, color="#334155")
        ax.grid(True, alpha=0.20, lw=0.6)
        if is_dyn:
            ax.set_title(
                "Zhou 6.0 mm Microrobot: 10 Moving Obs + Moving Target\nZero-Shot & Zero God's View (2-Frame Ego Scan-Diff)",
                fontsize=9.2, fontweight="bold", color="#0f172a", pad=7,
            )
            badge = "MOVING TARGET CAPTURED — ZERO-SHOT (0 COLLISION)"
        else:
            ax.set_title(
                "Zhou 6.0 mm Microrobot: Dense Static Clutter (Schema-3 orig100)\nZero-Shot Forward-Only Magnetic Actuation (0% CR)",
                fontsize=9.2, fontweight="bold", color="#0f172a", pad=7,
            )
            badge = "GOAL REACHED — ZERO-SHOT (0 COLLISION)"
        mode_txt = "S2 Flow-MPPI" if sn["used_s2"] else "S1 Flow"
        mode_col = C_S2 if sn["used_s2"] else C_S1
        ax.text(
            0.02, 0.97, f"t = {idx*0.2:4.1f} s | v = {sn['v']:4.2f} mm/s | Fwd-Only",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.9, fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.93), zorder=10,
        )
        ax.text(
            0.98, 0.97, mode_txt,
            transform=ax.transAxes, va="top", ha="right", fontsize=7.9, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.24", facecolor=mode_col, edgecolor="none", alpha=0.93), zorder=10,
        )
        if idx == idxs[-1] and arrived:
            ax.text(
                0.50, 0.04, badge,
                transform=ax.transAxes, va="bottom", ha="center", fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#059669", edgecolor="none", alpha=0.95), zorder=11,
            )
        fig.tight_layout(pad=0.5)
        frames.append(_fig_to_pil(fig, dpi=96))
    plt.close(fig)
    _save_gif(frames, out_path, fps=12, hold_end=12)


def main():
    parser = argparse.ArgumentParser(description="Record 6 challenging static + dynamic demo GIFs")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--barn-root", type=str, default=None)
    parser.add_argument("--skip-barn", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets")
    args = parser.parse_args()

    # 1. IR-SIM Static & Dynamic (9.6x scale x 3.3x aspect side-by-side)
    record_irsim_pair(
        args.ckpt, "barn_static", 41005, 41003,
        "IR-SIM Static Clutter (barn_static) — Frozen 5.7 MB Model Across 9.6x Scale & 3.3x Aspect",
        args.out_dir / "demo_irsim_static.gif",
    )
    record_irsim_pair(
        args.ckpt, "dyna_barn_mixed", 43003, 43003,
        "IR-SIM Dynamic Clutter (dyna_barn_mixed) — Frozen 5.7 MB Model Across 9.6x Scale & 3.3x Aspect",
        args.out_dir / "demo_irsim_dynamic.gif",
    )

    # 2. Zhou 6.0 mm MagRobot Static & Dynamic
    record_magrobot_case(args.ckpt, "static", 1007, args.out_dir / "demo_magrobot_static.gif")
    record_magrobot_case(args.ckpt, "dynamic", 105, args.out_dir / "demo_magrobot_dynamic.gif")

    # 3. Official Jackal BARN Static & DynaBARN Dynamic (optional external BARN root)
    if not args.skip_barn:
        barn_root = resolve_barn_root(args.barn_root)
        if barn_root is not None and (barn_root / "worlds" / "BARN").is_dir():
            record_barn_static(args.ckpt, barn_root, 290, args.out_dir / "demo_barn_static.gif")
            record_jackal_dynabarn(args.ckpt, barn_root, 54, args.out_dir / "demo_barn_dynamic.gif")
        else:
            print("Skipping BARN/DynaBARN GIFs (pass --barn-root to generate them).", flush=True)


if __name__ == "__main__":
    main()
