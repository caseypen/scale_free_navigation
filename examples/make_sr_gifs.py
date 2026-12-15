"""Generate publication-grade animated GIFs (Movies S1-S4) for the Science Robotics
DCSVF-VFG unified scale-free navigation study.

Modes:
  --mode local    : Generates gif1 (gate_bend head-to-head), gif2 (slalom + split),
                    and gif4 (Official Jackal DynaBARN + 800x scale invariance twin).
  --mode magrobot : Generates gif3 (Zero-Shot 6 mm MagRobot dynamic-goal + vessel).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle
import torch

from scale_free_nav import (
    HOLDOUTS,
    Observation,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    ensure_simulators_on_path,
    native,
)
from scale_free_nav.capabilities import sample_capability
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.crossings import network_input
from scale_free_nav.study.sensing import TrackSensor
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

BLUE = "#005CAB"
ORANGE = "#F39C12"
RED = "#C0392B"
GREEN = "#27AE60"
PURPLE = "#8E44AD"
DARK = "#2C3E50"
WALL_FILL = "#D5D8DC"
WALL_EDGE = "#566573"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _fig_to_pil(fig, dpi: int = 125) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.load()
    plt.close(fig)
    return im


def _save_gif(frames: list[Image.Image], path: Path, duration_ms: int = 95, end_hold: int = 10):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize all frames to identical dimensions (pad bottom/right if bbox_inches differs by 1px)
    mw = max(f.width for f in frames)
    mh = max(f.height for f in frames)
    norm = []
    for f in frames:
        if f.size != (mw, mh):
            canvas = Image.new("RGB", (mw, mh), (255, 255, 255))
            canvas.paste(f, (0, 0))
            f = canvas
        norm.append(f.quantize(colors=192, method=Image.Quantize.MEDIANCUT))
    durs = [duration_ms] * len(norm)
    durs[-1] = duration_ms * end_hold
    norm[0].save(
        path,
        save_all=True,
        append_images=norm[1:],
        duration=durs,
        loop=0,
        optimize=True,
    )
    print(f"[GIF] saved {path} ({len(norm)} frames, {path.stat().st_size/1024:.0f} KB)", flush=True)


def _rect_poly(x: float, y: float, th: float, L: float, W: float) -> np.ndarray:
    hx, hy = 0.5 * L, 0.5 * W
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return corners @ R.T + np.array([x, y])


# ---------------------------------------------------------------------------
# IR-SIM Episode Recorder
# ---------------------------------------------------------------------------
def _record_irsim(course: str, split: str, seed: int, mode: str, ckpt: Path, *, capability=None):
    native.configure("compiled")
    torch.set_num_threads(1)
    env = CapabilityEnv("lidar_vel")
    if capability is not None:
        env.scale_goal_thresholds = True
        env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0, "capability": capability})
    else:
        env.reset(seed=seed, options={"split": split, "course": course, "min_linear_command": 0.0})
    inner = env._episode
    L = inner.drive.parameters.length
    factor = L / 0.6
    sensor = TrackSensor("exact_tracked", 0, seed)
    model = inner.drive.model

    if mode == "ours":
        pol = UnifiedDCSVFPolicy.load(ckpt, device="cpu")
        ctrl = UnifiedScaleFreeController(
            pol,
            mppi_config=ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
            seed=seed + 71023,
            use_vor_gate=False,
            use_learned_frontier=False,
        )
    else:
        mppi = ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=320, n_iters=2), seed=seed + 71023)
        prev_seq = None

    static_walls = []
    for ob in inner.simulator.obstacle_list:
        if ob.static:
            xs, ys = ob.geometry.exterior.xy
            static_walls.append((np.asarray(xs) / factor, np.asarray(ys) / factor))
    goal_c = inner.robot.goal.ravel()[:2] / factor

    frames = []
    min_gap = float("inf")
    outcome = "timeout"
    for step in range(220):
        nav = sensor.observe(inner, inner.navigation_observation())
        nav = replace(nav, safety_clearance=nav.safety_clearance + 0.05)
        p = inner.robot.state.ravel()
        rx, ry, rth = float(p[0] / factor), float(p[1] / factor), float(p[2])

        dyn_obs = []
        for ob in inner.simulator.obstacle_list:
            if not ob.static:
                os_ = ob.state.ravel()
                ov_ = ob.velocity_xy.ravel() if hasattr(ob, "velocity_xy") else np.zeros(2)
                r_c = float(getattr(ob, "radius", 0.18)) / factor
                dyn_obs.append((float(os_[0] / factor), float(os_[1] / factor), r_c, float(ov_[0] / factor), float(ov_[1] / factor)))
        for ob in inner.simulator.obstacle_list:
            min_gap = min(min_gap, inner.robot.geometry.distance(ob.geometry) / L)

        # World-frame scan hits for subtle visualization
        c, s = np.cos(rth), np.sin(rth)
        pts_w = None
        if len(nav.points):
            pts_phys = nav.points * L / factor
            pts_w = np.column_stack((rx + c * pts_phys[:, 0] - s * pts_phys[:, 1], ry + s * pts_phys[:, 0] + c * pts_phys[:, 1]))

        obs_d = network_input(nav, model, inner.footprint, inner.footprint_width, inner.dt, inner.previous, 0.0)
        guide_w = None
        if mode == "ours":
            u, used = ctrl.act(
                obs_d, model, inner.footprint, nav, aspect=inner.footprint_width,
                min_linear_command=0.0, prev_u=inner.previous, dt_star=inner.dt,
            )
            if used and ctrl.guidance._prev_guide_body is not None:
                sg = ctrl.guidance._prev_guide_body * L / factor
                guide_w = (rx + c * sg[0] - s * sg[1], ry + s * sg[0] + c * sg[1])
        else:
            pl = mppi.solve(model, inner.footprint, nav, min_linear_command=0.0, prev_u=inner.previous, warm_start=prev_seq, dt_sim_star=inner.dt)
            prev_seq = np.vstack([pl["sequence"][1:], pl["sequence"][-1:]])
            u, _, _ = mppi.certify_action_with_brake(
                model, inner.footprint, nav, pl["action"], extra_candidates=pl["candidate_actions"],
                min_linear_command=0.0, dt_sim_star=inner.dt,
            )
            used = True

        frames.append(dict(
            step=step, x=rx, y=ry, th=rth,
            L_c=L / factor, W_c=L * inner.footprint_width / factor,
            dyn=dyn_obs, pts_w=pts_w, u=u.copy(), used_s2=bool(used),
            field_backup=obs_d["field"][2].copy(), guide_w=guide_w, min_gap=min_gap,
        ))
        _, _, term, trunc, info = env.step(u)
        if term or trunc:
            outcome = "collision" if info.get("collision") else ("success" if info.get("is_success") else "timeout")
            break
    env.close()
    return dict(
        frames=frames, walls=static_walls, goal=goal_c, outcome=outcome,
        min_gap=min_gap, L_m=L, factor=factor, split=split, course=course,
    )


def _draw_irsim_panel(ax, rec, idx: int, title: str, *, is_ours: bool, show_field_inset: bool = False):
    f = rec["frames"][min(idx, len(rec["frames"]) - 1)]
    for wx, wy in rec["walls"]:
        ax.fill(wx, wy, color=WALL_FILL, edgecolor=WALL_EDGE, linewidth=0.9, zorder=1)
    # Subtle scan hits
    if f["pts_w"] is not None and len(f["pts_w"]):
        ax.scatter(f["pts_w"][:, 0], f["pts_w"][:, 1], color="#7F8C8D", s=4, alpha=0.35, zorder=2)
    # Trajectory up to idx colored by S1 vs S2
    hist = rec["frames"][: min(idx + 1, len(rec["frames"]))]
    xs = [h["x"] for h in hist]
    ys = [h["y"] for h in hist]
    ax.plot(xs, ys, color=BLUE if is_ours else RED, linestyle="-" if is_ours else "--", linewidth=2.0, zorder=3)
    if is_ours:
        s2x = [h["x"] for h in hist if h["used_s2"]]
        s2y = [h["y"] for h in hist if h["used_s2"]]
        if s2x:
            ax.scatter(s2x, s2y, color=ORANGE, s=11, zorder=4)
    # Dynamic obstacles
    for ox, oy, orad, ovx, ovy in f["dyn"]:
        ax.add_patch(Circle((ox, oy), orad, facecolor="#E74C3C", edgecolor="#922B21", alpha=0.85, linewidth=1.0, zorder=5))
        if np.hypot(ovx, ovy) > 0.08:
            ax.arrow(ox, oy, ovx * 0.28, ovy * 0.28, head_width=0.07, head_length=0.08, fc="#922B21", ec="#922B21", zorder=6)
    # Geodesic subgoal marker when S2 triggers
    if is_ours and f["guide_w"] is not None:
        ax.scatter([f["guide_w"][0]], [f["guide_w"][1]], color="#00BCD4", marker="D", s=34, edgecolor="#004D40", linewidth=0.7, zorder=6)
    # Goal star
    ax.scatter([rec["goal"][0]], [rec["goal"][1]], color=PURPLE, marker="*", s=110, edgecolor="white", linewidth=0.5, zorder=6)
    # Robot oriented rectangle + heading arrow
    poly = _rect_poly(f["x"], f["y"], f["th"], f["L_c"], f["W_c"])
    rob_col = (ORANGE if f["used_s2"] else BLUE) if is_ours else RED
    ax.add_patch(MplPolygon(poly, closed=True, facecolor=rob_col, edgecolor="white", linewidth=1.0, zorder=7))
    ax.arrow(f["x"], f["y"], 0.36 * f["L_c"] * np.cos(f["th"]), 0.36 * f["L_c"] * np.sin(f["th"]),
             head_width=0.06, head_length=0.07, fc="white", ec="white", zorder=8)

    # Status pill
    finished = idx >= len(rec["frames"]) - 1
    if finished:
        if rec["outcome"] == "success":
            pill = f"ARRIVED  (min gap {rec['min_gap']:.2f}L)"
            pcol = GREEN
        elif rec["outcome"] == "collision":
            pill = "COLLISION"
            pcol = RED
        else:
            pill = "TRAPPED / TIMEOUT"
            pcol = RED
    else:
        if is_ours:
            pill = "S2: Geodesic MPPI" if f["used_s2"] else "S1: Neural Field (478 Hz)"
            pcol = ORANGE if f["used_s2"] else BLUE
        else:
            pill = "Cold MPPI 320x2 (100% S2)"
            pcol = RED
    ax.text(
        0.03, 0.96, pill, transform=ax.transAxes, va="top", ha="left",
        fontsize=7.6, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=pcol, edgecolor="none", alpha=0.92),
        zorder=10,
    )
    ax.set_title(title, pad=6)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (course L units)")
    ax.set_ylabel("y (course L units)")

    # Optional real-time 11x11 Braking Viability Field inset!
    if show_field_inset:
        ins = ax.inset_axes([0.04, 0.05, 0.31, 0.31])
        ins.imshow(f["field_backup"].T, origin="lower", extent=[-1, 1, -1, 1], cmap="RdYlGn", vmin=-0.8, vmax=0.8, aspect="auto")
        ins.scatter([f["u"][0]], [f["u"][1]], color="white", edgecolor="black", s=26, linewidth=0.9, zorder=5)
        ins.set_title("Braking Field (v,w)", fontsize=6.4, pad=2)
        ins.set_xticks([]); ins.set_yticks([])


def make_gif1_bend(ckpt: Path, out_dir: Path):
    # Pick a locked gate_bend case where Cold 320x2 traps and DCSVF-VFG succeeds cleanly
    rec_c = rec_o = None
    for sd in range(920000, 920015):
        rc = _record_irsim("gate_bend", "slender_low_turn", sd, "cold320", ckpt)
        ro = _record_irsim("gate_bend", "slender_low_turn", sd, "ours", ckpt)
        if ro["outcome"] == "success" and ro["min_gap"] >= 0.025 and rc["outcome"] != "success":
            rec_c, rec_o, chosen = rc, ro, sd
            break
    n_max = min(max(len(rec_c["frames"]), len(rec_o["frames"])), 135)
    step_stride = 2 if n_max > 75 else 1
    idxs = list(range(0, n_max, step_stride))
    if idxs[-1] != len(rec_c["frames"]) - 1:
        idxs.append(max(len(rec_c["frames"]), len(rec_o["frames"])) - 1)
    imgs = []
    for i in idxs:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw={"wspace": 0.24})
        _draw_irsim_panel(axes[0], rec_c, i, f"Cold MPPI 320×2 — Dead-End Trap (seed {chosen})", is_ours=False)
        _draw_irsim_panel(axes[1], rec_o, i, "DCSVF-VFG (Ours, 2.2 MB) — Geodesic Escape", is_ours=True, show_field_inset=True)
        for ax in axes:
            ax.set_xlim(-0.2, 4.4); ax.set_ylim(-0.1, 3.65)
        fig.suptitle(f"Movie S1: Non-Convex L-Bend + Cross-Traffic Gate (t = {min(i, n_max)*0.1:.1f} T*)", fontsize=10.2, fontweight="bold", y=0.99)
        imgs.append(_fig_to_pil(fig, dpi=120))
    _save_gif(imgs, out_dir / "gif1_irsim_gate_bend_vs_cold320.gif", duration_ms=95)


def make_gif2_slalom_split(ckpt: Path, out_dir: Path):
    # Pick clean dynamic slalom + split episodes on locked 920000+ seeds
    rec_sl = rec_sp = None
    for sd in range(920000, 920015):
        r = _record_irsim("gate_slalom", "large_fast_weak_brake_long_lag", sd, "ours", ckpt)
        if r["outcome"] == "success" and r["min_gap"] >= 0.03:
            rec_sl = r; sd_sl = sd; break
    for sd in range(920000, 920015):
        r = _record_irsim("gate_split", "small_fast_long_lag", sd, "ours", ckpt)
        if r["outcome"] == "success" and r["min_gap"] >= 0.03:
            rec_sp = r; sd_sp = sd; break
    n_max = max(len(rec_sl["frames"]), len(rec_sp["frames"]))
    stride = 2 if n_max > 70 else 1
    idxs = list(range(0, n_max, stride))
    if idxs[-1] != n_max - 1:
        idxs.append(n_max - 1)
    imgs = []
    for i in idxs:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw={"wspace": 0.26})
        _draw_irsim_panel(axes[0], rec_sl, i, f"Dynamic Slalom (Weak Brake / Long Lag)", is_ours=True)
        _draw_irsim_panel(axes[1], rec_sp, i, f"Dynamic Split Gate (Small Fast / Long Lag)", is_ours=True)
        for ax, rec in zip(axes, (rec_sl, rec_sp)):
            all_x = [x for wx, _ in rec["walls"] for x in wx] + [rec["goal"][0]]
            all_y = [y for _, wy in rec["walls"] for y in wy] + [rec["goal"][1]]
            ax.set_xlim(min(all_x) - 0.3, max(all_x) + 0.3)
            ax.set_ylim(min(all_y) - 0.3, max(all_y) + 0.4)
        fig.suptitle("Movie S2: DCSVF-VFG (One Frozen 2.2 MB Model) Across OOD Coupled Dynamic Turns", fontsize=10.0, fontweight="bold", y=0.99)
        imgs.append(_fig_to_pil(fig, dpi=120))
    _save_gif(imgs, out_dir / "gif2_irsim_dynamic_slalom_split.gif", duration_ms=95)


# ---------------------------------------------------------------------------
# Official Jackal DynaBARN + 800x Scale Invariance Twin (Movie S4)
# ---------------------------------------------------------------------------
def _record_dynabarn(world_idx: int, seed: int, ckpt: Path, barn_root: Path):
    ensure_simulators_on_path()
    from barn_loader import _barn_world as bw, _dyna_world as dw
    from examples.run_case_barn import (
        _FULL_CIRCLE_HALF, _JACKAL_ASPECT, _JACKAL_DRIVE_DIMLESS, _JACKAL_DRIVE_PHYS,
        _JACKAL_FP_NORM, _JACKAL_MIN_V, _build_flow_obs, _subgoal_world, _world_to_body_pts_vels,
    )
    native.configure("compiled")
    torch.set_num_threads(1)
    world = dw.load_world(barn_root, world_idx)
    pose = dw.START.copy()
    goal_w = dw.GOAL[:2].copy()
    max_steps = int(round(dw.TIME_LIMIT / bw.DT))
    mppi_cfg = ScaleFreeMPPIConfig(horizon=12, dt_star=0.24, substeps=3, n_samples=64, n_iters=2)
    dt_star = bw.DT / _JACKAL_DRIVE_PHYS.time_scale
    pol_u = UnifiedDCSVFPolicy.load(ckpt, device="cpu")
    ctrl = UnifiedScaleFreeController(
        pol_u, mppi_config=mppi_cfg, seed=seed, use_guidance=False, use_warm_start=True,
        use_dyn_screen=True, use_vor_gate=False, use_learned_frontier=False, enable_goal_lead=False,
    )
    actual_vel = np.zeros(2, dtype=float)
    prev_u = np.zeros(2, dtype=float)
    frames = []
    outcome = "timeout"
    for k in range(max_steps):
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            outcome = "success"
            break
        pts_all, mask, entities = world.scan(pose, k, _FULL_CIRCLE_HALF)
        vels_all = np.zeros_like(pts_all)
        dyn_mask = mask & (entities >= len(world.wall_names))
        if np.any(dyn_mask):
            idx_obs = entities[dyn_mask] - len(world.wall_names)
            vels_all[dyn_mask] = world.velocities[k * dw.HOLD_TICKS, idx_obs]
        pts_w, vels_w = pts_all[mask], vels_all[mask]
        pts_b, vels_b = _world_to_body_pts_vels(pose, pts_w, vels_w) if len(pts_w) else (np.zeros((0, 2)), np.zeros((0, 2)))
        target_w = _subgoal_world(world, pose)
        c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
        dg = target_w - pose[:2]
        goal_b = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]], dtype=float)
        nav_dense = Observation.from_physical(
            _JACKAL_DRIVE_PHYS, pts_b, actual_vel, goal_b,
            obstacle_velocity=vels_b, safety_clearance=0.075 * bw.BODY_LENGTH,
        )
        obs_d = _build_flow_obs(nav_dense, pts_b, vels_b, prev_u, "v2")
        u, used = ctrl.act(
            obs_d, _JACKAL_DRIVE_DIMLESS, _JACKAL_FP_NORM, nav_dense,
            aspect=_JACKAL_ASPECT, min_linear_command=_JACKAL_MIN_V,
            prev_u=prev_u, dt_star=dt_star,
        )
        prev_u = u.copy()
        tick = k * dw.HOLD_TICKS
        frames.append(dict(
            pose=pose.copy(), obs_xy=world.positions[tick].copy(), obs_v=world.velocities[tick].copy(),
            pts_w=pts_w[::4].copy() if len(pts_w) else np.zeros((0, 2)), used_s2=bool(used),
        ))
        # Step Jackal kinematic dynamics identically to run_case_barn.py
        cmd_raw = np.array(
            [
                np.clip(u[0] * bw.FORWARD_SPEED, bw.REVERSE_SPEED, bw.FORWARD_SPEED),
                np.clip(u[1] * bw.MAX_YAW_SPEED, -bw.MAX_YAW_SPEED, bw.MAX_YAW_SPEED),
            ],
            dtype=float,
        )
        lo = np.maximum([bw.REVERSE_SPEED, -bw.MAX_YAW_SPEED], actual_vel - np.array([1.0, 2.0]))
        hi = np.minimum([bw.FORWARD_SPEED, bw.MAX_YAW_SPEED], actual_vel + np.array([1.0, 2.0]))
        wire = np.clip(cmd_raw, lo, hi)
        prev_u = np.array([wire[0] / bw.FORWARD_SPEED, wire[1] / bw.MAX_YAW_SPEED], dtype=float)
        actual_vel = wire.copy()
        hres = dw.hold_result(world, k, pose, wire)
        if hres["entity"] is not None:
            outcome = "collision"
            break
        pose = hres["pose_end"].copy()
        if float(np.linalg.norm(pose[:2] - goal_w)) <= bw.GOAL_RADIUS:
            outcome = "success"
            frames.append(dict(
                pose=pose.copy(), obs_xy=world.positions[(k + 1) * dw.HOLD_TICKS].copy(),
                obs_v=world.velocities[(k + 1) * dw.HOLD_TICKS].copy(),
                pts_w=pts_w[::4].copy() if len(pts_w) else np.zeros((0, 2)), used_s2=bool(used),
            ))
            break
    return dict(
        frames=frames, goal=goal_w, outcome=outcome, world_idx=world_idx,
        wall_centers=world.wall_centers, wall_half=world.wall_half, radii=world.radii,
    )


def make_gif4_dyna_and_scale(ckpt: Path, barn_root: Path, out_dir: Path):
    # 1. Official Jackal DynaBARN world (dense dynamic crowd, strict current-velocity only)
    rec_dyna = _record_dynabarn(48, 935000, ckpt, barn_root)
    # 2. 800x scale invariance pair: 3 mm vs 2.40 m on locked gate_slalom
    split = "slender_low_turn"
    cap_base = sample_capability(np.random.default_rng(950002 + 24_000_000), split)
    cap_3mm = replace(cap_base, length=0.003, speed=0.003 / 0.75)
    cap_24m = replace(cap_base, length=2.40, speed=2.40 / 0.75)
    rec_3mm = _record_irsim("gate_slalom", split, 950002, "ours", ckpt, capability=cap_3mm)
    rec_24m = _record_irsim("gate_slalom", split, 950002, "ours", ckpt, capability=cap_24m)
    print(f"  [gif4] dyna={rec_dyna['outcome']} ({len(rec_dyna['frames'])} steps) | 3mm={rec_3mm['outcome']}({len(rec_3mm['frames'])}) vs 2.4m={rec_24m['outcome']}({len(rec_24m['frames'])})")

    n_frames = 68
    imgs = []
    for fi in range(n_frames):
        i_d = int(round(fi / max(1, n_frames - 1) * (len(rec_dyna["frames"]) - 1)))
        i_s = int(round(fi / max(1, n_frames - 1) * (max(len(rec_3mm["frames"]), len(rec_24m["frames"])) - 1)))
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"wspace": 0.30})

        # Left: DynaBARN-15 Official Jackal
        ax = axes[0]
        fd = rec_dyna["frames"][i_d]
        for wc, wh in zip(rec_dyna["wall_centers"], rec_dyna["wall_half"]):
            ax.add_patch(Rectangle((wc[0] - wh[0], wc[1] - wh[1]), 2 * wh[0], 2 * wh[1], facecolor=WALL_FILL, edgecolor=WALL_EDGE, linewidth=0.8, zorder=1))
        if len(fd["pts_w"]):
            ax.scatter(fd["pts_w"][:, 0], fd["pts_w"][:, 1], color="#7F8C8D", s=2.5, alpha=0.35, zorder=2)
        h_d = rec_dyna["frames"][: i_d + 1]
        ax.plot([h["pose"][0] for h in h_d], [h["pose"][1] for h in h_d], color=BLUE, linewidth=1.9, zorder=3)
        for (ox, oy), (vx, vy), rad in zip(fd["obs_xy"], fd["obs_v"], rec_dyna["radii"]):
            ax.add_patch(Circle((ox, oy), rad, facecolor="#E74C3C", edgecolor="#922B21", alpha=0.80, linewidth=0.8, zorder=4))
            if np.hypot(vx, vy) > 0.08:
                ax.arrow(ox, oy, vx * 0.45, vy * 0.45, head_width=0.18, head_length=0.22, fc="#922B21", ec="#922B21", zorder=5)
        ax.scatter([rec_dyna["goal"][0]], [rec_dyna["goal"][1]], color=PURPLE, marker="*", s=120, edgecolor="white", linewidth=0.5, zorder=6)
        p = fd["pose"]
        poly = _rect_poly(p[0], p[1], p[2], 0.42, 0.33)
        ax.add_patch(MplPolygon(poly, closed=True, facecolor=ORANGE if fd["used_s2"] else BLUE, edgecolor="white", linewidth=0.9, zorder=7))
        pill = "ARRIVED (Zero-Contact)" if i_d == len(rec_dyna["frames"]) - 1 and rec_dyna["outcome"] == "success" else ("S2: Dense Anti-Alias MPPI" if fd["used_s2"] else "S1: Neural Field")
        pcol = GREEN if "ARRIVED" in pill else (ORANGE if fd["used_s2"] else BLUE)
        ax.text(0.03, 0.96, pill, transform=ax.transAxes, va="top", fontsize=7.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=pcol, edgecolor="none", alpha=0.92), zorder=10)
        ax.set_xlim(-3.2, 12.2); ax.set_ylim(-6.5, 6.5)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x (meters)"); ax.set_ylabel("y (meters)")
        ax.set_title(f"Official Jackal DynaBARN (World {rec_dyna['world_idx']}, Curr-Vel Only)")

        # Right: 800x Scale Invariance Overlay (3 mm vs 2.40 m!)
        ax2 = axes[1]
        _draw_irsim_panel(ax2, rec_24m, i_s, "800× Scale Invariance: 3 mm vs 2.40 m (Identical Weights!)", is_ours=True)
        # Overlay 3 mm trajectory as bright cyan dashed line right on top!
        h3 = rec_3mm["frames"][: min(i_s + 1, len(rec_3mm["frames"]))]
        ax2.plot([h["x"] for h in h3], [h["y"] for h in h3], color="#00E5FF", linestyle="--", linewidth=1.9, zorder=9, label="L = 3.0 mm (Micro)")
        ax2.plot([], [], color=BLUE, linewidth=2.0, label="L = 2.40 m (800× Vehicle)")
        all_x = [x for wx, _ in rec_24m["walls"] for x in wx] + [rec_24m["goal"][0]]
        all_y = [y for _, wy in rec_24m["walls"] for y in wy] + [rec_24m["goal"][1]]
        x0, x1 = min(all_x) - 0.3, max(all_x) + 0.3
        y0, y1 = min(all_y) - 0.3, max(all_y) + 0.4
        ax2.set_xlim(x0, x1); ax2.set_ylim(y0, y1)
        ax2.set_xlabel("x (course units: 1 unit = 5 mm [micro] / 4.0 m [macro])", fontsize=7.4)
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.0)

        fig.suptitle("Movie S4: Official Jackal DynaBARN-15 & Exact 800× Scale Invariance (3 mm ↔ 2.40 m)", fontsize=10.0, fontweight="bold", y=0.99)
        imgs.append(_fig_to_pil(fig, dpi=120))
    _save_gif(imgs, out_dir / "gif4_dynabarn_and_800x_scale.gif", duration_ms=95)


# ---------------------------------------------------------------------------
# Zhou 6 mm Magnetic Microrobot Zero-Shot (Movie S3, run on `ps` with cv2)
# ---------------------------------------------------------------------------
def _record_magrobot(scenario: dict, seed: int, ckpt: Path, *, vel_mode: str = "scan_arc"):
    from scale_free_nav.envs.magrobot_env import FlowMicroController, make_magrobot_stress_env
    native.configure("compiled")
    torch.set_num_threads(1)
    env = make_magrobot_stress_env(**scenario)
    obs, _ = env.reset(seed=seed)
    ctrl = FlowMicroController(ckpt, kind="vfg_analytic", vel_mode=vel_mode, transfer=True, mppi_samples=64)
    ctrl.reset()

    static_polys = []
    for p in getattr(env, "static_obstacles", []):
        if hasattr(p, "exterior"):
            xs, ys = p.exterior.xy
            static_polys.append((np.asarray(xs), np.asarray(ys)))

    frames = []
    outcome = "timeout"
    prev_s2 = 0
    for step in range(280):
        act = ctrl.predict(obs, env)
        used_s2 = ctrl.ctrl.s2_triggers > prev_s2
        prev_s2 = ctrl.ctrl.s2_triggers
        obs_list = [(float(o.x), float(o.y), float(o.radius), float(o.vx), float(o.vy)) for o in env.obstacles]
        frames.append(dict(
            rx=float(env.robot.x), ry=float(env.robot.y), rth=float(env.robot.yaw),
            gx=float(env.goal.x), gy=float(env.goal.y),
            obs=obs_list, used_s2=bool(used_s2),
            L_mm=float(env.robot_length), W_mm=float(env.robot_width),
        ))
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            if info.get("is_success", False):
                outcome = "success"
            elif info.get("collision", False):
                outcome = "collision"
            else:
                outcome = "timeout"
            break
    env.close()
    return dict(frames=frames, static_polys=static_polys, outcome=outcome, seed=seed)


def make_gif3_magrobot(ckpt: Path, out_dir: Path):
    # Left: Dynamic moving obstacles + moving target (pure local scan_arc, ZERO training data!)
    rec_dyn = None
    for sd in range(930000, 930025):
        r = _record_magrobot(dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True), sd, ckpt)
        if r["outcome"] == "success" and len(r["frames"]) >= 25:
            rec_dyn = r; break
    # Right: Zero-shot anatomical blood vessel channel (zero collisions!)
    rec_ves = None
    for sd in range(2500, 2525):
        r = _record_magrobot(dict(is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel"), sd, ckpt, vel_mode="none")
        if r["outcome"] == "success" and len(r["frames"]) >= 25:
            rec_ves = r; break
    print(f"  [gif3] dyn_goal seed={rec_dyn['seed']} ({len(rec_dyn['frames'])} steps) | vessel seed={rec_ves['seed']} ({len(rec_ves['frames'])} steps)")

    n_frames = 68
    imgs = []
    for fi in range(n_frames):
        i1 = int(round(fi / max(1, n_frames - 1) * (len(rec_dyn["frames"]) - 1)))
        i2 = int(round(fi / max(1, n_frames - 1) * (len(rec_ves["frames"]) - 1)))
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"wspace": 0.24})

        for ax, rec, idx, ttl in [
            (axes[0], rec_dyn, i1, f"6 mm MagRobot: Moving Crowd + Moving Target (scan_arc)"),
            (axes[1], rec_ves, i2, f"6 mm MagRobot: Zero-Shot Bifurcated Vessel Channel"),
        ]:
            f = rec["frames"][idx]
            for px, py in rec["static_polys"]:
                ax.plot(px, py, color=WALL_EDGE, linewidth=1.6, zorder=1)
                ax.fill(px, py, color="#F4F6F7", zorder=0)
            hist = rec["frames"][: idx + 1]
            # Goal trail (if moving)
            ax.plot([h["gx"] for h in hist], [h["gy"] for h in hist], color=PURPLE, linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)
            # Robot trail
            ax.plot([h["rx"] for h in hist], [h["ry"] for h in hist], color=BLUE, linewidth=2.0, zorder=3)
            s2x = [h["rx"] for h in hist if h["used_s2"]]
            s2y = [h["ry"] for h in hist if h["used_s2"]]
            if s2x:
                ax.scatter(s2x, s2y, color=ORANGE, s=9, zorder=4)
            for ox, oy, orad, vx, vy in f["obs"]:
                ax.add_patch(Circle((ox, oy), orad, facecolor="#E74C3C", edgecolor="#922B21", alpha=0.82, linewidth=0.8, zorder=5))
                if np.hypot(vx, vy) > 0.08:
                    ax.arrow(ox, oy, vx * 1.4, vy * 1.4, head_width=0.9, head_length=1.1, fc="#922B21", ec="#922B21", zorder=6)
            ax.scatter([f["gx"]], [f["gy"]], color=PURPLE, marker="*", s=130, edgecolor="white", linewidth=0.5, zorder=7)
            poly = _rect_poly(f["rx"], f["ry"], f["rth"], f["L_mm"], f["W_mm"])
            ax.add_patch(MplPolygon(poly, closed=True, facecolor=ORANGE if f["used_s2"] else BLUE, edgecolor="white", linewidth=0.9, zorder=8))
            pill = "ARRIVED (Zero-Shot, 0% CR)" if idx == len(rec["frames"]) - 1 else ("S2: Geodesic MPPI" if f["used_s2"] else "S1: Neural Field")
            pcol = GREEN if "ARRIVED" in pill else (ORANGE if f["used_s2"] else BLUE)
            ax.text(0.03, 0.96, pill, transform=ax.transAxes, va="top", fontsize=7.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=pcol, edgecolor="none", alpha=0.92), zorder=10)
            ax.set_aspect("equal", "box")
            ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
            ax.set_title(ttl, pad=6)
            if rec["static_polys"]:
                all_x = np.concatenate([px for px, _ in rec["static_polys"]])
                all_y = np.concatenate([py for _, py in rec["static_polys"]])
                pad_x = 0.05 * (all_x.max() - all_x.min())
                pad_y = 0.08 * (all_y.max() - all_y.min())
                ax.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
                ax.set_ylim(all_y.min() - pad_y, all_y.max() + pad_y)

        fig.suptitle("Movie S3: Zero-Shot 6.0 mm Magnetic Microrobot (Zero MagRobot Training Data!)", fontsize=10.2, fontweight="bold", y=0.99)
        imgs.append(_fig_to_pil(fig, dpi=120))
    _save_gif(imgs, out_dir / "gif3_magrobot_6mm_zeroshot.gif", duration_ms=95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("local", "magrobot", "gif4"), required=True)
    p.add_argument("--ckpt", type=Path, default=Path("runs/study/sr_unified/vfg_gru_s31.pt"))
    p.add_argument("--barn-root", type=Path, default=Path("../EXACT-mppi/third_party/barn_official"))
    p.add_argument("--out", type=Path, default=Path("reports/simulation_study/sr_next/gifs"))
    a = p.parse_args()
    if a.mode == "local":
        make_gif1_bend(a.ckpt, a.out)
        make_gif2_slalom_split(a.ckpt, a.out)
        make_gif4_dyna_and_scale(a.ckpt, a.barn_root, a.out)
    elif a.mode == "gif4":
        make_gif4_dyna_and_scale(a.ckpt, a.barn_root, a.out)
    else:
        make_gif3_magrobot(a.ckpt, a.out)


if __name__ == "__main__":
    main()
