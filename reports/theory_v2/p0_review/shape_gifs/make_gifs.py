"""Generate publication-quality animated GIFs demonstrating zero-retraining shape
generalization under Pure System 1 (locked `shape_multi` archive) and Verified
Dual-System narrow passages (locked `shape_narrow` archive).

Zero modifications to any frozen source file or locked experiment directory.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon as MplPolygon
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "reports/theory_v2/p0_review/shape_plan"))
sys.path.insert(0, str(REPO / "reports/theory_v2/p0_review/shape_multi"))

import design as multi_design  # registers R, E, B, T, F, L into shape_common
import shape_common as sc

OUT_DIR = Path(__file__).resolve().parent
MULTI_LOCK = json.loads((REPO / "reports/theory_v2/p0_review/shape_multi/results/lock.json").read_text())
NARROW_LOCK = json.loads((REPO / "reports/theory_v2/p0_review/shape_narrow/results/lock.json").read_text())

MULTI_BODIES = {k: np.array(v.exterior.coords[:-1], dtype=float) for k, v in sc.BODIES.items()}
NARROW_BODIES = {k: np.array(v["vertices"], dtype=float) for k, v in NARROW_LOCK["bodies"].items()}

PALETTE = {
    "R": ("#0284c7", "#38bdf8"),
    "T": ("#059669", "#34d399"),
    "F": ("#7c3aed", "#a78bfa"),
    "L": ("#d97706", "#fbbf24"),
    "B": ("#2563eb", "#93c5fd"),
}


def load_multi_rec(seed: int, key: str) -> dict:
    p = REPO / f"runs/theory_v2/shape_multi/20261223_01/raw/C{seed}_{key}.json.gz"
    return json.loads(gzip.decompress(p.read_bytes()))["record"]


def load_narrow_rec(seed: int, key: str) -> dict:
    p = REPO / f"runs/theory_v2/shape_narrow/20261223_01/raw/C{seed}_{key}.json.gz"
    return json.loads(gzip.decompress(p.read_bytes()))["record"]


def transform_poly(pts: np.ndarray, st: np.ndarray) -> np.ndarray:
    c, s = float(np.cos(st[2])), float(np.sin(st[2]))
    return np.stack((pts[:, 0] * c - pts[:, 1] * s + st[0],
                     pts[:, 0] * s + pts[:, 1] * c + st[1]), axis=-1)


def fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.load()
    buf.close()
    return im


def save_gif(frames: list[Image.Image], path: Path, fps: int = 8, hold_end: int = 12) -> None:
    imgs = list(frames) + [frames[-1]] * hold_end
    # Adaptive palette quantization per frame for crisp text & low file size
    q_imgs = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    q_imgs[0].save(
        path,
        save_all=True,
        append_images=q_imgs[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    size_kb = path.stat().st_size / 1024
    print(f"Saved {path.name}: {len(frames)} unique frames (+{hold_end} hold), {q_imgs[0].size[0]}x{q_imgs[0].size[1]}, {size_kb:.0f} KB", flush=True)


def draw_multi_scene(ax, scene: dict, t_now: float, xlim=(-3.2, 3.2), ylim=(-2.2, 2.2)) -> None:
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7.5, colors="#475569")
    ax.grid(True, linestyle=":", alpha=0.35, color="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.0)

    # Goal region
    gx, gy = scene["goal"]
    ax.add_patch(Circle((gx, gy), sc.GOAL_RADIUS, facecolor="#d1fae5", edgecolor="#059669", linewidth=1.4, linestyle="--", zorder=2))
    ax.text(gx, gy, "Goal", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#065f46", zorder=3)

    # Obstacles (static gray, moving crimson with velocity arrow)
    for x0, y0, r, vx, vy in scene["disks"]:
        cx, cy = x0 + vx * t_now, y0 + vy * t_now
        is_dyn = (abs(vx) > 1e-6 or abs(vy) > 1e-6)
        if is_dyn:
            ax.add_patch(Circle((cx, cy), r, facecolor="#fca5a5", edgecolor="#b91c1c", linewidth=1.5, zorder=5))
            if xlim[0] <= cx <= xlim[1] and ylim[0] <= cy <= ylim[1]:
                ax.annotate(
                    "", xy=(cx + vx * 0.75, cy + vy * 0.75), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.6), zorder=6,
                )
        else:
            ax.add_patch(Circle((cx, cy), r, facecolor="#94a3b8", edgecolor="#334155", linewidth=1.0, zorder=4))


def draw_robot(ax, pts: np.ndarray, st: np.ndarray, edge: str, face: str, *, alpha=0.55, lw=1.6, ls="-", z=8, draw_heading=True) -> None:
    wpts = transform_poly(pts, st)
    ax.add_patch(MplPolygon(wpts, closed=True, facecolor=face, edgecolor=edge, alpha=alpha, linewidth=lw, linestyle=ls, zorder=z))
    if draw_heading:
        hx = st[0] + 0.36 * np.cos(st[2])
        hy = st[1] + 0.36 * np.sin(st[2])
        ax.plot([st[0], hx], [st[1], hy], color=edge, lw=1.5, zorder=z + 1)
        ax.plot(st[0], st[1], "o", color=edge, ms=2.6, zorder=z + 2)


def draw_lidar(ax, nav, st: np.ndarray, z=6) -> None:
    if len(nav.points) == 0:
        return
    c, s = float(np.cos(st[2])), float(np.sin(st[2]))
    wx = c * nav.points[:, 0] - s * nav.points[:, 1] + st[0]
    wy = s * nav.points[:, 0] + c * nav.points[:, 1] + st[1]
    for px, py in zip(wx[::2], wy[::2]):
        ax.plot([st[0], px], [st[1], py], color="#38bdf8", alpha=0.18, lw=0.6, zorder=z)
    ax.scatter(wx, wy, s=5, color="#0284c7", alpha=0.65, zorder=z + 1, edgecolors="none")


def draw_field_panel(ax, f2_ch: np.ndarray, cmd: np.ndarray, title: str, accent: str) -> None:
    # f2_ch shape (11, 11): row=v* in [-1,1], col=w* in [-1,1]
    ax.imshow(
        f2_ch,
        origin="lower",
        extent=(-1.0, 1.0, -1.0, 1.0),
        cmap="RdYlGn",
        vmin=-0.85,
        vmax=0.85,
        aspect="auto",
        interpolation="bilinear",
    )
    ax.axhline(0.0, color="#1e293b", lw=0.5, alpha=0.45)
    ax.axvline(0.0, color="#1e293b", lw=0.5, alpha=0.45)
    ax.scatter([cmd[1]], [cmd[0]], s=58, facecolor="#ffffff", edgecolor=accent, linewidth=2.0, zorder=5)
    ax.scatter([cmd[1]], [cmd[0]], s=14, facecolor=accent, zorder=6)
    ax.set_xlabel("Angular cmd ω*", fontsize=7.5, color="#334155", labelpad=2)
    ax.set_ylabel("Linear cmd v*", fontsize=7.5, color="#334155", labelpad=2)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=7, colors="#475569")
    ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=4)


# ---------------------------------------------------------------------------
# GIF 1: Pure System 1 ONLY — Exact T (TT) vs Bounding Box (TB) + LIVE 11x11 F2 Field
# ---------------------------------------------------------------------------
def make_gif_01() -> None:
    seed, key = 127, "b03_p_static"
    scene = MULTI_LOCK["maps"][key]
    rec = load_multi_rec(seed, key)
    st_t = np.asarray(rec["runs"]["T"]["states"], dtype=float)
    u_t = np.asarray(rec["runs"]["T"]["commands"], dtype=float)
    st_b = np.asarray(rec["runs"]["B"]["states"], dtype=float)
    u_b = np.asarray(rec["runs"]["B"]["commands"], dtype=float)
    sc_tt = rec["runs"]["T"]["scores"]["TT"]
    sc_tb = rec["runs"]["B"]["scores"]["TB"]

    n_total = max(len(st_t), len(st_b))  # 81 steps; subsample nicely for smooth ~7s animation
    frame_idxs = list(range(0, n_total, 1))

    # Precompute exact live 11x11 F2 viability fields for every frame
    fields_t, navs_t = [], []
    fields_b, navs_b = [], []
    for k in frame_idxs:
        kt = min(k, len(st_t) - 1)
        nt = sc.scan(scene, st_t[kt], kt * sc.DT)
        navs_t.append(nt)
        fields_t.append(sc.field(nt, "T").channels[2])

        kb = min(k, len(st_b) - 1)
        nb = sc.scan(scene, st_b[kb], kb * sc.DT)
        navs_b.append(nb)
        fields_b.append(sc.field(nb, "B").channels[2])

    frames = []
    fig = plt.figure(figsize=(10.4, 6.2), facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.65, 1.0], hspace=0.32, wspace=0.20, left=0.06, right=0.97, top=0.87, bottom=0.08)
    ax_tl = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    for idx_pos, k in enumerate(frame_idxs):
        for a in (ax_tl, ax_tr, ax_bl, ax_br):
            a.clear()
        fig.suptitle(
            f"Pure System 1 Zero-Retraining Generalization (Frozen C{seed}, NO MPPI) — Step {k:02d} (t*={k*sc.DT:.2f})",
            fontsize=11.5, fontweight="bold", color="#0f172a", y=0.96,
        )

        # Left: Exact T
        kt = min(k, len(st_t) - 1)
        draw_multi_scene(ax_tl, scene, kt * sc.DT, xlim=(-3.0, 3.0), ylim=(-1.75, 1.75))
        draw_lidar(ax_tl, navs_t[idx_pos], st_t[kt])
        ax_tl.plot(st_t[: kt + 1, 0], st_t[: kt + 1, 1], color="#059669", lw=2.2, zorder=7)
        draw_robot(ax_tl, MULTI_BODIES["T"], st_t[kt], "#047857", "#34d399", alpha=0.65)
        status_t = f"STRICT PASS ({sc_tt['n']} steps, clr={sc_tt['lo']:.3f}L)" if kt == len(st_t) - 1 else "Navigating..."
        ax_tl.set_title(f"Exact T Footprint → Frozen S1  [{status_t}]", fontsize=9.2, fontweight="bold", color="#065f46", pad=5)

        # Right: Bounding Box B (same real T body, B assumed)
        kb = min(k, len(st_b) - 1)
        draw_multi_scene(ax_tr, scene, kb * sc.DT, xlim=(-3.0, 3.0), ylim=(-1.75, 1.75))
        draw_lidar(ax_tr, navs_b[idx_pos], st_b[kb])
        ax_tr.plot(st_b[: kb + 1, 0], st_b[: kb + 1, 1], color="#2563eb", lw=2.0, ls="--", zorder=7)
        # Ghost assumed bounding box B + solid real T body inside
        draw_robot(ax_tr, MULTI_BODIES["B"], st_b[kb], "#2563eb", "#93c5fd", alpha=0.25, lw=1.4, ls="--", z=7, draw_heading=False)
        draw_robot(ax_tr, MULTI_BODIES["T"], st_b[kb], "#1e3a8a", "#60a5fa", alpha=0.55, z=8)
        status_b = f"TIMEOUT / STALLED at x={st_b[-1,0]:+.2f}L" if kb == len(st_b) - 1 else "Assumed B (dashed)"
        ax_tr.set_title(f"Bounding Box B → Same Frozen S1  [{status_b}]", fontsize=9.2, fontweight="bold", color="#1e40af", pad=5)

        # Bottom: Live 11x11 F2 viability field + exact frozen S1 command crosshair
        cmd_t = u_t[min(kt, len(u_t) - 1)]
        cmd_b = u_b[min(kb, len(u_b) - 1)]
        draw_field_panel(ax_bl, fields_t[idx_pos], cmd_t, f"Live 11×11 Viability Field F₂(T) | S1 u=({cmd_t[0]:+.2f},{cmd_t[1]:+.2f})", "#059669")
        draw_field_panel(ax_br, fields_b[idx_pos], cmd_b, f"Live 11×11 Viability Field F₂(B) | S1 u=({cmd_b[0]:+.2f},{cmd_b[1]:+.2f})", "#2563eb")

        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, OUT_DIR / "01_s1_pure_T_vs_B_live_field.gif", fps=10, hold_end=14)
    frames[30].save(OUT_DIR / "_preview_01.png")


# ---------------------------------------------------------------------------
# GIF 2: Pure System 1 ONLY — 2x2 Same Map (T, F, L ALL STRICT PASS vs B STALLED!)
# ---------------------------------------------------------------------------
def make_gif_02() -> None:
    seed, key = 127, "b03_p_static"
    scene = MULTI_LOCK["maps"][key]
    rec = load_multi_rec(seed, key)
    panels = [
        ("T", "T", "Rear-Bar T (Exact → Pure S1)", "#059669", "#34d399"),
        ("F", "F", "Front-Bar F (Exact → Pure S1)", "#7c3aed", "#a78bfa"),
        ("L", "L", "Asymmetric L (Exact → Pure S1)", "#d97706", "#fbbf24"),
        ("B", "T", "Bounding Box B (Assumed → Same Pure S1)", "#2563eb", "#93c5fd"),
    ]
    trajs = [np.asarray(rec["runs"][m]["states"], dtype=float) for m, *_ in panels]
    scores = [rec["runs"][m]["scores"][f"{b}{m}"] for m, b, *_ in panels]
    n_total = max(len(t) for t in trajs)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0), facecolor="#ffffff")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.06, hspace=0.28, wspace=0.14)
    ax_flat = axes.ravel()
    frames = []

    for k in range(0, n_total, 1):
        fig.suptitle(
            f"One Frozen Pure System-1 Model (C{seed}, Zero MPPI, Zero Fine-Tuning) on 3 Non-Convex Shapes vs B — Step {k:02d}",
            fontsize=11.0, fontweight="bold", color="#0f172a", y=0.955,
        )
        for ax, (m, real_b, label, edge, face), st, sc_d in zip(ax_flat, panels, trajs, scores):
            ax.clear()
            kk = min(k, len(st) - 1)
            draw_multi_scene(ax, scene, kk * sc.DT, xlim=(-3.0, 3.0), ylim=(-1.7, 1.7))
            ls = "--" if m == "B" else "-"
            ax.plot(st[: kk + 1, 0], st[: kk + 1, 1], color=edge, lw=2.2, ls=ls, zorder=7)
            if m == "B":
                draw_robot(ax, MULTI_BODIES["B"], st[kk], edge, face, alpha=0.25, lw=1.4, ls="--", z=7, draw_heading=False)
                draw_robot(ax, MULTI_BODIES["T"], st[kk], "#1e3a8a", "#60a5fa", alpha=0.55, z=8)
            else:
                draw_robot(ax, MULTI_BODIES[real_b], st[kk], edge, face, alpha=0.65, z=8)
            if kk == len(st) - 1:
                badge = f"STRICT PASS ({sc_d['n']} steps, clr={sc_d['lo']:.3f}L)" if sc_d["outcome"] == "strict" else f"TIMEOUT (stalled x={st[-1,0]:+.2f}L)"
                bcol = "#065f46" if sc_d["outcome"] == "strict" else "#1e40af"
            else:
                badge = f"t* = {kk*sc.DT:.2f}"
                bcol = "#334155"
            ax.set_title(f"{label}  |  {badge}", fontsize=8.7, fontweight="bold", color=bcol, pad=4)
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, OUT_DIR / "02_s1_pure_TFL_vs_B_same_map.gif", fps=10, hold_end=14)
    frames[55].save(OUT_DIR / "_preview_02.png")


# ---------------------------------------------------------------------------
# GIF 3: Pure System 1 ONLY — Dynamic Moving Obstacles (T & L pass vs B stalled!)
# ---------------------------------------------------------------------------
def make_gif_03() -> None:
    cases = [
        (113, "b12_p_late", "T", "Dynamic Moving Obstacle — Rear-Bar T vs B (Frozen C113, Pure S1)"),
        (113, "b04_p_late", "L", "Dynamic Moving Obstacle — Asymmetric L vs B (Frozen C113, Pure S1)"),
    ]
    loaded = []
    for seed, key, sh, title in cases:
        scene = MULTI_LOCK["maps"][key]
        rec = load_multi_rec(seed, key)
        loaded.append((scene, sh, title,
                       np.asarray(rec["runs"][sh]["states"], dtype=float), rec["runs"][sh]["scores"][f"{sh}{sh}"],
                       np.asarray(rec["runs"]["B"]["states"], dtype=float), rec["runs"]["B"]["scores"][f"{sh}B"]))

    n_total = max(max(len(x[3]), len(x[5])) for x in loaded)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), facecolor="#ffffff")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.81, bottom=0.10, wspace=0.14)
    frames = []

    for k in range(0, n_total, 1):
        fig.suptitle(
            f"Pure System 1 Dynamic Moving-Obstacle Generalization (ZERO MPPI, ZERO Retraining) — Step {k:02d} (t*={k*sc.DT:.2f})",
            fontsize=11.0, fontweight="bold", color="#0f172a", y=0.95,
        )
        for ax, (scene, sh, title, st_e, sc_e, st_b, sc_b) in zip(axes, loaded):
            ax.clear()
            draw_multi_scene(ax, scene, k * sc.DT, xlim=(-3.0, 3.0), ylim=(-2.25, 2.25))
            edge, face = PALETTE[sh]
            # Overlay B (dashed blue) and Exact (solid emerald/amber) in the SAME dynamic world clock!
            kb = min(k, len(st_b) - 1)
            ke = min(k, len(st_e) - 1)
            ax.plot(st_b[: kb + 1, 0], st_b[: kb + 1, 1], color="#2563eb", lw=1.9, ls="--", zorder=7)
            draw_robot(ax, MULTI_BODIES["B"], st_b[kb], "#2563eb", "#93c5fd", alpha=0.22, lw=1.3, ls="--", z=7, draw_heading=False)
            ax.plot(st_e[: ke + 1, 0], st_e[: ke + 1, 1], color=edge, lw=2.5, zorder=8)
            draw_robot(ax, MULTI_BODIES[sh], st_e[ke], edge, face, alpha=0.68, z=9)

            b_tag = f"{sh}B: timeout (x={st_b[-1,0]:+.2f}L)" if kb == len(st_b) - 1 else f"{sh}B (dashed): moving"
            e_tag = f"{sh}{sh}: STRICT ({sc_e['n']} steps, clr={sc_e['lo']:.3f}L)" if ke == len(st_e) - 1 else f"{sh}{sh} (solid): navigating"
            ax.set_title(title, fontsize=8.8, fontweight="bold", color="#0f172a", pad=6)
            ax.text(0.5, 0.025, f"{e_tag}   |   {b_tag}", transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color="#0f172a", zorder=15,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.95))
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, OUT_DIR / "03_s1_pure_dynamic_moving_obstacles.gif", fps=10, hold_end=14)
    frames[55].save(OUT_DIR / "_preview_03.png")


# ---------------------------------------------------------------------------
# GIF 4: Pure System 1 ONLY — 4 Shapes (R, T, F, L) ALL Passing Same Dynamic Stagger Map!
# ---------------------------------------------------------------------------
def make_gif_04() -> None:
    seed, key = 191, "b03_m_late"
    scene = MULTI_LOCK["maps"][key]
    rec = load_multi_rec(seed, key)
    shapes = [
        ("R", "Baseline Rectangle R (1.00 × 0.40 L)"),
        ("T", "Rear-Bar T (1.00 × 0.60 L)"),
        ("F", "Front-Bar F (1.00 × 0.60 L)"),
        ("L", "Asymmetric L (1.00 × 0.60 L)"),
    ]
    trajs = [np.asarray(rec["runs"][s]["states"], dtype=float) for s, _ in shapes]
    scores = [rec["runs"][s]["scores"][f"{s}{s}"] for s, _ in shapes]
    n_total = max(len(t) for t in trajs)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0), facecolor="#ffffff")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.06, hspace=0.28, wspace=0.14)
    ax_flat = axes.ravel()
    frames = []

    for k in range(0, n_total, 1):
        fig.suptitle(
            f"Single Frozen Pure System-1 Policy (C{seed}, Zero MPPI) — 4 Distinct Geometries Around Moving Obstacle (Step {k:02d})",
            fontsize=9.8, fontweight="bold", color="#0f172a", y=0.955,
        )
        for ax, (sh, label), st, sc_d in zip(ax_flat, shapes, trajs, scores):
            ax.clear()
            kk = min(k, len(st) - 1)
            edge, face = PALETTE[sh]
            draw_multi_scene(ax, scene, kk * sc.DT, xlim=(-3.0, 3.0), ylim=(-1.9, 1.9))
            ax.plot(st[: kk + 1, 0], st[: kk + 1, 1], color=edge, lw=2.3, zorder=7)
            draw_robot(ax, MULTI_BODIES[sh], st[kk], edge, face, alpha=0.68, z=8)
            badge = f"STRICT PASS ({sc_d['n']} steps, clr={sc_d['lo']:.3f}L)" if kk == len(st) - 1 else f"t* = {kk*sc.DT:.2f}"
            ax.set_title(f"{label}  |  {badge}", fontsize=8.5, fontweight="bold", color=edge if kk == len(st) - 1 else "#334155", pad=4)
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, OUT_DIR / "04_s1_pure_4shapes_dynamic_showcase.gif", fps=9, hold_end=14)
    frames[30].save(OUT_DIR / "_preview_04.png")


# ---------------------------------------------------------------------------
# GIF 5 (Bonus): Verified Dual-System on Mathematically B-Infeasible Narrow Passages
# ---------------------------------------------------------------------------
def make_gif_05() -> None:
    panels = [
        (101, "chicane_b0_p_static", "T", "A. Narrow Chicane (Rear-Bar T, B SE(2)-Infeasible)", (-2.25, 2.25), (-1.35, 1.35)),
        (113, "portal_b3_p_static", "L", "B. 70° Narrow Portal (Asymmetric L, B SE(2)-Infeasible)", (-2.05, 1.95), (-0.45, 2.65)),
    ]
    loaded = []
    for seed, key, sh, title, xlim, ylim in panels:
        scene = NARROW_LOCK["maps"][key]
        rec = load_narrow_rec(seed, key)
        r_e = rec["runs"][f"{sh}_dual"]
        r_b = rec["runs"]["B_dual"]
        r_r = rec["runs"]["R_dual"]
        loaded.append((seed, scene, sh, title, xlim, ylim,
                       np.asarray(r_e["states"], float), r_e["scores"][sh],
                       np.asarray(r_b["states"], float), r_b["scores"][sh],
                       np.asarray(r_r["states"], float), r_r["scores"][sh]))

    n_total = max(len(x[6]) for x in loaded)  # animate up to exact pass completion (~90 steps, stride 2)
    step_list = list(range(0, n_total, 2))
    if step_list[-1] != n_total - 1:
        step_list.append(n_total - 1)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), facecolor="#ffffff")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.80, bottom=0.11, wspace=0.14)
    frames = []

    for k in step_list:
        fig.suptitle(
            f"Verified Dual-System (Frozen S1 + Tier-2 + S2) on Mathematically B-Infeasible Narrow Passages — Step {k:03d}",
            fontsize=10.8, fontweight="bold", color="#0f172a", y=0.955,
        )
        for ax, (seed, scene, sh, title, xlim, ylim, st_e, sc_e, st_b, sc_b, st_r, sc_r) in zip(axes, loaded):
            ax.clear()
            ax.set_facecolor("#f8fafc")
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7.5, colors="#475569")
            ax.grid(True, linestyle=":", alpha=0.30, color="#94a3b8")
            for sp in ax.spines.values():
                sp.set_color("#cbd5e1")

            for dx, dy, dr, vx, vy in scene["disks"]:
                if xlim[0] - 0.3 <= dx <= xlim[1] + 0.3 and ylim[0] - 0.3 <= dy <= ylim[1] + 0.3:
                    ax.add_patch(Circle((dx, dy), dr, facecolor="#94a3b8", edgecolor="#475569", lw=0.6, zorder=3))
            gx, gy = scene["goal"]
            ax.add_patch(Circle((gx, gy), 0.30, facecolor="#d1fae5", edgecolor="#059669", lw=1.4, ls="--", zorder=2))
            ax.text(gx, gy, "Goal", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#065f46", zorder=4)

            # B_dual (blue dashed), R_dual (red dotted), Exact_dual (emerald solid)
            kb = min(k, len(st_b) - 1)
            kr = min(k, sc_r["n"])
            ke = min(k, len(st_e) - 1)

            ax.plot(st_b[: kb + 1, 0], st_b[: kb + 1, 1], color="#2563eb", lw=1.8, ls="--", zorder=5)
            draw_robot(ax, NARROW_BODIES["B"], st_b[kb], "#2563eb", "#93c5fd", alpha=0.18, lw=1.2, ls="--", z=5, draw_heading=False)

            ax.plot(st_r[: kr + 1, 0], st_r[: kr + 1, 1], color="#dc2626", lw=1.8, ls=":", zorder=6)
            draw_robot(ax, NARROW_BODIES[sh], st_r[kr], "#dc2626", "#f87171", alpha=0.35 if kr == sc_r["n"] else 0.25, lw=1.2, z=6, draw_heading=False)
            if kr == sc_r["n"]:
                ax.scatter([st_r[kr, 0]], [st_r[kr, 1]], marker="X", s=65, color="#b91c1c", zorder=11)

            ax.plot(st_e[: ke + 1, 0], st_e[: ke + 1, 1], color="#059669", lw=2.6, zorder=8)
            draw_robot(ax, NARROW_BODIES[sh], st_e[ke], "#047857", "#34d399", alpha=0.70, z=9)

            ax.set_title(f"{title} (C{seed})", fontsize=8.8, fontweight="bold", color="#0f172a", pad=6)
            badge = f"Exact: {sc_e['outcome']} (clr={sc_e['lo']:.3f}L, unc=0) | B: halted | R: crash@{sc_r['n']}"
            ax.text(0.5, 0.025, badge, transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92))
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, OUT_DIR / "05_dual_narrow_B_infeasible.gif", fps=9, hold_end=14)
    frames[-1].save(OUT_DIR / "_preview_05.png")


if __name__ == "__main__":
    make_gif_01()
    make_gif_02()
    make_gif_03()
    make_gif_04()
    make_gif_05()
    print("ALL 5 GIFS GENERATED SUCCESSFULLY!")
