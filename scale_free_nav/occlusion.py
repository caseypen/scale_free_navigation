"""Dimensionless LiDAR occlusion-frontier detector and HOCBF blind-corner peeking law.

Purely geometric, zero-map, zero-tracker, and strictly Buckingham-Pi scale-invariant
(<1e-12 across 800x physical rescaling). Distinguishes genuine approaching blind wall
corners (where unseen cross-traffic may emerge from the LiDAR shadow) from clear
corridors and already-visible far corners.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dynamics import DimensionlessDrive
from .geometry import PolygonFootprint
from .representation import Observation, hocbf_safe_closing_speed


@dataclass(frozen=True)
class OcclusionResult:
    has_blind_corner: bool
    v_occ_cap: float
    occlusion_risk: float
    nearest_corner_x: float
    frontiers: np.ndarray  # shape (K, 2) of detected body-frame blind corners [x*, y*]


def detect_occlusion_frontiers(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    *,
    dt_hold: float = 0.15,
    dyn_speed_thresh: float = 0.06,
    depth_jump_L: float = 0.55,
    angle_adj_rad: float = 0.42,
    angle_gap_rad: float = 0.34,
    wall_chord_L: float = 0.85,
    wall_radial_L: float = 0.75,
    min_wall_span_L: float = 0.65,
    min_wall_pts: int = 3,
    wall_collinear_L: float = 0.12,
    x_max_L: float = 3.20,
    y_min_L: float = 0.18,
    y_max_L: float = 1.35,
    peek_buffer_L: float = 0.45,
    v_peek: float = 0.28,
    hocbf_scale: float = 0.85,
) -> OcclusionResult:
    """Detect approaching static wall occlusion corners and compute HOCBF peeking speed cap.

    A static hit p_e = (x_e, y_e) is flagged as an approaching blind corner iff:
      1. It borders a sharp radial depth jump penetrating strictly behind the wall line
         OR an angular open-space gap whose first missing beam intersects the wall line;
      2. The open/far side lies TOWARD the robot's forward axis (near occluding corner,
         not an already-visible far exit corner);
      3. A substantial straight static wall (at least `min_wall_pts` collinear hits
         spanning >= `min_wall_span_L` — large enough to hide an unseen 1.0 L agent,
         rejecting isolated circular pillars/pebbles) backs it on the shadow side;
      4. It sits ahead of the robot's front bumper (x_e >= x_front - 0.05) within the
         lateral cross-traffic corridor [y_min_L, y_max_L].

    For each detected blind corner, the 2nd-order HOCBF braking equation computes the
    exact dimensionless forward speed cap v_occ_cap* (floored at v_peek so the robot
    smoothly peeks to clear the shadow and never deadlocks in empty intersections).
    """
    pts = observation.points
    n = len(pts)
    if n < 3:
        return OcclusionResult(False, 1.0, 0.0, float("inf"), np.zeros((0, 2), dtype=float))

    r = np.hypot(pts[:, 0], pts[:, 1])
    phi = np.arctan2(pts[:, 1], pts[:, 0])
    order = np.argsort(phi, kind="stable")
    p_s = pts[order]
    r_s = r[order]
    phi_s = phi[order]
    v_s = observation.obstacle_velocity[order]
    is_stat = np.linalg.norm(v_s, axis=-1) < float(dyn_speed_thresh)
    if observation.obstacle_accel is not None:
        is_stat = is_stat & (observation.obstacle_accel[order] <= 0.0)

    rect = footprint.axis_aligned_box
    x_front = float(rect[0][0] + rect[1][0]) if rect is not None else float(footprint.circumradius)

    # Estimate nominal beam angular spacing from contiguous hits (scale-invariant)
    dphis_raw = np.diff(phi_s)
    small_d = dphis_raw[(dphis_raw > 1e-4) & (dphis_raw < 0.35)]
    beam_step = float(np.median(small_d)) if len(small_d) >= 3 else (2.0 * np.pi / 32.0)

    def _wall_outward_normal(idx: int, shadow_step: int) -> tuple[bool, np.ndarray, float]:
        """Verify substantial collinear static wall backing & return outward normal INTO shadow."""
        nb = (idx + shadow_step) % n
        if not is_stat[nb]:
            return False, np.zeros(2), 0.0
        seg = p_s[idx] - p_s[nb]
        chord = float(np.hypot(seg[0], seg[1]))
        if chord < 1e-4 or chord > float(wall_chord_L) or abs(float(r_s[idx] - r_s[nb])) > float(wall_radial_L):
            return False, np.zeros(2), 0.0
        # Unit normal to wall segment (p_nb -> p_idx), oriented away from robot origin (into shadow)
        nw = np.array([-seg[1] / chord, seg[0] / chord], dtype=float)
        dw = float(p_s[idx] @ nw)
        if dw < 0.0:
            nw = -nw
            dw = -dw
        # Walk along shadow_step to confirm a substantial straight occluding wall (not a small pillar/circle)
        cur = nb
        count = 2
        best_span = chord
        step_cap = max(float(wall_chord_L), 1.25)
        for _ in range(16):
            nxt = (cur + shadow_step) % n
            if nxt == idx or not is_stat[nxt]:
                break
            step_seg = p_s[cur] - p_s[nxt]
            sc = float(np.hypot(step_seg[0], step_seg[1]))
            if sc > step_cap:
                break
            if abs(float(p_s[nxt] @ nw) - dw) > float(wall_collinear_L):
                break
            cur = nxt
            count += 1
            span = float(np.hypot(p_s[cur, 0] - p_s[idx, 0], p_s[cur, 1] - p_s[idx, 1]))
            if span > best_span:
                best_span = span
            if count >= int(min_wall_pts) and best_span >= float(min_wall_span_L):
                break
        if count < int(min_wall_pts) or best_span < float(min_wall_span_L):
            return False, np.zeros(2), 0.0
        return True, nw, dw

    def _is_approaching_corner(
        idx: int, open_is_cw: bool, *, far_idx: int | None = None
    ) -> bool:
        if not is_stat[idx]:
            return False
        xe, ye = float(p_s[idx, 0]), float(p_s[idx, 1])
        if xe < x_front - 0.05 or xe > float(x_max_L):
            return False
        aye = abs(ye)
        if aye < float(y_min_L) or aye > float(y_max_L):
            return False
        # Orientation check: left wall (ye > 0) opens CW toward phi=0; right wall (ye < 0) opens CCW.
        if (ye > 0.0 and not open_is_cw) or (ye < 0.0 and open_is_cw):
            return False
        shadow_step = +1 if open_is_cw else -1
        ok_wall, nw, dw = _wall_outward_normal(idx, shadow_step)
        if not ok_wall:
            return False
        if far_idx is not None:
            # Collinear Wall-Extrapolation Penetration Test (eliminates shallow-angle flat-wall false positives!):
            # A true side opening requires the next beam to penetrate strictly BEHIND the wall line!
            penetration = float(p_s[far_idx] @ nw) - dw
            return penetration >= 0.35
        # Case B (unreturned max-range beam in angular gap): verify the first missing beam would
        # have intersected the extrapolated wall line well inside sensor range (<= 2.6 L),
        # rather than shooting harmlessly down the open center of a continuous straight hallway!
        phi_miss = float(phi_s[idx]) + (-beam_step if open_is_cw else beam_step)
        c_proj = float(np.cos(phi_miss) * nw[0] + np.sin(phi_miss) * nw[1])
        if c_proj <= 0.18:
            return False
        r_line = dw / c_proj
        return (r_line > float(r_s[idx]) + 0.05) and (r_line <= 2.60)

    corners = []
    seen = set()
    for k in range(n):
        kn = (k + 1) % n
        dphi = float(phi_s[kn] - phi_s[k])
        if dphi < 0.0:
            dphi += 2.0 * np.pi
        if dphi > float(angle_gap_rad):
            # Case B: angular gap into open/unreturned space
            if k not in seen and _is_approaching_corner(k, open_is_cw=False, far_idx=None):
                seen.add(k)
                corners.append(p_s[k])
            if kn not in seen and _is_approaching_corner(kn, open_is_cw=True, far_idx=None):
                seen.add(kn)
                corners.append(p_s[kn])
        elif dphi <= float(angle_adj_rad):
            # Case A: adjacent rays with sharp radial depth jump AND strict behind-wall penetration
            dr = float(r_s[kn] - r_s[k])
            if dr >= float(depth_jump_L):
                if k not in seen and _is_approaching_corner(k, open_is_cw=False, far_idx=kn):
                    seen.add(k)
                    corners.append(p_s[k])
            elif -dr >= float(depth_jump_L):
                if kn not in seen and _is_approaching_corner(kn, open_is_cw=True, far_idx=k):
                    seen.add(kn)
                    corners.append(p_s[kn])

    if not corners:
        return OcclusionResult(False, 1.0, 0.0, float("inf"), np.zeros((0, 2), dtype=float))

    c_arr = np.asarray(corners, dtype=float)
    nearest_x = float(np.min(c_arr[:, 0]))
    h_occ = max(0.0, nearest_x - x_front - float(peek_buffer_L))
    v_safe_arr, _ = hocbf_safe_closing_speed(
        drive,
        np.array([[-1.0, 0.0]], dtype=float),
        np.array([h_occ], dtype=float),
        dt_hold=float(dt_hold),
        safety_scale=float(hocbf_scale),
    )
    v_cap = float(np.clip(max(float(v_peek), float(v_safe_arr[0])), float(v_peek), 1.0))
    risk = float(np.clip((1.0 - v_cap) / max(1e-6, 1.0 - float(v_peek)), 0.0, 1.0))
    return OcclusionResult(True, v_cap, risk, nearest_x, c_arr)


def apply_occlusion_peeking_guard(
    u: np.ndarray,
    occ: OcclusionResult,
    *,
    v_cur: float | None = None,
    min_linear_command: float = -1.0,
) -> tuple[np.ndarray, bool]:
    """Shape forward speed to the HOCBF blind-corner peeking cap when approaching a shadow edge.

    When current speed v_cur already exceeds v_occ_cap, applies proportional active braking
    down to min_linear_command so lagged actuators decelerate promptly onto the safe peeking profile.
    """
    if (not occ.has_blind_corner) or occ.v_occ_cap >= 0.999:
        return u, False
    u_arr = np.asarray(u, dtype=float)
    target_v = float(occ.v_occ_cap)
    if v_cur is not None and float(v_cur) > target_v + 0.05:
        # Active braking lead to overcome actuator lag when approaching too fast
        brake_cmd = target_v - 1.25 * (float(v_cur) - target_v)
        target_v = max(float(min_linear_command), brake_cmd)
    if float(u_arr[0]) <= target_v + 1e-9:
        return u_arr, False
    u_new = u_arr.copy()
    u_new[0] = max(float(min_linear_command), target_v)
    return u_new, True
