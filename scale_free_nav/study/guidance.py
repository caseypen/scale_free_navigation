"""Strictly ego-centric, scale-free visibility-frontier and local geodesic guidance.

All coordinates are dimensionless in robot body lengths L and time T* = L / v_max.
Uses ONLY causal live scan points, obstacle velocities (to separate static from
dynamic hits), ego velocity/dt odometry, footprint aspect ratio, and current goal
bearing. Never reads map IDs, course names, global maps, or future obstacle states.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import numpy as np

from .. import native
from ..representation import Observation


@dataclass
class GuidanceResult:
    guide_goal: np.ndarray          # (2,) selected local subgoal in body frame (L)
    occluded: bool                  # True when direct line-of-sight to goal is blocked
    geodesic_ratio: float           # geodesic_dist / euclidean_dist (>= 1.0)
    candidates: np.ndarray          # (K, 2) candidate local subgoals in body frame (L)
    features: np.ndarray            # (K, 8) normalized candidate descriptors for learned routing
    valid_mask: np.ndarray          # (K,) bool mask of feasible candidates
    goal_vel_est: np.ndarray        # (2,) causal ego-frame target velocity estimate (V)


def _segment_clearance(pts: np.ndarray, target: np.ndarray, half_width: float) -> tuple[bool, float]:
    """Check whether straight corridor from (0,0) to target is clear of static points."""
    dist = float(np.hypot(target[0], target[1]))
    if dist < 1e-4 or len(pts) == 0:
        return True, dist
    ux, uy = target[0] / dist, target[1] / dist
    proj = pts[:, 0] * ux + pts[:, 1] * uy
    perp = np.abs(-pts[:, 0] * uy + pts[:, 1] * ux)
    # Ignore points immediately behind robot or right behind the goal itself
    lo = 0.25
    hi = max(lo + 0.05, dist - 0.30)
    in_corridor = (proj >= lo) & (proj <= hi) & (perp <= half_width)
    if np.any(in_corridor):
        return False, float(np.min(proj[in_corridor]))
    return True, dist


def _seal_static_scan(pts: np.ndarray, max_gap: float = 0.90, step: float = 0.20) -> np.ndarray:
    """Interpolate consecutive static scan hits on the same wall to close 32-ray gaps."""
    if len(pts) < 2:
        return pts
    # Order by angle so adjacent LiDAR beams are neighbors
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    order = np.argsort(ang)
    sp = pts[order]
    diffs = np.diff(sp, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    # Also check wrap-around between last and first beam
    wrap_diff = sp[0] - sp[-1]
    wrap_len = float(np.hypot(wrap_diff[0], wrap_diff[1]))
    extra = [sp]
    for i in np.flatnonzero((seg_len > step) & (seg_len <= max_gap)):
        n = int(math.ceil(seg_len[i] / step)) - 1
        if n > 0:
            t = np.linspace(0.0, 1.0, n + 2)[1:-1, None]
            extra.append(sp[i] + t * diffs[i])
    if step < wrap_len <= max_gap:
        n = int(math.ceil(wrap_len / step)) - 1
        if n > 0:
            t = np.linspace(0.0, 1.0, n + 2)[1:-1, None]
            extra.append(sp[-1] + t * wrap_diff)
    return np.vstack(extra)


class LocalGeodesicGuidance:
    """Short-window odometry-fused local occupancy grid + known-free-biased A* frontier selector."""

    def __init__(
        self,
        *,
        grid_size: int = 39,
        history_steps: int = 18,
        static_speed_thresh: float = 0.06,
        unknown_cost: float = 1.90,
        wall_halo_cost: float = 0.35,
        lookahead_L: float = 2.20,
        hysteresis_steps: int = 4,
        enable_goal_lead: bool = False,
    ):
        self.grid_size = int(grid_size)
        self.history_steps = int(history_steps)
        self.static_speed_thresh = float(static_speed_thresh)
        self.unknown_cost = float(unknown_cost)
        self.wall_halo_cost = float(wall_halo_cost)
        self.lookahead_L = float(lookahead_L)
        self.hysteresis_steps = int(hysteresis_steps)
        self.enable_goal_lead = bool(enable_goal_lead)
        self.reset()

    def reset(self) -> None:
        self._static_ring: deque[np.ndarray] = deque(maxlen=self.history_steps)
        self._prev_goal_body: np.ndarray | None = None
        self._goal_vel_ema = np.zeros(2, dtype=float)
        self._prev_guide_body: np.ndarray | None = None
        self._hold_left = 0
        self._last_nav: Observation | None = None
        self._last_params: tuple[float, float, float] | None = None
        self._last_eff_goal: np.ndarray | None = None
        self._last_all_static: np.ndarray | None = None
        self._last_result: GuidanceResult | None = None

    def _transform_body(self, pts: np.ndarray, v: float, w_rad: float, dt: float) -> np.ndarray:
        """Transform past body-frame points into the new body frame using causal ego odometry."""
        if len(pts) == 0:
            return pts
        dth = w_rad * dt
        half = 0.5 * dth
        dist = v * dt * (math.sin(half) / half if abs(half) > 1e-6 else 1.0)
        dx = dist * math.cos(half)
        dy = dist * math.sin(half)
        c, s = math.cos(dth), math.sin(dth)
        px = pts[:, 0] - dx
        py = pts[:, 1] - dy
        return np.column_stack((c * px + s * py, -s * px + c * py))

    def _transform_point(self, pt: np.ndarray, v: float, w_rad: float, dt: float) -> np.ndarray:
        return self._transform_body(pt.reshape(1, 2), v, w_rad, dt)[0]

    def observe(
        self,
        nav: Observation,
        *,
        turn_rate: float,
        aspect: float,
        dt_star: float,
    ) -> np.ndarray:
        """Cheap O(M) per-step static-ring & causal goal-velocity update (~0.04 ms).

        Returns the current effective goal (direct goal or causal moving-target lead).
        Call `query()` lazily only when System 2 triggers or candidate features are needed.
        """
        v = float(nav.velocity[0])
        w_rad = float(turn_rate) * float(nav.velocity[1])
        dt = max(float(dt_star), 1e-3)

        if self._static_ring:
            self._static_ring = deque(
                (self._transform_body(arr, v, w_rad, dt) for arr in self._static_ring),
                maxlen=self.history_steps,
            )
        if self._prev_guide_body is not None:
            self._prev_guide_body = self._transform_point(self._prev_guide_body, v, w_rad, dt)

        goal = np.asarray(nav.goal, dtype=float)
        g_dist = float(np.hypot(goal[0], goal[1]))
        if self._prev_goal_body is not None:
            pred_goal = self._transform_point(self._prev_goal_body, v, w_rad, dt)
            raw_gvel = (goal - pred_goal) / dt
            if np.hypot(raw_gvel[0], raw_gvel[1]) < 2.0:
                self._goal_vel_ema = 0.65 * self._goal_vel_ema + 0.35 * raw_gvel
            else:
                self._goal_vel_ema[:] = 0.0
        self._prev_goal_body = goal.copy()

        eff_goal = goal.copy()
        g_spd = float(np.hypot(self._goal_vel_ema[0], self._goal_vel_ema[1]))
        if self.enable_goal_lead and g_spd > 0.08 and g_dist > 0.65:
            lead_t = min(0.85, 0.45 * g_dist)
            eff_goal = goal + lead_t * self._goal_vel_ema

        pts = np.asarray(nav.points, dtype=float)
        if len(pts) > 0:
            if len(nav.obstacle_velocity) == len(pts):
                obs_spd = np.linalg.norm(nav.obstacle_velocity, axis=-1)
                static_mask = obs_spd < self.static_speed_thresh
            else:
                static_mask = np.ones(len(pts), dtype=bool)
            cur_static = pts[static_mask]
            if len(cur_static) > 0:
                r = np.hypot(cur_static[:, 0], cur_static[:, 1])
                cur_static = cur_static[r <= 7.5]
            sealed_cur = _seal_static_scan(cur_static) if len(cur_static) > 0 else np.zeros((0, 2))
            if len(sealed_cur) > 0:
                self._static_ring.append(sealed_cur)

        self._last_nav = nav
        self._last_params = (float(turn_rate), float(aspect), dt)
        self._last_eff_goal = eff_goal
        self._last_all_static = None
        self._last_result = None
        return eff_goal

    def update(
        self,
        nav: Observation,
        *,
        turn_rate: float,
        aspect: float,
        dt_star: float,
    ) -> GuidanceResult:
        """Update short-term ego occupancy and immediately compute local geodesic guidance."""
        self.observe(nav, turn_rate=turn_rate, aspect=aspect, dt_star=dt_star)
        return self.query()

    def query(self) -> GuidanceResult:
        """Compute (or return cached) local geodesic subgoal + K<=4 candidate descriptors."""
        if self._last_result is not None:
            return self._last_result
        if self._last_nav is None or self._last_params is None or self._last_eff_goal is None:
            raise RuntimeError("Call observe() before query()")

        nav = self._last_nav
        _, aspect, _ = self._last_params
        eff_goal = self._last_eff_goal
        g_dist = float(np.hypot(eff_goal[0], eff_goal[1]))
        pts = np.asarray(nav.points, dtype=float)

        all_static = (
            np.vstack(list(self._static_ring))
            if self._static_ring
            else np.zeros((0, 2), dtype=float)
        )
        if len(all_static) > 0:
            keep = (np.abs(all_static[:, 0]) <= 7.5) & (np.abs(all_static[:, 1]) <= 7.5)
            all_static = all_static[keep]

        # Fast line-of-sight check: if direct corridor to goal is clear, zero A* overhead!
        half_w = 0.5 * float(aspect) + float(nav.safety_clearance) + 0.05
        los_clear, _ = _segment_clearance(all_static, eff_goal, half_w)

        if los_clear or g_dist < 0.75:
            self._prev_guide_body = eff_goal.copy()
            self._hold_left = 0
            cands, feats, vmask = self._pack_candidates(
                [(eff_goal, g_dist, 1.0, 1.0)], eff_goal, all_static, half_w
            )
            self._last_result = GuidanceResult(
                guide_goal=eff_goal,
                occluded=False,
                geodesic_ratio=1.0,
                candidates=cands,
                features=feats,
                valid_mask=vmask,
                goal_vel_est=self._goal_vel_ema.copy(),
            )
            return self._last_result

        # 4. Occluded goal: build compact ego-centric scale-free grid and run known-free-biased A*
        G = self.grid_size
        # Place grid center halfway toward goal so both robot (0,0) and goal fit with room to detour
        span = max(4.2, min(6.5, 0.65 * g_dist + 2.2))
        res = (2.0 * span) / (G - 1)
        cx = 0.35 * eff_goal[0]
        cy = 0.35 * eff_goal[1]
        x0 = cx - span
        y0 = cy - span

        def to_ij(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ix = np.rint((xy[..., 0] - x0) / res).astype(np.int32)
            iy = np.rint((xy[..., 1] - y0) / res).astype(np.int32)
            return ix, iy

        # Mark observed FREE cells by marching current live rays from (0,0) to min(hit, 5.5L)
        free_known = np.zeros((G, G), dtype=bool)
        if len(pts) > 0:
            r_all = np.hypot(pts[:, 0], pts[:, 1])
            # March 14 samples along each beam up to 0.90 * r (strictly inside free ray)
            fracs = np.linspace(0.08, 0.90, 14)[None, :, None]
            ray_pts = pts[:, None, :] * fracs  # (M, 14, 2)
            fx, fy = to_ij(ray_pts)
            in_b = (fx >= 0) & (fx < G) & (fy >= 0) & (fy < G)
            free_known[fx[in_b], fy[in_b]] = True

        # Mark static occupied cells
        occ = np.zeros((G, G), dtype=bool)
        if len(all_static) > 0:
            ox, oy = to_ij(all_static)
            in_b = (ox >= 0) & (ox < G) & (oy >= 0) & (oy < G)
            occ[ox[in_b], oy[in_b]] = True

        # Inflate static walls by robot half-width + clearance margin (using fast binary dilation)
        r_inf_cells = max(1, int(math.ceil((0.5 * float(aspect) + float(nav.safety_clearance) + 0.02) / res)))
        inflated = occ.copy()
        for dx in range(-r_inf_cells, r_inf_cells + 1):
            for dy in range(-r_inf_cells, r_inf_cells + 1):
                if dx * dx + dy * dy > r_inf_cells * r_inf_cells + 1:
                    continue
                if dx == 0 and dy == 0:
                    continue
                src_x = slice(max(0, -dx), min(G, G - dx))
                src_y = slice(max(0, -dy), min(G, G - dy))
                dst_x = slice(max(0, dx), min(G, G + dx))
                dst_y = slice(max(0, dy), min(G, G + dy))
                inflated[dst_x, dst_y] |= occ[src_x, src_y]

        # 1-cell soft wall halo outside inflated obstacles so paths hug corridor centerlines
        halo = np.zeros((G, G), dtype=bool)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_x = slice(max(0, -dx), min(G, G - dx))
            src_y = slice(max(0, -dy), min(G, G - dy))
            dst_x = slice(max(0, dx), min(G, G + dx))
            dst_y = slice(max(0, dy), min(G, G + dy))
            halo[dst_x, dst_y] |= inflated[src_x, src_y]
        halo &= ~inflated

        # Start and goal cells
        sx = int(np.clip(round((0.0 - x0) / res), 0, G - 1))
        sy = int(np.clip(round((0.0 - y0) / res), 0, G - 1))
        gx = int(np.clip(round((eff_goal[0] - x0) / res), 0, G - 1))
        gy = int(np.clip(round((eff_goal[1] - y0) / res), 0, G - 1))
        inflated[sx, sy] = False
        # Clear immediate start cell neighbors only if start is totally walled in
        if inflated[max(0, sx - 1) : min(G, sx + 2), max(0, sy - 1) : min(G, sy + 2)].all():
            inflated[max(0, sx - 1) : min(G, sx + 2), max(0, sy - 1) : min(G, sy + 2)] = False
        inflated[gx, gy] = False

        # Traversal cost per cell: known-free = 1.0, unknown shadow = unknown_cost, wall halo += wall_halo_cost
        cell_cost = np.where(free_known, 1.0, self.unknown_cost)
        cell_cost = np.where(halo, cell_cost + self.wall_halo_cost, cell_cost)

        # Mild forward-heading continuity preference near start (discourages sharp 90deg detours into side shafts)
        if native.active():
            path_cells, geo_cost = native.astar(inflated, cell_cost, (sx, sy), (gx, gy))
        else:
            path_cells, geo_cost = self._astar(inflated, cell_cost, (sx, sy), (gx, gy))

        raw_cands: list[tuple[np.ndarray, float, float, float]] = []
        best_guide = eff_goal.copy()
        geo_ratio = 1.0

        if path_cells is not None and len(path_cells) >= 2:
            path_xy = np.array(
                [[x0 + ix * res, y0 + iy * res] for ix, iy in path_cells], dtype=float
            )
            seg_d = np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1]))
            cum_d = np.concatenate(([0.0], np.cumsum(seg_d)))
            total_geo = float(cum_d[-1])
            geo_ratio = max(1.0, total_geo / max(g_dist, 1e-4))

            # Pick the farthest visibility-verified waypoint along the geodesic path up to lookahead_L + 1.0
            chosen_idx = min(len(path_xy) - 1, max(1, int(np.searchsorted(cum_d, self.lookahead_L))))
            # Pull back to farthest visible cell along path if beyond sight, or extend if clear
            vis_idx = 1
            max_check = min(len(path_xy) - 1, int(np.searchsorted(cum_d, self.lookahead_L + 0.9)) + 1)
            for k in range(1, max_check + 1):
                ok_k, _ = _segment_clearance(all_static, path_xy[k], max(0.22, 0.45 * float(aspect) + 0.04))
                if ok_k:
                    vis_idx = k
                elif k >= 3:
                    break
            # Prefer a point at least 1.3L away along visible path (avoid too-close subgoal causing slow-down)
            if cum_d[vis_idx] >= 1.25:
                sub = path_xy[vis_idx]
            else:
                sub = path_xy[chosen_idx]
            # Extend subgoal slightly beyond visibility corner ONLY if still inside free corridor,
            # keeping magnitude >= 1.8L so MPPI maintains cruise speed!
            sub_norm = float(np.hypot(sub[0], sub[1]))
            if sub_norm > 0.25 and sub_norm < 1.8 and g_dist > 2.0:
                sub = sub * (1.8 / sub_norm)
            known_frac = float(np.mean([free_known[ix, iy] for ix, iy in path_cells[: max(2, vis_idx + 1)]]))
            best_guide = sub
            raw_cands.append((sub, total_geo, known_frac, 1.0))
        else:
            # Geodesic path completely blocked -> pick deepest open forward ray as escape frontier
            if len(pts) > 0:
                angs = np.arctan2(pts[:, 1], pts[:, 0])
                dists = np.hypot(pts[:, 0], pts[:, 1])
                fwd = np.abs(angs) < math.radians(100.0)
                if np.any(fwd):
                    f_idx = np.flatnonzero(fwd)[int(np.argmax(dists[fwd]))]
                    d_esc = min(self.lookahead_L, max(1.0, float(dists[f_idx]) - 0.5))
                    best_guide = np.array([d_esc * math.cos(angs[f_idx]), d_esc * math.sin(angs[f_idx])])
                    raw_cands.append((best_guide, g_dist + 2.0, 1.0, 0.8))

        # Add direct goal and visible left/right corridor frontiers as alternative candidates (for GRU selector!)
        raw_cands.append((eff_goal, g_dist, 0.0, 0.2))
        if len(pts) > 0:
            angs = np.arctan2(pts[:, 1], pts[:, 0])
            dists = np.hypot(pts[:, 0], pts[:, 1])
            for lo_deg, hi_deg in ((-15.0, 15.0), (20.0, 80.0), (-80.0, -20.0)):
                m = (angs >= math.radians(lo_deg)) & (angs <= math.radians(hi_deg))
                if np.any(m):
                    j = np.flatnonzero(m)[int(np.argmax(dists[m]))]
                    if dists[j] >= 1.2:
                        d_c = min(self.lookahead_L, float(dists[j]) - 0.45)
                        pt_c = np.array([d_c * math.cos(angs[j]), d_c * math.sin(angs[j])])
                        if all(np.hypot(*(pt_c - c[0])) > 0.65 for c in raw_cands):
                            rem = float(np.hypot(*(eff_goal - pt_c)))
                            raw_cands.append((pt_c, d_c + rem, 1.0, 0.9))

        # Short-horizon hysteresis to prevent rapid left/right switching when previous guide remains clear
        if self._prev_guide_body is not None and self._hold_left > 0:
            prev_tf = self._prev_guide_body
            prev_ok, _ = _segment_clearance(all_static, prev_tf, half_w * 0.85)
            prev_dist = float(np.hypot(prev_tf[0], prev_tf[1]))
            # Only switch early if previous guide became blocked or reached or new guide is much aligned
            if prev_ok and prev_dist > 0.75:
                ang_prev = math.atan2(prev_tf[1], prev_tf[0])
                ang_new = math.atan2(best_guide[1], best_guide[0])
                ang_diff = abs((ang_new - ang_prev + math.pi) % (2.0 * math.pi) - math.pi)
                if ang_diff > math.radians(55.0):
                    # Opposite homotopy side: keep previous until hysteresis expires
                    best_guide = prev_tf
                    self._hold_left -= 1
                else:
                    self._prev_guide_body = best_guide.copy()
                    self._hold_left = self.hysteresis_steps
            else:
                self._prev_guide_body = best_guide.copy()
                self._hold_left = self.hysteresis_steps
        else:
            self._prev_guide_body = best_guide.copy()
            self._hold_left = self.hysteresis_steps

        cands, feats, vmask = self._pack_candidates(raw_cands[:4], eff_goal, all_static, half_w)
        self._last_result = GuidanceResult(
            guide_goal=best_guide,
            occluded=True,
            geodesic_ratio=geo_ratio,
            candidates=cands,
            features=feats,
            valid_mask=vmask,
            goal_vel_est=self._goal_vel_ema.copy(),
        )
        return self._last_result

    def _pack_candidates(
        self,
        items: list[tuple[np.ndarray, float, float, float]],
        goal: np.ndarray,
        static_pts: np.ndarray,
        half_w: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = 4
        cands = np.zeros((K, 2), dtype=float)
        feats = np.zeros((K, 8), dtype=np.float32)
        vmask = np.zeros(K, dtype=bool)
        for idx, (pt, plen, kfrac, clr_hint) in enumerate(items[:K]):
            cands[idx] = pt
            vmask[idx] = True
            ang = math.atan2(pt[1], pt[0])
            end_gdist = float(np.hypot(goal[0] - pt[0], goal[1] - pt[1]))
            if len(static_pts) > 0:
                min_d = float(np.min(np.hypot(static_pts[:, 0] - pt[0], static_pts[:, 1] - pt[1])))
            else:
                min_d = 3.0
            feats[idx] = np.array(
                [
                    np.clip(pt[0] / 6.0, -1.5, 1.5),
                    np.clip(pt[1] / 6.0, -1.5, 1.5),
                    math.cos(ang),
                    math.sin(ang),
                    np.clip(plen / 8.0, 0.0, 2.5),
                    np.clip(min(min_d, 2.0) / 2.0, 0.0, 1.0),
                    np.clip(end_gdist / 8.0, 0.0, 2.0),
                    float(kfrac),
                ],
                dtype=np.float32,
            )
        return cands, feats, vmask

    @staticmethod
    def _astar(
        blocked: np.ndarray,
        cell_cost: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> tuple[list[tuple[int, int]] | None, float]:
        G = blocked.shape[0]
        sx, sy = start
        gx, gy = goal
        if (sx, sy) == (gx, gy):
            return [start], 0.0
        g_score = np.full((G, G), np.inf, dtype=np.float64)
        g_score[sx, sy] = 0.0
        parent_x = np.full((G, G), -1, dtype=np.int16)
        parent_y = np.full((G, G), -1, dtype=np.int16)
        closed = np.zeros((G, G), dtype=bool)

        h0 = math.hypot(gx - sx, gy - sy)
        heap: list[tuple[float, int, int]] = [(h0, sx, sy)]
        sq2 = math.sqrt(2.0)
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, sq2), (-1, 1, sq2),
            (1, -1, sq2), (1, 1, sq2),
        )
        best_node = (sx, sy)
        best_h = h0

        while heap:
            _, x, y = heapq.heappop(heap)
            if closed[x, y]:
                continue
            closed[x, y] = True
            if x == gx and y == gy:
                best_node = (x, y)
                break
            hx = math.hypot(gx - x, gy - y)
            if hx < best_h:
                best_h = hx
                best_node = (x, y)
            cur_g = g_score[x, y]
            for dx, dy, step_len in neighbors:
                nx, ny = x + dx, y + dy
                if 0 <= nx < G and 0 <= ny < G and not closed[nx, ny] and not blocked[nx, ny]:
                    ng = cur_g + step_len * float(cell_cost[nx, ny])
                    if ng < g_score[nx, ny]:
                        g_score[nx, ny] = ng
                        parent_x[nx, ny] = x
                        parent_y[nx, ny] = y
                        heapq.heappush(heap, (ng + math.hypot(gx - nx, gy - ny), nx, ny))

        ex, ey = best_node
        if (ex, ey) == (sx, sy):
            return None, float("inf")
        path = []
        cx, cy = ex, ey
        while cx != -1:
            path.append((cx, cy))
            px, py = int(parent_x[cx, cy]), int(parent_y[cx, cy])
            cx, cy = px, py
        path.reverse()
        return path, float(g_score[ex, ey])
