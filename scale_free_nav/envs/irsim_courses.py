"""Constrained IR-SIM courses in reference units (robot length 0.6 m)."""

from collections import deque
from dataclasses import dataclass

import numpy as np


STRESS_COURSES = ("right_angle", "braking_turn")
MOTION_COURSES = ("crossing", "fast_cut_in", "diagonal_pass")
DYNABARN_COURSES = ("barn_static", "dyna_barn", "dyna_barn_mixed")
COURSES = ("open", *STRESS_COURSES, *MOTION_COURSES, *DYNABARN_COURSES)


@dataclass(frozen=True)
class Course:
    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    obstacles: list[dict]
    yaw_jitter: float
    lateral_jitter: float
    episode_time: float
    initial_speed: float
    corner: tuple[float, float] | None = None


def _wall(x_min, x_max, y_min, y_max, direction, factor):
    y_min, y_max = sorted((2.5 + direction * y_min, 2.5 + direction * y_max))
    vertices = np.array([
        [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max],
    ])
    center = (vertices[0] + vertices[2]) / 2
    return {
        "shape": {"name": "polygon", "vertices": ((vertices - center) * factor).tolist()},
        "state": (center * factor).tolist() + [0.0],
        "static": True,
    }


def make_course(name, rng, factor, speed, *, half_width_range=(0.39, 0.46)):
    if name in TURN_CASES:
        return _turn_case(name, rng, factor, speed)
    if name in CUT_IN_CASES:
        return _gate_case(name, rng, factor, speed)
    if name in OCCLUSION_CASES:
        return _occlusion_case(name, rng, factor, speed)
    if name == "open":
        return Course(
            (1.0, 2.5, 0.0), (5.0, 2.5, 0.0),
            [{
                "shape": {"name": "circle", "radius": 0.37 * factor},
                "state": [(3.05 + rng.uniform(-0.18, 0.18)) * factor,
                          (2.5 + rng.uniform(-0.30, 0.30)) * factor, 0.0],
                "static": True,
            }],
            0.6, 0.8, 12.0, 0.0,
        )
    if name == "crossing":
        return _crossing(rng, factor, speed)
    if name in MOTION_COURSES[1:]:
        return _challenging_crossing(name, rng, factor, speed)
    if name == "barn_static":
        return _barn_static(rng, factor)
    if name == "dyna_barn":
        return _dyna_barn(rng, factor, speed, mixed=False)
    if name == "dyna_barn_mixed":
        return _dyna_barn(rng, factor, speed, mixed=True)
    if name not in COURSES:
        raise ValueError(f"Unknown capability course: {name}")
    direction = int(rng.choice((-1, 1)))
    braking = name == "braking_turn"
    corner_x = rng.uniform(2.0, 2.15) if braking else rng.uniform(3.05, 3.35)
    half_width = rng.uniform(*half_width_range)
    goal_y = 1.72
    far_y = goal_y + 0.6
    obstacles = [
        _wall(0.0, corner_x + half_width + 0.4, -half_width - 0.4, -half_width, direction, factor),
        _wall(corner_x + half_width, corner_x + half_width + 0.4, -half_width,
              far_y, direction, factor),
        _wall(0.0, corner_x - half_width, half_width, far_y, direction, factor),
        _wall(0.0, 0.35, -half_width, half_width, direction, factor),
        _wall(corner_x - half_width, corner_x + half_width + 0.4, far_y,
              far_y + 0.4, direction, factor),
    ]
    return Course(
        (1.0, 2.5, 0.0), (corner_x, 2.5 + direction * goal_y, direction * np.pi / 2),
        obstacles, 0.10, 0.10, 20.0, rng.uniform(0.80, 0.95) if braking else 0.0,
        (corner_x * factor, 2.5 * factor),
    )


def _crossing(rng, factor, speed):
    direction = int(rng.choice((-1, 1)))
    x = rng.uniform(2.02, 2.32)
    half_width, half_gap = 0.40, 0.34
    obstacles = [
        _wall(x_min, x_max, y_min, y_max, 1, factor)
        for x_min, x_max in ((0.0, x - half_gap), (x + half_gap, 5.55))
        for y_min, y_max in ((-half_width - 0.4, -half_width), (half_width, half_width + 0.4))
    ]
    mover_speed = rng.uniform(0.45, 0.58) * speed
    obstacles.append({
        "shape": {"name": "circle", "radius": 0.23 * factor},
        "kinematics": {"name": "omni"},
        "behavior": {"name": "dash"},
        "state": [x * factor, (2.5 - direction * rng.uniform(0.62, 0.88)) * factor, 0.0],
        "goal": [x * factor, (2.5 + direction * 1.65) * factor, 0.0],
        "vel_min": [0.0, -mover_speed],
        "vel_max": [0.0, mover_speed],
        "static": False,
    })
    return Course((1.0, 2.5, 0.0), (5.0, 2.5, 0.0), obstacles, 0.08, 0.07, 20.0, 0.82)


def _challenging_crossing(name, rng, factor, speed):
    direction = int(rng.choice((-1, 1)))
    diagonal = name == "diagonal_pass"
    if diagonal:
        start_x = rng.uniform(3.28, 3.47)
        goal_x = 2.18
        entrance = (1.86, 3.78)
        half_width, radius = 0.365, 0.20
        v_y = rng.uniform(0.46, 0.58) * speed
        v_x = 0.30 * speed
        start_y = rng.uniform(0.60, 0.72)
        initial_speed = 0.62
    else:
        start_x = goal_x = rng.uniform(1.96, 2.18)
        entrance = (start_x - 0.32, start_x + 0.32)
        half_width, radius = 0.39, 0.22
        v_y = rng.uniform(0.86, 1.04) * speed
        v_x = 0.0
        start_y = rng.uniform(0.86, 1.09)
        initial_speed = 0.89
    obstacles = [
        _wall(x_min, x_max, y_min, y_max, 1, factor)
        for x_min, x_max in ((0.0, entrance[0]), (entrance[1], 5.55))
        for y_min, y_max in ((-half_width - 0.4, -half_width), (half_width, half_width + 0.4))
    ]
    obstacles.append({
        "shape": {"name": "circle", "radius": radius * factor},
        "kinematics": {"name": "omni"},
        "behavior": {"name": "dash"},
        "state": [start_x * factor, (2.5 - direction * start_y) * factor, 0.0],
        "goal": [goal_x * factor, (2.5 + direction * 1.65) * factor, 0.0],
        "vel_min": [-v_x, -v_y],
        "vel_max": [v_x, v_y],
        "static": False,
    })
    return Course((1.0, 2.5, 0.0), (5.0, 2.5, 0.0), obstacles, 0.05, 0.05, 20.0, initial_speed)


def _perimeter_walls(factor, width=7.0, height=5.0, thickness=0.25):
    """Four outer boundary walls enclosing a bounded [0, width] x [0, height] arena."""
    specs = [
        (width / 2, thickness / 2, width, thickness),
        (width / 2, height - thickness / 2, width, thickness),
        (thickness / 2, height / 2, thickness, height),
        (width - thickness / 2, height / 2, thickness, height),
    ]
    walls = []
    for cx, cy, wx, wy in specs:
        hx, hy = wx / 2 * factor, wy / 2 * factor
        walls.append({
            "shape": {"name": "polygon", "vertices": [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]},
            "state": [cx * factor, cy * factor, 0.0],
            "static": True,
        })
    return walls


def _sample_start_goal(rng, min_dist=3.2, max_dist=5.2):
    for _ in range(80):
        sx, sy = rng.uniform(0.95, 6.05), rng.uniform(0.90, 4.10)
        gx, gy = rng.uniform(0.95, 6.05), rng.uniform(0.90, 4.10)
        d = float(np.hypot(gx - sx, gy - sy))
        if min_dist <= d <= max_dist:
            yaw = float(rng.uniform(-np.pi, np.pi))
            return (sx, sy, yaw), (gx, gy, 0.0)
    return (1.2, 2.5, float(rng.uniform(-np.pi, np.pi))), (5.8, 2.5, 0.0)


def _grid_connected(start_xy, goal_xy, circles, *, width=7.0, height=5.0, res=0.25, inflate=0.36):
    """Fast BFS connectivity check on an inflated 2D occupancy grid."""
    nx, ny = int(width / res), int(height / res)
    xs = (np.arange(nx) + 0.5) * res
    ys = (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    blocked = np.zeros((nx, ny), dtype=bool)
    blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True
    for cx, cy, r in circles:
        blocked |= (gx - cx) ** 2 + (gy - cy) ** 2 <= (r + inflate) ** 2
    si = (int(np.clip(start_xy[0] / res, 1, nx - 2)), int(np.clip(start_xy[1] / res, 1, ny - 2)))
    gi = (int(np.clip(goal_xy[0] / res, 1, nx - 2)), int(np.clip(goal_xy[1] / res, 1, ny - 2)))
    if blocked[si] or blocked[gi]:
        return False
    seen = np.zeros((nx, ny), dtype=bool)
    seen[si] = True
    q = deque([si])
    while q:
        ix, iy = q.popleft()
        if (ix, iy) == gi:
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jy = ix + dx, iy + dy
            if 0 <= jx < nx and 0 <= jy < ny and not seen[jx, jy] and not blocked[jx, jy]:
                seen[jx, jy] = True
                q.append((jx, jy))
    return False


def _sample_static_clutter(rng, start_xy, goal_xy, factor, n_range=(4, 10)):
    """Sample BARN-style random static circles/boxes guaranteed navigable by BFS."""
    target_n = int(rng.integers(n_range[0], n_range[1] + 1))
    min_gap = float(rng.uniform(0.45, 0.85))
    circles = []  # (cx, cy, bounding_radius) for fast clearance & BFS
    obstacles = []
    for _ in range(target_n * 18):
        if len(obstacles) >= target_n:
            break
        is_box = bool(rng.random() < 0.35)
        if is_box:
            wx = float(rng.uniform(0.32, 0.88))
            wy = float(rng.uniform(0.26, 0.62))
            rad = float(0.5 * np.hypot(wx, wy))
            theta = float(rng.uniform(-np.pi, np.pi))
        else:
            rad = float(rng.uniform(0.16, 0.36))
        cx = float(rng.uniform(0.75 + rad, 6.25 - rad))
        cy = float(rng.uniform(0.75 + rad, 4.25 - rad))
        if np.hypot(cx - start_xy[0], cy - start_xy[1]) < rad + 0.72:
            continue
        if np.hypot(cx - goal_xy[0], cy - goal_xy[1]) < rad + 0.68:
            continue
        if any(np.hypot(cx - ox, cy - oy) < rad + orad + min_gap for ox, oy, orad in circles):
            continue
        trial = [*circles, (cx, cy, rad)]
        if not _grid_connected(start_xy, goal_xy, trial):
            continue
        circles.append((cx, cy, rad))
        if is_box:
            hx, hy = wx / 2 * factor, wy / 2 * factor
            obstacles.append({
                "shape": {"name": "polygon", "vertices": [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]},
                "state": [cx * factor, cy * factor, theta],
                "static": True,
            })
        else:
            obstacles.append({
                "shape": {"name": "circle", "radius": rad * factor},
                "state": [cx * factor, cy * factor, 0.0],
                "static": True,
            })
    return obstacles, circles


def _barn_static(rng, factor):
    """Dimensionless BARN-style static clutter with random 360-deg start/goal."""
    start, goal = _sample_start_goal(rng)
    obstacles = _perimeter_walls(factor) if rng.random() < 0.55 else []
    static_obs, _ = _sample_static_clutter(rng, start[:2], goal[:2], factor, n_range=(4, 10))
    obstacles.extend(static_obs)
    return Course(start, goal, obstacles, 0.0, 0.0, 26.0, 0.0)


def _dyna_barn(rng, factor, speed, *, mixed=False):
    """Dimensionless Dyna-BARN multi-agent dynamic arena (optionally with static clutter)."""
    start, goal = _sample_start_goal(rng, min_dist=3.3, max_dist=5.0)
    obstacles = _perimeter_walls(factor) if rng.random() < (0.60 if mixed else 0.40) else []
    static_circles = []
    if mixed:
        static_obs, static_circles = _sample_static_clutter(
            rng, start[:2], goal[:2], factor, n_range=(2, 5)
        )
        obstacles.extend(static_obs)
    n_movers = int(rng.integers(2, 6) if mixed else rng.integers(3, 10))
    mid_x = 0.5 * (start[0] + goal[0])
    mid_y = 0.5 * (start[1] + goal[1])
    placed_movers = []
    for _ in range(n_movers * 15):
        if len(placed_movers) >= n_movers:
            break
        rad = float(rng.uniform(0.14, 0.27))
        # Aim mover along a line passing near the robot's path from a random angle
        angle = float(rng.uniform(-np.pi, np.pi))
        anchor_x = float(np.clip(mid_x + rng.uniform(-1.6, 1.6), 1.0, 6.0))
        anchor_y = float(np.clip(mid_y + rng.uniform(-1.3, 1.3), 0.9, 4.1))
        span_back = float(rng.uniform(1.1, 2.3))
        span_fwd = float(rng.uniform(1.8, 3.0))
        mx = float(np.clip(anchor_x - span_back * np.cos(angle), 0.65, 6.35))
        my = float(np.clip(anchor_y - span_back * np.sin(angle), 0.65, 4.35))
        mgx = float(np.clip(anchor_x + span_fwd * np.cos(angle), 0.55, 6.45))
        mgy = float(np.clip(anchor_y + span_fwd * np.sin(angle), 0.55, 4.45))
        if np.hypot(mx - start[0], my - start[1]) < rad + 0.95:
            continue
        if np.hypot(mgx - mx, mgy - my) < 1.5:
            continue
        if any(np.hypot(mx - ox, my - oy) < rad + orad + 0.25 for ox, oy, orad in static_circles):
            continue
        if any(np.hypot(mx - ox, my - oy) < rad + orad + 0.35 for ox, oy, orad in placed_movers):
            continue
        placed_movers.append((mx, my, rad))
        mv = float(rng.uniform(0.18, 0.78)) * speed
        obstacles.append({
            "shape": {"name": "circle", "radius": rad * factor},
            "kinematics": {"name": "omni"},
            "behavior": {"name": "dash"},
            "state": [mx * factor, my * factor, 0.0],
            "goal": [mgx * factor, mgy * factor, 0.0],
            "vel_min": [-mv, -mv],
            "vel_max": [mv, mv],
            "static": False,
        })
    init_v = float(rng.uniform(0.0, 0.5)) if rng.random() < 0.35 else 0.0
    return Course(start, goal, obstacles, 0.0, 0.0, 26.0, init_v)


# Extra evaluation only. Never added to the default eight-course benchmark.
CUT_IN_CASES = ("gate_empty", "gate_early", "gate_sync", "gate_late",
                "gate_double", "gate_sprint", "gate_short")


def _gate_case(name, rng, factor, speed):
    """Held-out IR-SIM intersections, specified in 0.6 m reference coordinates.

    Movers travel through actual openings. Synchronization uses time to the
    intersection at initial ego speed. The early/late cases test false yields.
    """
    direction = int(rng.choice([-1, 1]))
    v0 = float(rng.uniform(.73, .98))
    hw = rng.uniform(.37, .48)
    first = rng.uniform(1.76, 1.91) if name == "gate_short" else rng.uniform(2.02, 2.48)
    gates = [first]
    if name == "gate_double":
        gates.append(first + rng.uniform(1.27, 1.67))
    walls, movers = [], []
    left = 0.
    for i, center in enumerate(gates):
        radius = rng.uniform(.14, .25)
        gap = radius + rng.uniform(.055, .17)
        walls.append((left, center-gap))
        left = center+gap
        if name == "gate_empty":
            continue
        sign = direction * (-1)**i
        relative_speed = rng.uniform(1.55, 1.95) if name == "gate_sprint" else rng.uniform(.63, 1.16)
        phase = {"gate_early": .46, "gate_late": 1.64}.get(name, 1.)
        offset = max(hw + radius + .015, (center-1.)/v0 * relative_speed * (phase+rng.uniform(-.12,.12)))
        # The finite arena limits the launch distance for especially fast movers.
        offset = min(offset, 2.44-radius)
        movers.append({
            "shape": {"name": "circle", "radius": radius*factor},
            "kinematics": {"name": "omni"}, "behavior": {"name": "dash"},
            "state": [center*factor, (2.5-sign*offset)*factor, 0.],
            "goal": [center*factor, (2.5+sign*1.9)*factor, 0.],
            "vel_min": [0., -relative_speed*speed],
            "vel_max": [0., relative_speed*speed], "static": False,
        })
    walls.append((left, 5.7))
    boxes = [_wall(a,b,hw,hw+.41,k,factor) for a,b in walls for k in (-1,1)]
    return Course((1.,2.5,0.), (5.,2.5,0.), boxes + movers, .065, .065, 21., v0)


# A disjoint compositional test. The straight route to the goal is obstructed.
TURN_CASES = ("gate_bend", "gate_slalom", "gate_split")


def _turn_case(name, rng, factor, speed):
    """Combine a moving cross-traffic disc with a bend, chicane or fork.

    All three require lateral steering rather than just straight-line braking.
    """
    sign = int(rng.choice([-1, 1]))
    cx = rng.uniform(2.02, 2.27)
    vx0 = rng.uniform(.64, .91)
    gap = rng.uniform(.32, .40)
    radius = rng.uniform(.13, .21)
    vy = rng.uniform(.72, 1.26)
    dist = np.clip((cx-1.)*vy/vx0*rng.uniform(.75,1.35), .8, 2.0)
    crossing_sign = int(rng.choice([-1,1]))
    wall = lambda x0,x1,y0,y1: _wall(x0,x1,y0,y1,sign,factor)
    obs = [wall(.0,cx-gap,.45,.88), wall(.0,cx-gap,-.88,-.45)]
    if name=="gate_bend":
        corner = cx + rng.uniform(1.04,1.33)
        obs.extend([wall(cx+gap,corner+.48,-.9,-.45),
                    wall(cx+gap,corner-.48,.45,2.35),
                    wall(corner+.48,corner+.91,-.45,2.35)])
        goal = (corner,2.5+sign*1.72,sign*np.pi/2)
    else:
        obs.extend([wall(cx+gap,5.9,-1.3,-.95),wall(cx+gap,5.9,.95,1.3)])
        if name=="gate_slalom":
            obs.extend([wall(3.03,3.25,-.95,rng.uniform(-.08,.08)),
                        wall(4.31,4.53,rng.uniform(-.08,.08),.95)])
        else:
            obs.append(wall(3.11,3.85,-.21,rng.uniform(.14,.25)))
        goal = (5.4,2.5,0.)
    obs.append({
        "shape": {"name":"circle","radius":radius*factor},
        "kinematics":{"name":"omni"},"behavior":{"name":"dash"},
        "state":[cx*factor,float((2.5-crossing_sign*dist)*factor),0.],
        "goal":[cx*factor,(2.5+crossing_sign*1.9)*factor,0.],
        "vel_min":[0.,-vy*speed],"vel_max":[0.,vy*speed],"static":False,
    })
    return Course((1.,2.5,0.),goal,obs,.05,.05,24.,float(vx0))


# Step 4 unbiased randomized blind-corner & clear-corridor benchmark (zero timing leakage).
OCCLUSION_CASES = ("blind_rand_occ", "blind_rand_empty", "clear_corridor")


def _occlusion_case(name, rng, factor, speed):
    """Unbiased blind-corner intersection (random 1.4-5.2L approach + independent crossing phase)
    with exact paired 50% empty-intersection and continuous clear-corridor controls."""
    sign = int(rng.choice([-1, 1]))
    hw = float(rng.uniform(0.42, 0.50))
    vx0 = float(rng.uniform(0.60, 0.95))
    wall = lambda x0, x1, y0, y1: _wall(x0, x1, y0, y1, sign, factor)

    if name == "clear_corridor":
        goal_x = float(rng.uniform(3.6, 5.2))
        obs = [wall(0.0, 5.7, hw, hw + 0.42), wall(0.0, 5.7, -(hw + 0.42), -hw)]
        return Course((0.90, 2.5, 0.0), (goal_x, 2.5, 0.0), obs, 0.04, 0.04, 24.0, vx0)

    # Identical RNG draws for blind_rand_occ and blind_rand_empty so walls/lengths match 1-to-1!
    approach_ref = float(rng.uniform(0.85, 3.15))  # 1.4 L .. 5.25 L approach distance!
    cx = 0.90 + approach_ref
    gap = float(rng.uniform(0.32, 0.42))
    radius = float(rng.uniform(0.14, 0.22))
    vy = float(rng.uniform(0.75, 1.25))
    phase = float(rng.uniform(0.68, 1.32))
    crossing_sign = int(rng.choice([-1, 1]))
    goal_x = min(5.55, cx + 1.50)

    obs = [
        wall(0.0, cx - gap, hw, hw + 0.42),
        wall(0.0, cx - gap, -(hw + 0.42), -hw),
        wall(cx + gap, 5.8, hw, hw + 0.42),
        wall(cx + gap, 5.8, -(hw + 0.42), -hw),
    ]
    if name == "blind_rand_occ":
        # Place mover strictly hidden behind the wall (offset >= hw + radius + 0.15)
        t_nom = max(0.35, approach_ref / max(vx0, 0.25))
        dist = float(np.clip(t_nom * vy * phase, hw + radius + 0.22, 2.38 - radius))
        obs.append({
            "shape": {"name": "circle", "radius": radius * factor},
            "kinematics": {"name": "omni"},
            "behavior": {"name": "dash"},
            "state": [cx * factor, float((2.5 - crossing_sign * dist) * factor), 0.0],
            "goal": [cx * factor, float((2.5 + crossing_sign * 1.95) * factor), 0.0],
            "vel_min": [0.0, -vy * speed],
            "vel_max": [0.0, vy * speed],
            "static": False,
        })
    return Course((0.90, 2.5, 0.0), (goal_x, 2.5, 0.0), obs, 0.04, 0.04, 28.0, vx0)

