"""Short-horizon yield control for transverse motion and a blind-corridor ablation.

All distances are in body lengths. This is a heuristic under constant current
track velocity, not a probability estimate or a collision avoidance guarantee.
"""

import numpy as np


def corridor(nav):
    """Narrow static boundaries on both sides, goal near the forward axis."""
    pts = nav.points
    if nav.goal[0] < 1.0 or abs(nav.goal[1]) > 0.45 * nav.goal[0]:
        return False
    static = np.linalg.norm(nav.obstacle_velocity, axis=1) < 0.05
    window = (
        static & (pts[:, 0] > -0.4) & (pts[:, 0] < 1.6) & (np.abs(pts[:, 1]) < 1.05)
    )
    return bool(
        np.count_nonzero(window & (pts[:, 1] > 0.2)) >= 2
        and np.count_nonzero(window & (pts[:, 1] < -0.2)) >= 2
    )


def yield_speed(nav, model, aspect, dt, *, margin=0.10):
    """Find a forward speed cap for crossing traffic under a straight-line model.

    For each approaching surface sample, predict when it enters/leaves the
    lateral footprint strip. If the robot has time to fully pass before entry,
    no yield is requested. Otherwise constrain forward displacement until exit.
    The braking term accounts for the distance needed to reduce current speed.
    """
    x, y = nav.points.T
    vx, vy = nav.obstacle_velocity.T
    half_width = aspect / 2 + margin
    transverse = (np.abs(vy) > 0.24) & (np.abs(vy) > 1.25 * np.abs(vx))
    approaching = (y * vy <= 0.0) | (np.abs(y) < half_width)
    idx = transverse & approaching & (x > 0.50) & (x < 4.2)
    if not np.any(idx):
        return 1.0
    x, y, vx, vy = x[idx], y[idx], vx[idx], vy[idx]
    before = (-y - np.sign(vy) * half_width) / vy
    after = (-y + np.sign(vy) * half_width) / vy
    # Continue at current speed only if the rear of the robot clears in time.
    v = max(0.0, nav.velocity[0])
    conflict = (
        (before < 3.6) & (after > 0.0) & (v * before < x + vx * before + 0.50 + margin)
    )
    if not np.any(conflict):
        return 1.0
    after = after[conflict]
    free = x[conflict] + np.minimum(0.0, vx[conflict]) * after - 0.50 - margin
    # Worst of rate-limited and lag-dominated deceleration, plus sampling slack.
    limit = np.clip(free / after, 0.0, 1.0)
    for _ in range(3):
        dv = np.maximum(v - limit, 0.0)
        excess = 0.5 * dv**2 / model.braking + dv * (model.linear_lag + dt * 0.5)
        limit = np.clip((free - excess) / after, 0.0, 1.0)
    return float(limit.min())


def guard_action(kind, action, nav, model, aspect, dt, min_v):
    if kind not in ("yield", "blind", "both", "slow"):
        raise ValueError(kind)
    cap = 0.46 if kind == "slow" else 1.0
    if kind in ("blind", "both") and corridor(nav):
        # Visibility-only ablation, no map or ground-truth hidden objects.
        cap = 0.46
    lateral = 1.0
    if (
        kind in ("yield", "both")
        and nav.goal[0] > 0
        and abs(nav.goal[1]) < 0.65 * nav.goal[0]
    ):
        lateral = yield_speed(nav, model, aspect, dt)
    cap = min(cap, lateral)
    if cap >= 0.999 or action[0] <= cap:
        return action, False
    result = action.copy()
    result[0] = max(min_v, cap)
    if lateral < 0.65 and corridor(nav):
        result[1] *= 0.25
    return result, True
