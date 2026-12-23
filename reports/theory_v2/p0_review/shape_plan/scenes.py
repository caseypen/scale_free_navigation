"""Eight shared layouts, B-only feasibility witness and independent polygon scoring."""
import numpy as np
import shapely

from scale_free_nav.study.clearance import minimum_distance, speed_bound
from shape_common import BODIES, CLEAR, DRIVE, DT, FOOT, GOAL_RADIUS, HALF_BOX, LIMIT

SUB = 256


def scenes():
    # Disk tuples are x0, y0, radius, vx, vy. Crossings use world time, never ego position.
    layouts = {
        "straight": [(x, s*.80, .24) for x in (-1.5, -.5, .5, 1.5) for s in (-1, 1)],
        "pillar": [(-.15, .30, .26), (-.15, -1.27, .24)],
        "bend": [(x, .40+s*.84, .26) for x in (-.85, 0., .85) for s in (-1, 1)],
        "stagger": [(-1.15, .4, .23), (-1.15, -1.18, .23),
                    (1.15, -.40, .23), (1.15, 1.18, .23)]
    }
    # x, time at y=0, vertical speed
    crossings = {"straight": (0., 1.8, .55), "pillar": (-.80, 6.1, -.64),
                 "bend": (.425, 1.9, -.55), "stagger": (0., 6.8, .64)}
    result = {}
    for mode in ("static", "hybrid"):
        for layout, posts in layouts.items():
            disks = [[x, y, r, 0., 0.] for x, y, r in posts]
            if mode == "hybrid":
                x, t0, vy = crossings[layout]
                disks.append([x, -t0*vy, .15, 0., vy])
                assert all(abs(x-px) > r+.15 for px, _, r in posts)
                assert max(t0, LIMIT*DT-t0)*abs(vy)+.15 < HALF_BOX
            result[mode+"_"+layout] = dict(layout=layout, mode=mode, disks=disks,
                                            initial=[-2.5, 0., 0., 0., 0.], goal=[2.5, 0.])
    return result


class Score:
    """Full obstacle truth for scoring. No policy query or lidar distance is used."""
    def __init__(self, scene, body):
        self.p = np.array(BODIES[body].exterior.coords[:-1])
        self.d = np.asarray(scene["disks"])
        vmax = np.linalg.norm(self.d[:, 3:], axis=1).max()
        self.change = DT * speed_bound(DRIVE, DT, FOOT[body].circumradius, vmax)

    def distance(self, poses, times):
        a = poses[:, 2:3]
        c, s = np.cos(a), np.sin(a)
        x, y = self.p.T
        corners = np.stack((x*c-y*s, x*s+y*c), axis=-1) + poses[:, None, :2]
        wall = HALF_BOX - np.abs(corners).max(axis=(1, 2))
        centers = self.d[:, :2] + times[:, None, None]*self.d[:, 3:]
        dist = shapely.distance(shapely.polygons(corners)[:, None], shapely.points(centers))
        return np.maximum(0., np.minimum(wall, (dist-self.d[:, 2]).min(axis=1)))

    def contact(self, i, state, cmd, nxt):
        bounds = self.distance(np.array([state, nxt]), DT*np.array([i, i+1]))
        if bounds.min() > .5*self.change + 1e-8:
            return False
        f = np.arange(1, SUB+1)/SUB
        return bool((self.distance(DRIVE.step(state, cmd, f*DT), (i+f)*DT) == 0.).any())

    def sweep(self, states, cmds):
        states, cmds = np.asarray(states), np.asarray(cmds)
        end = self.distance(states, np.arange(len(states))*DT)

        def evaluate(i, f):
            st = DRIVE.step(states[i], cmds[i], f*DT)
            return self.distance(st, (i+f)*DT)

        lo, hi, count = minimum_distance(end, self.change, evaluate, SUB)
        return dict(lower=lo, upper=hi, samples=count, endpoints=end.tolist())


def reference(scene):
    """Tracking a known centreline only to prove B feasibility before running C."""
    states, cmds = [np.array(scene["initial"])], []
    for _ in range(LIMIT):
        x, y, a = states[-1][:3]
        preview = .55
        t = np.clip(x + preview, -2.5, 2.5) * np.pi/5
        target = {"straight": 0., "pillar": -.49*np.cos(t), "bend": .44*np.cos(t),
                  "stagger": .36*np.sin(2*t)}[scene["layout"]]
        w = 2.*(np.arctan2(target-y, preview)-a)/DRIVE.turn
        cmd = np.array([.64, np.clip(w, -1., 1.)])
        cmds.append(cmd)
        states.append(DRIVE.step(states[-1], cmd, DT))
        if np.linalg.norm(states[-1][:2]-scene["goal"]) <= GOAL_RADIUS:
            break
    gap = Score(scene, "B").sweep(states, cmds)
    reached = bool(np.linalg.norm(states[-1][:2]-scene["goal"]) <= GOAL_RADIUS)
    return dict(ok=reached and gap["lower"] >= CLEAR, lower=gap["lower"], upper=gap["upper"],
                commands=np.asarray(cmds).tolist())


if __name__ == "__main__":
    for name, scene in scenes().items():
        r = reference(scene)
        print(name, r["ok"], len(r["commands"]), r["lower"], r["upper"])

