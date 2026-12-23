"""Geometry and exogenous layout clock. No policy use during feasibility checks."""
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from scale_free_nav import PolygonFootprint
from scale_free_nav.p03_main.core import SEEDS
from scenes import Score, SUB, scenes as old_scenes
from shape_common import (BODIES, FOOT, WIDTH, DRIVE, DT, LIMIT, GOAL_RADIUS, CLEAR,
                          HALF_BOX, BEAMS, RANGE, GRID, digest, read, save)

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"shape_plan"
OUT = Path("runs/theory_v2/shape_multi/20261223_01")
RESULT = HOME/"results"
LOCK = RESULT/"lock.json"
FAMILIES = ("lane", "pillar", "bend", "stagger")
PHASES = ("static", "early", "late")
GROUPS = ("RR", "EE", "BB", "TT", "FF", "LL", "TB", "FB", "LB", "BT", "BF", "BL")
RENDERS = "REBTFL"
PARAM = dict(drive=vars(DRIVE), dt=DT, limit=LIMIT, goal_radius=GOAL_RADIUS,
             clearance=CLEAR, half_box=HALF_BOX, beams=BEAMS, range=RANGE, grid=GRID,
             subdivisions=SUB, delay=0)
# Independent rectangle specification for the second scorer (cx, cy, half-length, half-width).
PARTS = {"R": [(0., 0., .5, .2)], "E": [(0., 0., .5, .22)], "B": [(0., 0., .5, .3)],
         "T": [(0., 0., .5, .2), (-.4, 0., .1, .3)],
         "F": [(0., 0., .5, .2), (.4, 0., .1, .3)],
         "L": [(0., -.1, .5, .2), (-.4, 0., .1, .3)]}
# Register new single rings in this process only, in the same table referenced by Score/encode.
BODIES.update(E=box(-.5, -.22, .5, .22),
              F=Polygon([(-.5, -.2), (.3, -.2), (.3, -.3), (.5, -.3),
                         (.5, .3), (.3, .3), (.3, .2), (-.5, .2)]),
              L=Polygon([(-.5, -.3), (.5, -.3), (.5, .1), (-.3, .1), (-.3, .3), (-.5, .3)]))
FOOT.update({k: PolygonFootprint(b) for k, b in BODIES.items()})
WIDTH.update(E=.44, F=.60, L=.60)


def alternate(k):
    # Exact decimal coordinates at the exposed corners, avoiding arithmetic roundoff.
    return [box(*(round(v, 8) for v in (cx-hx, cy-hy, cx+hx, cy+hy)))
            for cx, cy, hx, hy in PARTS[k]]


def geometry_checks():
    rng = np.random.default_rng(2026122302)
    z = rng.uniform(-.75, .75, (4096, 2))
    result = {}
    for k in RENDERS:
        b = BODIES[k]
        assert b.is_valid and b.equals(shapely.union_all(alternate(k))) and b.within(BODIES["B"])
        assert np.isclose(b.area, {"R": .4, "B": .6}.get(k, .44))
        assert np.isclose(b.bounds[3]-b.bounds[1], WIDTH[k])
        p = np.array(b.exterior.coords[:-1])
        pts = np.vstack([z, p, (p+np.roll(p, 1, axis=0))/2, [[-.3, 0], [.3, 0], [0, .25]]])
        target = shapely.distance(shapely.points(pts), b.boundary)*np.where(
            shapely.contains_xy(b, pts[:, 0], pts[:, 1]), -1., 1.)
        err = max(float(abs(a-target).max()) for fp in (FOOT[k], PolygonFootprint(*alternate(k)))
                  for a in [fp.query(pts).signed_distance, fp.signed_distance(pts)])
        assert err < 1e-8
        result[k] = dict(vertices=p.tolist(), area=b.area, width=WIDTH[k], probes=len(pts), max_error=err)
    return result


def center(s, x):
    a = np.clip(x, -2.5, 2.5)*np.pi/5
    return s["amplitude"] * (np.sin(2*a) if s["family"] == "stagger" else np.cos(a))


def layouts():
    rng = np.random.default_rng(2026122301)
    u = rng.uniform
    maps = {}
    for j in range(24):
        family = FAMILIES[j%4]
        if family == "lane":
            xs = [-1.56, -.53, .53, 1.56]
            amp, cross = u(.055, .16), u(-.035, .035)
        elif family == "pillar":
            xs = [u(-.35, .05)]
            amp, cross = u(-.52, -.33), xs[0]+u(.59, .84)
        elif family == "bend":
            xs = [-1.03, 0., 1.03]
            amp, cross = u(.32, .50), u(.485, .545)
        else:
            xs = [-1.19, 1.19]
            amp, cross = u(.27, .42), u(-.35, .35)
        s = dict(family=family, block=j, amplitude=amp)
        disks = []
        for x in xs:
            x += u(-.015, .015)
            half = u(.506, .595)
            y = center(s, x)+u(-.038, .038)
            for sign in (-1, 1):
                r = u(.21, .262)
                disks.append([x, y+sign*(r+half), r, 0., 0.])
        rad = u(.135, .17)
        vy = u(.46, .51)*rng.choice([-1., 1.])
        nominal = .35+(cross+2.5)/.85
        offset = u(.95, 1.22)
        for mirror in (1, -1):
            for phase, delta in zip(PHASES, [None, -offset, offset]):
                d = list(disks)
                if phase != "static":
                    y0 = center(s, cross)-vy*(nominal+delta)
                    assert max(abs(y0), abs(y0+vy*DT*LIMIT))+rad < HALF_BOX
                    assert all(abs(px-cross) > r+rad for px, _, r, *_ in disks)
                    d.append([cross, y0, rad, 0., vy])
                key = f"b{j:02d}_{'p' if mirror==1 else 'm'}_{phase}"
                maps[key] = dict(s, amplitude=amp*mirror, mirror=mirror, phase=phase,
                                 initial=[-2.5, 0., 0., 0., 0.], goal=[2.5, 0.],
                                 disks=[[x, mirror*y, r, vx, mirror*w] for x, y, r, vx, w in d])
    assert len(set(digest(s["disks"]) for s in maps.values())) == len(maps) == 144
    assert not {digest(s["disks"]) for s in maps.values()} & {
        digest(s["disks"]) for s in old_scenes().values()}
    return maps


def witness(s):
    states, cmd = [np.array(s["initial"])], []
    for _ in range(LIMIT):
        x, y, a = states[-1][:3]
        w = 2.*(np.arctan2(center(s, x+.55)-y, .55)-a)/DRIVE.turn
        cmd.append([.64, float(np.clip(w, -1., 1.))])
        states.append(DRIVE.step(states[-1], cmd[-1], DT))
        if np.linalg.norm(states[-1][:2]-s["goal"]) <= GOAL_RADIUS:
            break
    assert np.linalg.norm(states[-1][:2]-s["goal"]) <= GOAL_RADIUS
    score = Score(s, "B")
    for wait in range(LIMIT-len(cmd)+1):
        u = [[0., 0.]]*wait + cmd
        gap = score.sweep([states[0]]*wait + states, u)
        if gap["lower"] >= CLEAR:
            return dict(lower=gap["lower"], upper=gap["upper"], wait=wait, commands=u)
    raise ValueError((s["block"], s["phase"], "no B witness"))


def preflight():
    bodies = geometry_checks()
    maps = layouts()
    refs = {k: witness(s) for k,s in maps.items()}
    print("B witnesses", len(refs), "min lower", min(r["lower"] for r in refs.values()),
          "max wait steps", max(r["wait"] for r in refs.values()))
    return dict(bodies=bodies, maps=maps, reference=refs, config=PARAM,
                scene_hashes={k: digest([PARAM,s]) for k,s in maps.items()},
                groups=list(GROUPS), seeds=list(SEEDS))


if __name__ == "__main__":
    a = preflight()
    print(a["bodies"])

