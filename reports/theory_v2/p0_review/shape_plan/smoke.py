"""Lock scenes before policy use. Atomic, per-episode resume under the same lock."""
from time import perf_counter

import numpy as np
import torch
from scenes import SUB, Score, reference, scenes
from shape_common import (BEAMS, BODIES, CLEAR, DRIVE, DT, GOAL_RADIUS, GRID, GROUPS,
                          HALF_BOX, HERE, LIMIT, OUT, RANGE, ROOT, WEIGHT, act, checksum,
                          digest, encode, load_c, read, save, scan)

LOCK = OUT/"lock.json"
EP = OUT/"episodes"


def manifest():
    config = dict(drive=vars(DRIVE), dt=DT, steps=LIMIT, beams=BEAMS, max_range=RANGE,
                  half_box=HALF_BOX, goal_radius=GOAL_RADIUS, clearance=CLEAR, grid=GRID,
                  subdivisions=SUB)
    maps = scenes()
    refs = {name: reference(s) for name, s in maps.items()}
    assert all(r["ok"] for r in refs.values()) and len(refs) == 8, "B preflight failed"
    names = ["shape_common.py", "stage0.py", "scenes.py", "smoke.py", "run.sh"]
    return dict(version=1, config=config, weight=WEIGHT, freeze=checksum(ROOT/"freeze.json"),
                code={name: checksum(HERE/name) for name in names}, scenes=maps,
                scene_hashes={k: digest([config, s]) for k, s in maps.items()},
                bodies={k: np.array(b.exterior.coords[:-1]).tolist() for k, b in BODIES.items()},
                groups=GROUPS, reference_B=refs, stage0=checksum(OUT/"stage0.json"),
                fields=checksum(OUT/"fields.npz"))


def identity(lock, name, group):
    actual, assumed = GROUPS[group]
    return dict(lock=digest(lock), scene=name, scene_hash=lock["scene_hashes"][name],
                group=group, body=actual, render=assumed,
                body_hash=digest(lock["bodies"][actual]), render_hash=digest(lock["bodies"][assumed]))


def checked(path, expected):
    wrapper = read(path)
    record = wrapper["record"]
    assert digest(record) == wrapper["sha256"] and record["id"] == expected, path
    return record


@torch.inference_mode()
def episode(net, scene, key):
    scorer = Score(scene, key["body"])
    states = [np.array(scene["initial"])]
    cmds, times, hits = [], [], []
    prev = np.zeros(2)
    for i in range(LIMIT):
        st = states[-1]
        nav = scan(scene, st, i*DT)
        hits.append(len(nav.points))
        t0 = perf_counter()
        u = act(net, *encode(nav, key["render"], prev))
        times.append((perf_counter()-t0)*1e3)
        nxt = DRIVE.step(st, u, DT)
        states.append(nxt)
        cmds.append(u)
        prev = u.copy()
        collision = scorer.contact(i, st, u, nxt)
        reached = bool(np.linalg.norm(nxt[:2]-scene["goal"]) <= GOAL_RADIUS)
        if collision or reached:
            break
    gap = scorer.sweep(states, cmds)
    assert collision == (gap["upper"] == 0.)
    outcome = ("collision" if collision else "unresolved" if gap["lower"] == 0. else
               "timeout" if not reached else "strict" if gap["lower"] >= CLEAR else "low_margin")
    return dict(id=key, states=np.asarray(states).tolist(), commands=np.asarray(cmds).tolist(),
                ms=times, hits=hits, sweep=gap, outcome=outcome, elapsed=len(cmds)*DT)


if __name__ == "__main__":
    assert __debug__ and read(OUT/"stage0.json")["weight"] == WEIGHT
    lock = manifest()
    if not LOCK.exists():
        assert not list(EP.glob("*.json")), "Missing lock for existing runs"
        save(LOCK, lock, pretty=True)
    assert lock == read(LOCK), "Lock mismatch. Preserve original artifacts and investigate."
    print("lock", digest(lock), "all B witnesses passed")
    net = load_c()
    for name, scene in lock["scenes"].items():
        for group in GROUPS:
            path = EP/f"{name}_{group}.json"
            key = identity(lock, name, group)
            skip = path.exists()
            if not skip:
                r = episode(net, scene, key)
                save(path, dict(record=r, sha256=digest(r)))
            r = checked(path, key)
            print("reuse" if skip else "wrote", name, group, r["outcome"],
                  round(r["elapsed"], 3), round(r["sweep"]["lower"], 6))

