"""Locked paired rollouts. One immutable compressed record per seed and map."""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scale_free_nav import PolygonFootprint
from scale_free_nav.p03_main.core import checksum, inputs, ROOT, init
from scale_free_nav.p03_main.evaluate import model_file, policy
from shape_common import scan, encode, act, canonical, digest, read, save
from scenes import Score, scenes as old_scenes
from design import (HOME, OLD, OUT, LOCK, SEEDS, DT, DRIVE, LIMIT, GOAL_RADIUS, CLEAR, GROUPS,
                    RENDERS, WIDTH, alternate, preflight, layouts, PARAM)

FILES = ("design.py", "trial.py", "analyze.py", "PROTOCOL.md", "run.sh")
ALT = {k: PolygonFootprint(*alternate(k)) for k in "TFL"}


def provenance():
    wl = read(ROOT/"weight_lock.json")
    assert checksum(ROOT/"freeze.json") == wl["freeze"]
    sources = read(ROOT/"freeze.json")["sources"]
    assert len(sources) == 217 and all(checksum(Path(k)) == v for k,v in sources.items())
    weights = {str(s): checksum(model_file("C", s, 86)) for s in SEEDS}
    assert all(weights[str(s)] == wl["weights"][f"C{s}_86"] for s in SEEDS)
    code = {k: checksum(HOME/k) for k in FILES}
    code.update({"shape_plan/"+k: checksum(OLD/k) for k in ("shape_common.py","scenes.py")})
    return dict(freeze=wl["freeze"], weight_lock=checksum(ROOT/"weight_lock.json"),
                weights=weights, code=code)


def freeze():
    m = dict(preflight(), provenance=provenance(), version="20261223_01")
    if not LOCK.exists():
        assert not list((OUT/"raw").glob("*.gz"))
        save(LOCK, m)
    assert read(LOCK) == m
    print("lock", digest(m))


def locked():
    m = read(LOCK)
    assert m["provenance"] == provenance() and m["maps"] == layouts() and m["config"] == PARAM
    assert m["seeds"] == list(SEEDS) and m["groups"] == list(GROUPS)
    return m


def identity(lock_id, seed, key):
    return dict(lock=lock_id, seed=seed, key=key)


def record_path(seed, key):
    return OUT/"raw"/f"C{seed}_{key}.json.gz"


def checked(path, expected):
    data = json.loads(gzip.decompress(path.read_bytes()))
    rec = data["record"]
    assert data["sha256"] == digest(rec) and rec["id"] == expected, path
    assert set(rec["runs"]) == set(RENDERS)
    return rec


def store(path, rec):
    data = dict(record=rec, sha256=digest(rec))
    tmp = path.with_suffix(".tmp."+str(os.getpid()))
    tmp.write_bytes(gzip.compress(canonical(data).encode(), compresslevel=4, mtime=0))
    tmp.replace(path)


def class_of(gap, collision, reached):
    assert collision == (gap["upper"] == 0)
    return ("collision" if collision else "unresolved" if gap["lower"] == 0 else
            "timeout" if not reached else "strict" if gap["lower"] >= CLEAR else "low_margin")


@torch.inference_mode()
def rollout(net, scene, render, control=False):
    pending = {g: Score(scene, g[0]) for g in GROUPS if g[1] == render}
    states, commands, cf, scores = [np.array(scene["initial"])], [], [], {}
    prev = np.zeros(2)
    alt_err = 0.
    for i in range(LIMIT):
        st = states[-1]
        nav = scan(scene, st, i*DT)
        x, aux = encode(nav, render, prev)
        u = act(net, x, aux)
        if render in "TFL":
            b, ba = encode(nav, "B", prev)
            assert np.array_equal(aux, ba) and np.array_equal(x[[0,3]], b[[0,3]])
            assert np.min(x[2]-b[2]) >= -1e-6
            cf.append(act(net, b, ba))
            if control:
                y, _, ya = inputs("C", DRIVE, ALT[render], nav, WIDTH[render], DT, prev, -1.)
                assert np.array_equal(aux, ya)
                alt_err = max(alt_err, float(abs(x-y).max()), float(abs(u-act(net,y,ya)).max()))
        nxt = DRIVE.step(st, u, DT)
        states.append(nxt)
        commands.append(u)
        prev = u.copy()
        reached = bool(np.linalg.norm(nxt[:2]-scene["goal"]) <= GOAL_RADIUS)
        for g, scorer in list(pending.items()):
            collision = scorer.contact(i, st, u, nxt)
            if collision or reached or i+1 == LIMIT:
                gap = scorer.sweep(states, commands)
                scores[g] = dict(n=i+1, outcome=class_of(gap, collision, reached),
                                 lo=gap["lower"], hi=gap["upper"])
                del pending[g]
        if not pending:
            break
    assert not pending and alt_err < 1e-6
    return dict(states=np.asarray(states).tolist(), commands=np.asarray(commands).tolist(),
                cf_B=np.asarray(cf).tolist(), scores=scores, control_error=alt_err)


def run_one(job):
    seed, key = job
    path = record_path(seed, key)
    ident = identity(LOCK_ID, seed, key)
    if path.exists():
        checked(path, ident)
        return 0
    net = policy(model_file("C", seed, 86)).eval()
    assert net.rep == "C"
    rec = dict(id=ident, runs={r: rollout(net, MAPS[key], r) for r in RENDERS})
    store(path, rec)
    checked(path, ident)
    return 1


def run(args):
    global LOCK_ID, MAPS
    lock = locked()
    LOCK_ID, MAPS = digest(lock), lock["maps"]
    (OUT/"raw").mkdir(parents=True, exist_ok=True)
    jobs = [(s, k) for k in sorted(MAPS) for s in SEEDS
            if MAPS[k]["block"] % args.parts == args.part]
    assert jobs
    print("lock", LOCK_ID, "jobs", len(jobs), "python", sys.version.split()[0],
          "torch", torch.__version__, "numpy", np.__version__, "workers", args.workers)
    init()
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(args.workers) as pool:
        n = 0
        for i, wrote in enumerate(pool.imap_unordered(run_one, jobs), 1):
            n += wrote
            if i%16 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} new={n} elapsed={time.monotonic()-t0:.1f}s")


def pilot():
    init()
    net = policy(model_file("C", 101, 86)).eval()
    old = old_scenes()
    summary = {}
    for key in ("static_pillar", "hybrid_pillar"):
        runs = {r: rollout(net, old[key], r, True) for r in RENDERS}
        for i, g in enumerate(("RR", "TT", "BB", "TB", "BT"), 1):
            ref = read(OLD/"results"/"episodes"/f"{key}_G{i}.json")["record"]
            x = runs[g[1]]
            score = x["scores"][g]
            assert ref["outcome"] == score["outcome"]
            assert np.array_equal(ref["states"], x["states"][:score["n"]+1])
            assert np.array_equal(ref["commands"], x["commands"][:score["n"]])
            assert abs(score["lo"]-ref["sweep"]["lower"]) < 1e-10
        summary[key] = dict(max_alt_error=max(x["control_error"] for x in runs.values()),
                            trace_digest=digest(runs), groups=sum(len(x["scores"]) for x in runs.values()))
    print(summary)
    save(OUT/"pilot.json", summary, pretty=True)


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["pilot","freeze","run"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    args = parser.parse_args()
    if args.task == "run":
        run(args)
    elif args.task == "freeze":
        freeze()
    else:
        pilot()
