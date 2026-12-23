"""Replay every command and score a uniform grid via analytic body-frame rectangles."""
from collections import Counter

import numpy as np
import torch
from shapely.geometry import box
from scale_free_nav import PolygonFootprint
from scale_free_nav.p03_main.core import inputs

from scenes import SUB
from shape_common import (CLEAR, DRIVE, DT, GOAL_RADIUS, GROUPS, HALF_BOX, LIMIT, OUT,
                          act, digest, encode, load_c, read, save, scan)
from smoke import EP, LOCK, checked, identity, manifest

# (local x centre, half length, half width). No Shapely geometry in the dense check.
RECT = {"R": [(0., .5, .2)], "T": [(0., .5, .2), (-.4, .1, .3)], "B": [(0., .5, .3)]}


OVERLAP = PolygonFootprint(box(-.5, -.2, .5, .2), box(-.5, -.3, -.3, .3))


def analytic(scene, body, st, t):
    d = np.asarray(scene["disks"])
    a = st[:, 2:3]
    c, s = np.cos(a), np.sin(a)
    diff = d[:, :2] + t[:, None, None]*d[:, 3:] - st[:, None, :2]
    x = c*diff[:, :, 0] + s*diff[:, :, 1]
    y = c*diff[:, :, 1] - s*diff[:, :, 0]
    dist = []
    for center, hx, hy in RECT[body]:
        disk = np.hypot(np.maximum(0., abs(x-center)-hx), np.maximum(0., abs(y)-hy))-d[:, 2]
        mx = abs(st[:, 0:1]+center*c)+hx*abs(c)+hy*abs(s)
        my = abs(st[:, 1:2]+center*s)+hy*abs(c)+hx*abs(s)
        dist.append(np.column_stack([disk, HALF_BOX-np.maximum(mx, my)]))
    return np.maximum(0., np.min(dist, axis=0))


def dense(scene, body, st, u, outcome, gap):
    n = len(u)
    assert 1 <= n <= LIMIT and st.shape == (n+1, 5) and u.shape == (n, 2)
    assert np.array_equal(st[0], scene["initial"]) and np.max(abs(st[:, 3:])) <= 1+1e-9
    err = float(np.max(abs(DRIVE.step(st[:-1], u, DT)-st[1:])))
    assert err < 1e-10
    # All 257 nodes on every hold, sharing endpoints.
    k = np.arange(n*SUB)
    i, f = k//SUB, k%SUB/SUB
    pose = np.vstack([DRIVE.step(st[i], u[i], f*DT), st[-1]])
    t = np.arange(n*SUB+1)*(DT/SUB)
    dist = analytic(scene, body, pose, t)
    g = dist.min(axis=1)
    if "endpoints" in gap:
        assert np.allclose(g[::SUB], gap["endpoints"], atol=1e-10, rtol=0)
    lo, hi = gap["lower"], gap["upper"]
    assert lo-1e-10 <= g.min() <= hi+1e-10 and 0 <= hi-lo < .001
    assert not np.any(g[:(n-1)*SUB+1] == 0)
    goal = np.linalg.norm(st[:, :2]-scene["goal"], axis=1) <= GOAL_RADIUS
    assert not goal[:-1].any() and (goal[-1] or g.min() == 0. or n == LIMIT)
    assert (g.min() == 0.) == (hi == 0.)
    # Independent conservative bound. Speed <= 1+.15*(1.5+1.2)/2+.59*1.2+.64 < 2.56.
    lb = max(0., g.min()-2.56*DT/(2*SUB)-1e-8)
    assert not (lb == 0 and g.min() > 0) and not (lb < CLEAR <= g.min())
    label = ("collision" if g.min() == 0 else "timeout" if not goal[-1] else
             "strict" if lb >= CLEAR else "low_margin")
    assert outcome == label
    kmin = int(g.argmin())
    dmin = int(dist[kmin].argmin())
    disks = scene["disks"]
    obj = ("wall" if dmin == len(disks) else "moving" if any(disks[dmin][3:]) else "post")
    return dict(dense_min=float(g.min()), at=float(t[kmin]), object=obj, object_id=dmin,
                replay_error=err, nodes=len(g), bracket_width=hi-lo)


def stats(a, b):
    a, b = np.asarray(a), np.asarray(b)
    delta = abs(a-b)
    return dict(count=len(a), median_abs=np.median(delta, axis=0).tolist(),
                max_abs=delta.max(axis=0).tolist(), flips=((a*b)<0).sum(axis=0).tolist(),
                flips_005=(((a*b)<0) & (np.minimum(abs(a), abs(b))>.05)).sum(axis=0).tolist(),
                changed=int((delta.max(axis=1)>1e-6).sum()))


def probes():
    data = read(OUT/"stage0.json")["probes"]
    assert len(data) == 21 and data[0]["probe"] == "empty"
    signs = []
    with np.load(OUT/"fields.npz") as ar:
        for r in data:
            k = r["probe"]
            x, y = ar[k+"_T"], ar[k+"_B"]
            a, b, c = (ar[k+"_"+body+"_raw"][1] for body in "RTB")
            assert np.array_equal(x[[0, 3]], y[[0, 3]])
            assert np.all(a+1e-8 >= b) and np.all(b+1e-8 >= c)
            count = int(((b>0) != (c>0)).sum())
            assert count == r["F2_sign_changes"]
            signs.append(count)
    u = {key: [r["u"][key] for r in data[1:]] for key in data[0]["u"]}
    return dict(F2_sign_changes=sum(signs), **{k: stats(u["T"], u[k])
                for k in ["B", "swap_F1", "swap_F2"]})


@torch.inference_mode()
def replay(net, scene, rec):
    st, u = np.asarray(rec["states"]), np.asarray(rec["commands"])
    assert rec["elapsed"] == len(u)*DT and len(rec["ms"]) == len(rec["hits"]) == len(u)
    assert np.min(rec["ms"]) > 0 and np.isfinite(rec["ms"]).all()
    key = rec["id"]
    audit = dense(scene, key["body"], st, u, rec["outcome"], rec["sweep"])
    err, moving, cf = 0., [], []
    controls = {"swap_F1": [], "swap_F2": [], "equivalent_T": []}
    overlap_max = 0.
    for i in range(len(u)):
        prev = u[i-1] if i else np.zeros(2)
        nav = scan(scene, st[i], DT*i)
        assert len(nav.points) == rec["hits"][i]
        if np.any(nav.obstacle_velocity):
            moving.append(i)
        x, aux = encode(nav, key["render"], prev)
        action = act(net, x, aux)
        err = max(err, float(abs(action-u[i]).max()))
        if key["group"] == "G2":
            # Post-hoc matched-state intervention; no closed-loop feedback here.
            b, baux = encode(nav, "B", prev)
            assert np.array_equal(aux, baux) and np.array_equal(x[[0, 3]], b[[0, 3]])
            cf.append(act(net, b, baux).tolist())
            for ch in (1, 2):
                swap = x.copy()
                swap[ch] = b[ch]
                controls[f"swap_F{ch}"].append(act(net, swap, aux).tolist())
            # Negative control: exact same T as two overlapping filled boxes.
            alt, _, alt_aux = inputs("C", DRIVE, OVERLAP, nav, .6, DT, prev, -1.)
            overlap_max = max(overlap_max, float(abs(alt-x).max()))
            assert np.array_equal(aux, alt_aux)
            controls["equivalent_T"].append(act(net, alt, alt_aux).tolist())
    assert err <= 1e-6
    audit.update(action_error=err, moving_visible_steps=moving)
    if cf:
        audit.update(counterfactual_B=cf, same_state=stats(u, cf),
                     controls=controls, equivalent_field_error=overlap_max)
    return audit


def paired(records, a, b):
    r, s = records[a], records[b]
    n = min(len(r["commands"]), len(s["commands"]))
    du = np.abs(np.array(r["commands"][:n])-s["commands"][:n])
    ds = np.array(r["states"][:n+1])-s["states"][:n+1]
    return dict(max_xy=float(np.linalg.norm(ds[:, :2], axis=1).max()),
                max_du=float(du.max()), delta_lo=r["sweep"]["lower"]-s["sweep"]["lower"],
                delta_time=(r["elapsed"]-s["elapsed"]
                            if r["outcome"] == s["outcome"] == "strict" else None))


def main():
    net = load_c()
    lock = read(LOCK)
    assert lock == manifest() and len(set(lock["scene_hashes"].values())) == 8
    assert len(list(EP.glob("*.json"))) == 40
    result = dict(lock=digest(lock), probes=probes(), scenes={}, outcomes={})
    counts = {g: Counter() for g in GROUPS}
    cf_all, u_all, controls = [], [], {}
    for name, scene in lock["scenes"].items():
        if scene["mode"] == "hybrid":
            static = lock["scenes"]["static_"+scene["layout"]]
            assert dict(scene, mode="static", disks=scene["disks"][:-1]) == static
        ref = lock["reference_B"][name]
        st = [np.array(scene["initial"])]
        for cmd in ref["commands"]:
            st.append(DRIVE.step(st[-1], cmd, DT))
        witness = dense(scene, "B", np.array(st), np.array(ref["commands"]), "strict", ref)
        records, scores = {}, {}
        for group in GROUPS:
            r = checked(EP/f"{name}_{group}.json", identity(lock, name, group))
            scores[group] = replay(net, scene, r)
            records[group] = r
            counts[group][r["outcome"]] += 1
        for a, b in [("G2", "G5"), ("G3", "G4")]:
            pair = paired(records, a, b)
            assert pair["max_xy"] == pair["max_du"] == 0.
            if records[a]["elapsed"] == records[b]["elapsed"]:
                t, box = (a, b) if a == "G2" else (b, a)
                assert scores[t]["dense_min"] >= scores[box]["dense_min"]-1e-10
        cf_all.extend(scores["G2"]["counterfactual_B"])
        u_all.extend(records["G2"]["commands"])
        for k, rows in scores["G2"]["controls"].items():
            controls.setdefault(k, []).extend(rows)
        pairs = {a+"-"+b: paired(records, a, b)
                 for a, b in [("G2", "G4"), ("G2", "G3"), ("G3", "G5")]}
        result["scenes"][name] = dict(audit=scores, paired=pairs, reference_B=witness)
        print("PASS", name, "G2-G4", pairs["G2-G4"])
    result.update(outcomes=counts, same_state=stats(u_all, cf_all))
    result["controls"] = {k: stats(u_all, rows) for k, rows in controls.items()}
    print("PASS", counts, result["probes"], result["same_state"], result["controls"])
    save(OUT/"verification.json", result, pretty=True)


if __name__ == "__main__":
    main()

