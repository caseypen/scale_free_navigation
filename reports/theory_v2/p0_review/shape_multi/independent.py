"""Independent CPU scoring, using only NumPy and the frozen drive interpolator.

No policy inference, Shapely, primary scorer, scene generator or model imports.
"""
from collections import Counter
import gzip
from hashlib import sha256
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("runs/theory_v2/shape_multi/20261223_01")
DRIVE_FILE = Path("scale_free_nav/dynamics.py")
spec = importlib.util.spec_from_file_location("drive_ref", DRIVE_FILE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
M = json.loads((HERE/"results/lock.json").read_text())
C = M["config"]
MODEL = module.DimensionlessDrive(**C["drive"])
DT, N = C["dt"], C["subdivisions"]
assert DT == .15 and N == 256 and C["clearance"] == .025 and C["goal_radius"] == .30
assert C["half_box"] == 6.2 and C["limit"] == 80
# Separate CSG description. Distance outside the union equals min of solid distances.
STEM = (0., 0., .50, .20)
BAR = (-.40, 0., .10, .30)
PARTS = {"T":[STEM,BAR], "F":[STEM,(.40,0.,.10,.30)], "L":[(0.,-.10,.50,.20),BAR],
         "B":[(0.,0.,.50,.30)], "R":[STEM], "E":[(0.,0.,.50,.22)]}


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


LOCK = digest(M)


def dense(scene, st, u):
    n = len(u)
    assert st.shape == (n+1,5) and 1 <= n <= 80 and u.shape == (n,2)
    assert np.array_equal(st[0], scene["initial"]) and np.max(abs(st[:,3:])) <= 1+1e-9
    err = float(abs(MODEL.step(st[:-1],u,DT)-st[1:]).max())
    assert err < 1e-9
    # All hold boundaries are included once.
    k = np.arange(n*N)
    p = np.vstack([MODEL.step(st[k//N],u[k//N],(k%N/N)*DT), st[-1]])
    t = np.arange(1+n*N)*(DT/N)
    d = np.array(scene["disks"])
    assert np.max(np.linalg.norm(d[:,3:],axis=1)) <= .51
    dx = d[:,0]+t[:,None]*d[:,3]-p[:,0:1]
    dy = d[:,1]+t[:,None]*d[:,4]-p[:,1:2]
    c, s = np.cos(p[:,2:3]), np.sin(p[:,2:3])
    x, y = dx*c+dy*s, dy*c-dx*s
    cache = {}

    def clearance(body):
        for part in PARTS[body]:
            if part in cache:
                continue
            cx, cy, hx, hy = part
            disk = np.hypot(np.maximum(abs(x-cx)-hx,0),np.maximum(abs(y-cy)-hy,0))-d[:,2]
            mx = abs(p[:,0:1]+cx*c-cy*s)+hx*abs(c)+hy*abs(s)
            my = abs(p[:,1:2]+cx*s+cy*c)+hx*abs(s)+hy*abs(c)
            cache[part] = np.column_stack([disk,6.2-np.maximum(mx,my)])
        return np.minimum.reduce([cache[r] for r in PARTS[body]])

    return clearance, err


def refine(scene, body, st, u, raw):
    """Post-hoc threshold diagnosis only. Never used for the locked labels."""
    # Only subdivide intervals that can contain contact or the 0.025 threshold.
    v = 2.43*DT
    target = 0. if np.min(raw) < .025 else .025
    left = np.arange(len(raw)-1)/N
    dl, dr = raw[:-1], raw[1:]
    step = 1./N
    d = np.array(scene["disks"])
    for level in range(8, 25):
        if min(dl.min(), dr.min()) <= target:
            return "contact" if target == 0 else "below"
        keep = np.minimum(dl,dr) - .5*v*step - 1e-9 <= target
        if not np.any(keep):
            return "positive" if target == 0 else "above"
        left, dl, dr = left[keep], dl[keep], dr[keep]
        step *= .5
        t = left+step
        i = t.astype(int)
        p = MODEL.step(st[i],u[i],DT*(t-i))
        dx = d[:,0]+t[:,None]*DT*d[:,3]-p[:,0:1]
        dy = d[:,1]+t[:,None]*DT*d[:,4]-p[:,1:2]
        c, sn = np.cos(p[:,2:3]), np.sin(p[:,2:3])
        x, y = dx*c+dy*sn, dy*c-dx*sn
        mid = np.full(len(i),np.inf)
        for cx,cy,hx,hy in PARTS[body]:
            disk = np.hypot(np.maximum(abs(x-cx)-hx,0),np.maximum(abs(y-cy)-hy,0))-d[:,2]
            mx = abs(p[:,0:1]+cx*c-cy*sn)+hx*abs(c)+hy*abs(sn)
            my = abs(p[:,1:2]+cx*sn+cy*c)+hx*abs(sn)+hy*abs(c)
            mid = np.minimum(mid,np.minimum(disk.min(1),6.2-np.maximum(mx,my)[:,0]))
        left, dl, dr = np.r_[left,t], np.r_[dl,mid], np.r_[mid,dr]
    return "uncertain"


def verdict(scene, st, u, fn, g, a):
    n, lo, hi = a["n"], a["lo"], a["hi"]
    assert 1 <= n < len(st) and 0 <= lo <= hi and hi-lo < .001
    dist = fn(g[0])[:n*N+1]
    raw = dist.min(1)
    k = int(raw.argmin())
    gmin = max(0., float(raw[k]))
    assert lo-1e-9 <= gmin <= hi+1e-9, (g,lo,gmin,hi)
    assert raw[:(n-1)*N+1].min() > 0
    hit = gmin == 0.
    # Centre rate <= 1+.15*(1.5+1.2)/2; angular displacement adds <= .59*1.2;
    # obstacle speed <= .51, so 2.43 bounds the total relative speed.
    lb = max(0., gmin-2.43*DT/(2*N)-1e-8)
    goal = np.linalg.norm(st[:n+1,:2]-scene["goal"],axis=1) <= .30
    assert not goal[:-1].any() and (goal[-1] or hit or n == 80)
    assert hit == (hi == 0.)
    # Leave thresholds within the uniform enclosure explicitly undecided.
    boundary = (not hit and lb == 0.) or (goal[-1] and lb < .025 <= gmin)
    label = ("collision" if hit else "timeout" if not goal[-1] else
             "strict" if lb >= .025 else "low_margin")
    if not boundary:
        assert a["outcome"] == label, (a, label)
    expected = ("collision" if hit else "unresolved" if lo == 0. else "timeout"
                if not goal[-1] else "strict" if lo >= .025 else "low_margin")
    assert a["outcome"] == expected
    tight = refine(scene,g[0],st,u,raw) if boundary else None
    if tight=="contact":
        assert expected == "unresolved"
    if tight=="below" and expected=="strict":
        raise ValueError("Contradicted strict lower bound")
    k = int(np.argmax(raw<=0.)) if hit else k
    j = int(dist[k].argmin())
    obj = ("wall" if j == len(scene["disks"]) else "moving" if any(scene["disks"][j][3:]) else "post")
    return dict(outcome=expected, n=n, nodes=n*N+1, dense=gmin, lower=lb, near=bool(boundary),
                threshold=bool((lo < .025 <= hi) or (lo == 0. and not hit)), obj=obj,
                time=k*DT/N, width=hi-lo, refined=tight)


def audit_file(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    rec = data["record"]
    assert data["sha256"] == digest(rec) and rec["id"]["lock"] == LOCK
    seed, key = rec["id"]["seed"], rec["id"]["key"]
    assert path.name == f"C{seed}_{key}.json.gz" and seed in M["seeds"]
    scene = M["maps"][key]
    assert digest([C, scene]) == M["scene_hashes"][key]
    assert set(rec["runs"]) == set(PARTS)
    checks, error = {}, 0.
    for render, run in rec["runs"].items():
        st, u = np.array(run["states"]), np.array(run["commands"])
        fn, err = dense(scene, st, u)
        error = max(err, error)
        assert max(a["n"] for a in run["scores"].values()) == len(u)
        if render in "TFL":
            cf = np.array(run["cf_B"])
            assert cf.shape == u.shape and np.max(abs(cf)) <= 1
            assert np.array_equal(cf[0], rec["runs"]["B"]["commands"][0])
        for g,a in run["scores"].items():
            assert g[1] == render and g not in checks
            checks[g] = verdict(scene, st, u, fn, g, a)
    assert set(checks)==set(M["groups"])
    return dict(seed=seed, key=key, scores=checks, replay=error, sha256=data["sha256"])


def witness(key):
    scene = M["maps"][key]
    r = M["reference"][key]
    u = np.array(r["commands"])
    st = [np.array(scene["initial"])]
    for a in u:
        st.append(MODEL.step(st[-1], a, DT))
    st = np.array(st)
    fn, err = dense(scene, st, u)
    a = dict(n=len(u), outcome="strict", lo=r["lower"], hi=r["upper"])
    return verdict(scene,st,u,fn,"BB",a)


def main():
    assert __debug__
    mode = sys.argv[1] if len(sys.argv)>1 else "all"
    assert mode in ("all","witness","sample")
    workers = int(sys.argv[2]) if len(sys.argv)>2 else 8
    with mp.get_context("fork").Pool(workers) as pool:
        w = pool.map(witness, sorted(M["maps"]))
        assert len(w)==144 and min(a["dense"] for a in w) >= .025
        ref = dict(n=len(w), dense_min=min(a["dense"] for a in w),
                   bracket_min=min(a["lower"] for a in M["reference"].values()),
                   near=sum(a["near"] for a in w))
        print("reference_B",ref)
        if mode=="witness":
            return
        paths = sorted((OUT/"raw").glob("*.json.gz"))
        if mode == "sample":
            paths = paths[:16]
        else:
            assert len(paths)==1152
        records = []
        for i,r in enumerate(pool.imap(audit_file,paths),1):
            records.append(r)
            if i%128 == 0:
                print("checked",i)
    scores = [a for r in records for a in r["scores"].values()]
    summary = dict(lock=LOCK, drive=sha256(DRIVE_FILE.read_bytes()).hexdigest(), numpy=np.__version__,
                   reference=ref, records=len(records), groups=len(scores), nodes=sum(a["nodes"] for a in scores),
                   max_replay_error=max(r["replay"] for r in records), max_width=max(a["width"] for a in scores),
                   near=sum(a["near"] for a in scores), threshold=sum(a["threshold"] for a in scores),
                   refined=Counter(a["refined"] for a in scores if a["refined"]),
                   outcomes=Counter(a["outcome"] for a in scores),
                   collision_objects=Counter(a["obj"] for a in scores if a["outcome"]=="collision"))
    print(summary)
    if mode=="all":
        assert len(scores)==13824
        info=dict(summary=summary, records=records)
        (OUT/"independent.json.gz").write_bytes(gzip.compress(json.dumps(info).encode(),mtime=0))


if __name__=="__main__":
    main()
