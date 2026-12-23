"""Read the BC and PPO reset logs. Detect L rings after dropping collinear points."""
import numpy as np
from check_training_shapes import retained, resets, shoulder
from design import SEEDS, RESULT, read, save, OLD


def identify(vertices):
    step = shoulder(vertices)
    if step:
        return ("F" if step[0]=="front" else "T"), step[1], 0.
    p = np.asarray(vertices).round(8)
    if len(p)<6:
        return None
    e = np.roll(p,-1,axis=0)-p
    if np.min(abs(e),axis=1).max()>1e-7:
        return None
    prev = np.roll(e,1,axis=0)
    p = p[abs(prev[:,0]*e[:,1]-e[:,0]*prev[:,1])>1e-9]
    if len(p)!=6:
        return None
    x = np.unique(p[:,0])
    y = np.unique(p[:,1])
    if len(x)!=3 or len(y)!=3 or x[0]!=-.5 or x[-1]!=.5:
        return None
    h = [np.ptp(p[p[:,0]==edge,1]) for edge in x[::2]]
    if not np.isclose(max(h),np.ptp(y)):
        return None
    return "L", float(x[1]+.5 if h[0]>h[1] else .5-x[1]), float((y[0]+y[-1])/2)


def count(items):
    rows, stats = 0, {}
    for row in items:
        rows += 1
        k = identify(row["vertices"])
        if k:
            key, thick, offset = k
            stats.setdefault(key,[]).append((thick, offset))
    out = {"records":rows}
    for key, vals in stats.items():
        width, off = np.array(vals).T
        out[key] = dict(count=len(width), min_depth=float(width.min()), max_depth=float(width.max()),
                        at_most_02=int((width<=.20000001).sum()), centered=int((abs(off)<1e-7).sum()))
    return out


def main():
    old = read(OLD/"training_shapes.json")
    bc = count(retained())
    by_seed = {f"C{s}": count(resets(f"C{s}")) for s in SEEDS}
    for a, b in [(bc, old["retained_bc_episodes"])]+[(v, old["ppo_c_by_run"][k]) for k,v in by_seed.items()]:
        assert a["records"]==b["records"]
        assert (a["F"]["count"],a["T"]["count"]) == (b["front"], b["rear"])
    ppo = count(row for s in SEEDS for row in resets(f"C{s}"))
    save(RESULT/"training.json", dict(bc=bc,ppo=ppo,by_seed=by_seed),pretty=True)
    print(bc,ppo)


if __name__=="__main__":
    main()
