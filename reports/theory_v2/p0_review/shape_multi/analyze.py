"""Crossed seed x layout bootstrap. All paired weights fixed before rollouts."""
from collections import Counter
from io import StringIO
import csv
import numpy as np
from design import (PARAM, SEEDS, GROUPS, DT, PHASES, RESULT, OUT, RENDERS, FAMILIES,
                    digest, save)
from trial import locked, record_path, identity, checked

WEIGHTS = {"balanced": [.5, .25, .25], "static": [1., 0., 0.],
           "hybrid": [0., .5, .5], "early": [0., 1., 0.], "late": [0., 0., 1.]}
PAIRS = [(k+k, k+"B") for k in "TFL"] + [("BB", "B"+k) for k in "TFL"] + [
    (k+k, b+b) for k in "TFL" for b in "BER"] + [("TT","FF"), ("TT","LL"), ("FF","LL")]
N = 30000
RNG = 2026122303
OUTCOMES = ["strict", "collision", "low_margin", "timeout", "unresolved"]
CF = ["changed", "large", "abs_v", "abs_w", "turn_flip"]


def bootstrap():
    rng = np.random.default_rng(RNG)
    seeds = rng.multinomial(8, [1/8]*8, size=N)/8
    blocks = np.zeros((N,24))
    for j in range(4):
        blocks[:, j::4] = rng.multinomial(6, [1/6]*6, size=N)/24
    samples = (seeds[:, :, None]*blocks[:, None, :]).reshape(N,-1)
    assert np.allclose(samples.sum(1), 1.)
    return samples


def intervention(u, cf):
    d = abs(u-cf)
    tip = d.max(axis=1)
    flip = (u[:,1]*cf[:,1]<0) & (np.minimum(abs(u[:,1]),abs(cf[:,1]))>.05)
    return dict(changed=float(np.mean(tip>1e-6)), large=float(np.mean(tip>.05)),
                abs_v=float(d[:,0].mean()), abs_w=float(d[:,1].mean()),
                turn_flip=float(flip.mean()))


def extract(lock):
    h = digest(lock)
    rows = []
    for key, s in sorted(lock["maps"].items()):
        assert lock["scene_hashes"][key] == digest([PARAM,s])
        for seed in SEEDS:
            r = checked(record_path(seed,key), identity(h, seed, key))
            for name, run in r["runs"].items():
                assert set(run["scores"]) == {g for g in GROUPS if g[1] == name}
                for g, a in run["scores"].items():
                    cf = {}
                    if g in ("TT","FF","LL"):
                        n = a["n"]
                        cf = intervention(np.array(run["commands"][:n]), np.array(run["cf_B"][:n]))
                    rows.append(dict(seed=seed, key=key, block=s["block"], family=s["family"],
                                     mirror=s["mirror"], phase=s["phase"], group=g, **a, **cf))
    assert len(rows) == 13824
    return rows


def mean_cells(a, weights):
    # Mirror first, then combine static and two hybrid clocks as specified.
    return np.average(a.mean(axis=2), axis=2, weights=weights)


def analyze(rows):
    boot = bootstrap()
    metrics = OUTCOMES+["lo","elapsed"]+CF
    a = {g: {m: np.full((8,24,2,3), np.nan) for m in metrics} for g in GROUPS}
    for row in rows:
        i = (SEEDS.index(row["seed"]), row["block"], int(row["mirror"]<0), PHASES.index(row["phase"]))
        assert row["family"] == FAMILIES[i[1]%4] and row["outcome"] in OUTCOMES
        data = a[row["group"]]
        assert np.isnan(data["lo"][i])
        for label in OUTCOMES:
            data[label][i] = int(row["outcome"] == label)
        data["lo"][i], data["elapsed"][i] = row["lo"], DT*row["n"]
        for m in CF:
            if m in row:
                data[m][i] = row[m]
    assert all(np.isfinite(d["lo"]).all() for d in a.values())
    summaries = {}
    for subset, weights in WEIGHTS.items():
        mask = np.array(weights)>0
        groups, contrasts = {}, {}
        for g, values in a.items():
            avg = {m: float(mean_cells(x,weights).mean()) for m,x in values.items()
                   if np.isfinite(x).all() and m != "elapsed"}
            counts = {m: int(values[m][:,:,:,mask].sum()) for m in OUTCOMES}
            groups[g] = dict(average=avg, counts=counts, n=sum(counts.values()))
        for left, right in PAIRS:
            x, y = a[left], a[right]
            delta = {}
            for m in ("strict","collision","lo"):
                paired = mean_cells(x[m]-y[m], weights)
                draws = boot @ paired.ravel()
                delta[m] = dict(mean=float(paired.mean()), ci=np.quantile(draws,[.025,.975]).tolist(),
                                seeds=paired.mean(axis=1).tolist(),
                                families={k: float(paired[:,j::4].mean()) for j,k in enumerate(FAMILIES)})
            ok = x["strict"]*y["strict"]
            n = int(ok[:,:,:,mask].sum())
            delay = mean_cells(ok*(x["elapsed"]-y["elapsed"]), weights).sum()
            diff = x["strict"][:,:,:,mask]-y["strict"][:,:,:,mask]
            delta.update(both=n, time_delta=float(delay/mean_cells(ok,weights).sum()) if n else None,
                         wins=int((diff>0).sum()), losses=int((diff<0).sum()))
            contrasts[left+"-"+right] = delta
        summaries[subset] = dict(groups=groups, contrasts=contrasts)
    return summaries


def main():
    lock = locked()
    assert len(list((OUT/"raw").glob("*.json.gz"))) == 1152
    rows = extract(lock)
    summary = analyze(rows)
    s = StringIO()
    cols = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(s, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (RESULT/"outcomes.csv").write_text(s.getvalue())
    save(RESULT/"estimates.json", dict(lock=digest(lock), bootstrap=N, seed=RNG,
                                      weights=WEIGHTS, results=summary), pretty=True)
    print(Counter(row["outcome"] for row in rows))
    print("TT-TB balanced", summary["balanced"]["contrasts"]["TT-TB"])


if __name__ == "__main__":
    main()
