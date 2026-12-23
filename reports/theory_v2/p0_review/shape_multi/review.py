"""Read-only checks using the archived CSV, independent of the simulator and weights."""
import csv
import json
from pathlib import Path
import hashlib
import numpy as np

BASE = Path(__file__).resolve().parent
RES = BASE/"results"


def load(name):
    return json.loads((RES/name).read_text())


def main():
    assert __debug__
    lock = load("lock.json")
    estimates, audit = load("estimates.json"), load("verification.json")
    canonical = json.dumps(lock, sort_keys=True, separators=(",",":"), allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest()==estimates["lock"]==audit["lock"]
    for name, value in lock["provenance"]["code"].items():
        p = BASE.parent/name if name.startswith("shape_plan/") else BASE/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==value, p
    with (RES/"outcomes.csv").open() as f:
        rows = list(csv.DictReader(f))
    table = {(int(r["seed"]),r["key"],r["group"]):r for r in rows}
    assert len(table)==len(rows)==13824 and len(lock["maps"])==144
    assert len((RES/"record_hashes.txt").read_text().splitlines())==1152
    seed = lock["seeds"]
    mo = ["static","early","late"]
    a = {g:np.full((8,24,2,3),np.nan) for g in lock["groups"]}
    for (s,k,g),r in table.items():
        scene = lock["maps"][k]
        for key in ["block","family","mirror","phase"]:
            assert str(scene[key]) == r[key]
        assert 0 <= float(r["lo"]) <= float(r["hi"])
        assert r["outcome"]!="strict" or float(r["lo"]) >= .025
        a[g][seed.index(s),int(r["block"]),int(r["mirror"]=="1"),mo.index(r["phase"])]=r["outcome"]=="strict"
    rng = np.random.default_rng(2026122303)
    u = rng.multinomial(8,[1/8]*8,size=30000)
    b = np.stack([rng.multinomial(6,[1/6]*6,size=30000) for _ in range(4)],axis=2).reshape(-1,24)
    for mode, v in estimates["results"].items():
        weights = {"balanced":[2,1,1], "static":[1,0,0], "hybrid":[0,1,1],
                   "early":[0,1,0],"late":[0,0,1]}[mode]
        rates = {k:np.average(z,axis=-1,weights=weights).mean(axis=2) for k,z in a.items()}
        for g, rate in rates.items():
            assert abs(rate.mean()-v["groups"][g]["average"]["strict"])<1e-11
        for label, comp in v["contrasts"].items():
            l,r=label.split("-")
            diff = rates[l]-rates[r]
            assert np.allclose(diff.mean(1), comp["strict"]["seeds"],atol=1e-11,rtol=0)
            draws = ((u@diff)*b).sum(1)/192
            assert np.allclose(np.percentile(draws,[2.5,97.5]),comp["strict"]["ci"],atol=1e-11,rtol=0)
    print("PASS 13,824 rows, locked analysis and all 90 strict-arrival contrast intervals")


if __name__=="__main__":
    main()
