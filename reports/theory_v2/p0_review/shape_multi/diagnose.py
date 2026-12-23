"""Post-hoc error localization, not a change to the pre-locked endpoint."""
from collections import Counter
import gzip
import json

import numpy as np
from design import RESULT, OUT, save, digest
from trial import checked, identity, record_path, locked


def main():
    m = locked()
    lockid = digest(m)
    data = json.loads(gzip.decompress((OUT/"independent.json.gz").read_bytes()))
    assert data["summary"]["lock"] == lockid
    contacts = Counter()
    timeouts = []
    comparisons = {}
    for r in data["records"]:
        seed, key = r["seed"],r["key"]
        path = record_path(seed,key)
        rec = checked(path, identity(lockid,seed,key))
        assert digest(rec)==r["sha256"]
        s = m["maps"][key]
        for g,a in r["scores"].items():
            if a["outcome"] == "collision":
                contacts[f'{g}_{s["phase"]}_{a["obj"]}'] += 1
            if a["outcome"] == "timeout":
                st = np.array(rec["runs"][g[1]]["states"][:a["n"]+1])
                t = np.linalg.norm(st[:,:2]-s["goal"],axis=1)
                timeouts.append(dict(seed=seed, key=key, group=g, final=float(t[-1]),
                                     closest=float(t.min()),
                                     path_last10=float(np.linalg.norm(np.diff(st[-11:,:2],axis=0),axis=1).sum())))
    for g in m["groups"]:
        rows = [r for r in timeouts if r["group"]==g]
        if not rows:
            continue
        comparisons[g] = dict(n=len(rows),final_median=float(np.median([r["final"] for r in rows])),
            closest_at_most_05=sum(r["closest"]<=.5 for r in rows),
            last10_path_below_01=sum(r["path_last10"]<.1 for r in rows))
    assert len(timeouts)==data["summary"]["outcomes"]["timeout"]
    assert sum(contacts.values())==data["summary"]["outcomes"]["collision"]
    save(RESULT/"failures.json",dict(lock=lockid,contacts=contacts,timeouts=comparisons),pretty=True)
    print("Timeouts", {k:comparisons[k] for k in ["LL","LB","TT","TB"]})


if __name__=="__main__":
    main()
