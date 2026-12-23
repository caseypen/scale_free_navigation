"""Reconcile all independent scores, sample neural replays and a separate paired estimator."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import json

from design import SEEDS, OUT, RESULT, GROUPS, RENDERS, digest, read, save
from trial import (locked, checked, record_path, identity, init, policy, model_file,
                   rollout, checksum)


def sample():
    m = locked()
    root = digest(m)
    init()
    results = []
    # Eight predetermined mirrored static/early/late conditions, spanning all seeds.
    for i, s in enumerate(SEEDS):
        key = f"b{[0,1,2,3,20,21,22,15][i]:02d}_{'m' if i%2 else 'p'}_" + ["static","early","late"][i%3]
        r = checked(record_path(s,key), identity(root,s,key))
        net = policy(model_file("C",s,86)).eval()
        for render in RENDERS:
            fresh = rollout(net, m["maps"][key], render)
            assert fresh==r["runs"][render], (s,key,render)
            results.append(dict(seed=s,key=key,render=render,steps=len(fresh["commands"]),
                                sha256=digest(fresh)))
        print("replayed",s,key)
    save(RESULT/"replay.json", dict(lock=root,trajectories=results),pretty=True)


def reconcile():
    m = locked()
    root = digest(m)
    primary = read(RESULT/"estimates.json")
    replay = read(RESULT/"replay.json")
    assert replay["lock"]==root==primary["lock"] and len(replay["trajectories"])==48
    result = json.loads(gzip.decompress((OUT/"independent.json.gz").read_bytes()))
    q = result["summary"]
    assert q["lock"]==root and q["groups"]==13824 and q["records"]==1152
    assert q["drive"] == checksum(Path("scale_free_nav/dynamics.py"))
    with (RESULT/"outcomes.csv").open() as f:
        table = {(int(row["seed"]),row["key"],row["group"]):row for row in csv.DictReader(f)}
    assert len(table)==13824
    near, manifest = [], {}
    for rec in result["records"]:
        s,key = rec["seed"], rec["key"]
        path = record_path(s,key)
        data = checked(path, identity(root,s,key))
        assert digest(data)==rec["sha256"] and path.name not in manifest
        manifest[path.name] = rec["sha256"]
        for g,a in rec["scores"].items():
            row = table[s,key,g]
            assert row["outcome"]==a["outcome"] and int(row["n"])==a["n"]
            assert float(row["lo"])-1e-9 <= a["dense"] <= float(row["hi"])+1e-9
            if a["near"] or a["threshold"]:
                near.append(dict(seed=s,key=key,group=g,outcome=a["outcome"],lo=float(row["lo"]),
                                 hi=float(row["hi"]),dense=a["dense"],refined=a["refined"]))
    assert len(manifest)==1152 and q["outcomes"]==Counter(row["outcome"] for row in table.values())
    # Explicitly average 1/2, 1/4, 1/4 per orientation, without using analyze.mean_cells.
    sums = Counter()
    tighten = Counter()
    for (s,key,g),row in table.items():
        w = (2 if key.endswith("_static") else 1)/1536
        sums[g] += w*(row["outcome"]=="strict")
        tighten[g] += w*(row["outcome"]=="strict")
    for r in near:
        if r["refined"]=="above" and r["outcome"]=="low_margin":
            tighten[r["group"]] += (2 if r["key"].endswith("_static") else 1)/1536
    estimates = primary["results"]["balanced"]
    for g in GROUPS:
        assert abs(sums[g]-estimates["groups"][g]["average"]["strict"])<1e-11
    for pair,vals in estimates["contrasts"].items():
        a,b = pair.split("-")
        assert abs(sums[a]-sums[b]-vals["strict"]["mean"])<1e-11
    q.update(neural_replays=len(replay["trajectories"]),neural_steps=sum(x["steps"] for x in replay["trajectories"]),
             threshold_cases=near, main_delta=sums["TT"]-sums["TB"],
             diagnostic_tightened_delta=tighten["TT"]-tighten["TB"])
    save(RESULT/"verification.json", q, pretty=True)
    (RESULT/"record_hashes.txt").write_text("".join(f"{v}  {k}\n" for k,v in sorted(manifest.items())))
    print({k:v for k,v in q.items() if k!="threshold_cases"})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task", choices=["replay","check"])
    args=parser.parse_args()
    sample() if args.task=="replay" else reconcile()
