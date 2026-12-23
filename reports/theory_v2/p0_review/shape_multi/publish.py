"""Offline paired-effect figure, deterministic examples, and tabular estimates."""
from io import StringIO
import csv
import math
import numpy as np
from design import HOME, RESULT, LOCK, GROUPS, SEEDS, PHASES, read, digest
from trial import checked, identity, record_path, locked, save

MODES = ("balanced", "static", "hybrid", "early", "late")
LABEL = dict(balanced="两域等权", static="静态", hybrid="Hybrid", early="早到", late="晚到")
SHAPE = dict(T="后横梁 T", F="前横梁 T", L="L 形")
COLOR = dict(T="#007466", F="#3255ad", L="#8b4c8c")


def select_cases(m, data):
    # One example per direction for each phase and shape. Selection is illustrative.
    out = {}
    root = digest(m)
    for r in "TFL":
        for phase in PHASES:
            for label,good,bad in [("win",r+r,r+"B"),("loss",r+"B",r+r)]:
                keys = [(s,k) for s in SEEDS for k in sorted(m["maps"])
                        if k.endswith("_"+phase) and data[s,k,good]=="strict" and data[s,k,bad]!="strict"]
                if not keys:
                    continue
                s,k = keys[0]
                runs = checked(record_path(s,k),identity(root,s,k))["runs"]
                sides = []
                for g in (r+r,r+"B"):
                    run = runs[g[1]]
                    a = run["scores"][g]
                    p = np.array(run["states"][:a["n"]+1])
                    sides.append(dict(a, group=g, path=p[:,:3].round(5).tolist()))
                out[r+"_"+phase+"_"+label] = dict(seed=s, key=k, scene=m["maps"][k],
                                                   sides=sides, count=len(keys))
    return out


def effect_svg(d):
    chosen = MODES[:3]
    values = [v for mode in chosen for r in "TFL"
              for v in d[mode]["contrasts"][r+r+"-"+r+"B"]["strict"]["ci"]]
    limit = max(2,math.ceil(max(abs(x) for x in values)*100))
    sx = lambda v: 480+200*(100*v/limit)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 540" role="img">',
           '<title>Strict arrival, exact minus box, with 95% paired bootstrap intervals</title>',
           '<rect width="980" height="540" fill="#f8fafb" rx="16"/>',
           '<g font-family="Arial, sans-serif" fill="#17364c" font-size="16">',
           '<text x="32" y="38" font-size="22" font-weight="bold">Strict arrival · exact contour minus bounding box</text>',
           '<text x="32" y="66" fill="#526b7d">Same physical body and policy. Paired differences in percentage points (95% bootstrap intervals).</text>']
    for i in [-1, -.5, 0, .5, 1]:
        x = sx(i*limit/100)
        color = "#6c8395" if i==0 else "#d8e2e7"
        svg.extend([f'<path d="M{x} 106V478" stroke="{color}" stroke-width="1.4"/>',
                    f'<text x="{x}" y="97" text-anchor="middle">{i*limit:g}</text>'])
    for j,mode in enumerate(chosen):
        y = 120+j*126
        name = ["Balanced","Static","Hybrid"][j]
        svg.append(f'<text x="32" y="{y+46}" font-weight="bold">{name}</text>')
        for i,r in enumerate("TFL"):
            cy = y+9+i*34
            v = d[mode]["contrasts"][r+r+"-"+r+"B"]["strict"]
            lo,hi = v["ci"]
            txt = f'{v["mean"]*100:+.2f}   [{lo*100:+.2f}, {hi*100:+.2f}]'
            kind = ["Rear T","Front T","L shape"][i]
            svg.extend([f'<text fill="{COLOR[r]}" x="140" y="{cy+6}">{kind}</text>',
                f'<path stroke="{COLOR[r]}" stroke-width="3" d="M{sx(lo)} {cy}H{sx(hi)}"/>',
                f'<circle cx="{sx(v["mean"])}" cy="{cy}" r="6" fill="{COLOR[r]}"/>',
                f'<text x="722" y="{cy+6}">{txt}</text>'])
        if j<2:
            svg.append(f'<path d="M26 {y+105}H952" stroke="#d8e2e7"/>')
    svg.append('<text x="32" y="515" fill="#526b7d">8 seeds × 24 layout blocks. Balanced gives 50% weight each to static and hybrid conditions.</text></g></svg>')
    return "\n".join(svg)


def export():
    m = locked()
    est = read(RESULT/"estimates.json")
    check = read(RESULT/"verification.json")
    assert est["lock"]==check["lock"]==digest(m)
    with (RESULT/"outcomes.csv").open() as f:
        data = {(int(row["seed"]),row["key"],row["group"]):row["outcome"] for row in csv.DictReader(f)}
    assert len(data)==13824
    d = est["results"]
    out = StringIO()
    wr = csv.writer(out,lineterminator="\n")
    wr.writerow(["mode","contrast","measure","estimate","ci025","ci975","strict_wins","strict_losses",
                 "both_strict","conditional_time_delta"])
    for mode in MODES:
        for pair,a in d[mode]["contrasts"].items():
            for k in ("strict","collision","lo"):
                v = a[k]
                wr.writerow([mode,pair,k,v["mean"],*v["ci"],a["wins"],a["losses"],a["both"],a["time_delta"]])
    (RESULT/"contrasts.csv").write_text(out.getvalue())
    (HOME/"effects.svg").write_text(effect_svg(d)+"\n")
    cases = select_cases(m,data)
    save(RESULT/"examples.json",cases)
    def compact(x):
        if isinstance(x,float):
            return round(x,7)
        if isinstance(x,dict):
            return {k:compact(v) for k,v in x.items()}
        if isinstance(x,list):
            return [compact(v) for v in x]
        return x
    payload = dict(bodies=m["bodies"],groups=GROUPS,labels=LABEL,shapes=SHAPE,examples=cases,
                   stats=d,seeds=SEEDS,verified=check["groups"],near=check["threshold"])
    import json
    template = (HOME/"viewer.html.in").read_text()
    assert template.count("__DATA__")==1
    (HOME/"index.html").write_text(template.replace("__DATA__",json.dumps(compact(payload),
                                  ensure_ascii=False,allow_nan=False,separators=(",",":"))))
    print(len(cases),"illustrative paired cases")


if __name__=="__main__":
    export()
