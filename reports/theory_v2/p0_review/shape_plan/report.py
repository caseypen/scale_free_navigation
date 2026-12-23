"""Derive a compact offline viewer and a plain CSV from the archived evidence."""
import csv
from io import StringIO
import numpy as np

from shape_common import HERE, OUT, canonical, digest, read
from smoke import EP, LOCK, checked, identity, manifest


def rounded(a):
    return np.asarray(a).round(6).tolist()


def main():
    lock = read(LOCK)
    audit = read(OUT/"verification.json")
    assert lock == manifest() and digest(lock) == audit["lock"]
    data = dict(groups=lock["groups"], scenes=lock["scenes"], bodies=lock["bodies"],
                config=lock["config"], runs={}, probes=[], outcomes=audit["outcomes"])
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["scene", "group", "physical", "render", "outcome", "elapsed", "lower_L",
                     "upper_L", "dense_min_L", "time_dense_min", "object", "steps",
                     "p50_input_policy_ms", "p95_input_policy_ms", "scene_hash", "record_hash"])
    for name in lock["scenes"]:
        data["runs"][name] = {}
        for group, (body, render) in lock["groups"].items():
            r = checked(EP/f"{name}_{group}.json", identity(lock, name, group))
            a = audit["scenes"][name]["audit"][group]
            gap = r["sweep"]
            assert gap["lower"]-1e-9 <= a["dense_min"] <= gap["upper"]+1e-9
            writer.writerow([name, group, body, render, r["outcome"], f'{r["elapsed"]:.2f}',
                             gap["lower"], gap["upper"], a["dense_min"], a["at"], a["object"],
                             len(r["commands"]), *np.percentile(r["ms"], [50, 95]),
                             r["id"]["scene_hash"], digest(r)])
            data["runs"][name][group] = dict(
                path=rounded(np.array(r["states"])[:, :3]), gap=rounded(gap["endpoints"]),
                lower=gap["lower"], status=r["outcome"], at=a["at"], obj=a["object"],
                moving=a["moving_visible_steps"])
    with np.load(OUT/"fields.npz") as arrays:
        for r in read(OUT/"stage0.json")["probes"]:
            k = r["probe"]
            data["probes"].append(dict(name=k, u=r["u"], hits=r["hits"], signs=r["F2_sign_changes"],
                                       T=rounded(arrays[k+"_T"][1:3]), B=rounded(arrays[k+"_B"][1:3])))
    html = (HERE/"viewer.html.in").read_text()
    assert html.count("__ARCHIVE__") == 1
    (HERE/"index.html").write_text(html.replace("__ARCHIVE__", canonical(data)))
    (OUT/"summary.csv").write_text(table.getvalue())
    print("Wrote index.html and results/summary.csv")


if __name__ == "__main__":
    main()
