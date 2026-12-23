"""Compare all primary test keys and every B83 record, with a fresh environment per Zhou seed."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import examples.p03_eval_ood as e

out = Path(__file__).resolve().parent
root = Path("runs/theory_v2")
orig = e.UnifiedScaleFreeController.act


def monitored(self, *args, **kw):
    u, used = orig(self, *args, **kw)
    t = self.last_trace
    ctr["steps"] += 1
    ctr["recovery"] += int(t["s2_recovery"])
    ctr["rejected_final"] += int(not t["final_cert_ok"])
    ctr["returned_rejected"] += int(
        not t["final_cert_ok"] and np.array_equal(t["u_final"], u)
    )
    ctr["s2"] += int(used)
    return u, used


e.UnifiedScaleFreeController.act = monitored


def job(r):
    global ctr
    ctr = Counter()
    j = dict(
        r, ckpt=str(root / "p03_models" / f"ppo_{r['rep']}_s{r['train_seed']}_ema.pt")
    )
    if r["axis"].startswith("fleet"):
        new = e._fleet_p03_worker(
            dict(
                j,
                payloads=[
                    e.make_fleet_scenario(r["split"], r["course"], r["layout_seed"])
                ],
            )
        )[0]
    elif r["axis"] == "zhou_magrobot":
        new = e._zhou_p03_worker(
            dict(j, scenario=r["course"], seeds=[r["layout_seed"]])
        )[0]
    else:
        new = e._ir_p03_worker(j)
    delta = {
        k: [r.get(k), v] for k, v in new.items() if k != "p50_ms" and r.get(k) != v
    }
    return {**new, "delta": delta, "trace": dict(ctr)}


if __name__ == "__main__":
    paths = sorted((root / "p03_eval_final").glob("eval_*.jsonl"))
    rows = [json.loads(s) for p in paths for s in p.read_text().splitlines()]
    sel = [
        r
        for r in rows
        if (r["rep"] == "B" and r["train_seed"] == 83) or r["axis"] == "unseen_combo"
    ]
    print("total requested", len(sel), flush=True)
    with (
        ProcessPoolExecutor(max_workers=10, initializer=e._ir_init) as pool,
        (out / "check_eval.jsonl").open("w") as f,
    ):
        for z in pool.map(job, sel, chunksize=3):
            print(json.dumps(z), file=f, flush=True)
    print("done")
