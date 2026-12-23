"""Use the original 8-seed grouping for Zhou rather than recreating the environment at every reset."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import examples.p03_eval_ood as e

root = Path("runs/theory_v2")
out = Path(__file__).resolve().parent


def run():
    jobs = [
        {
            "ckpt": str(root / "p03_models/ppo_B_s83_ema.pt"),
            "mode": m,
            "train_seed": 83,
            "scenario": sc,
            "seeds": list(range(s, s + 8)),
        }
        for m in ["pure_s1", "dual_v2"]
        for sc in e.STRESS_SUITE
        for s in [930000, 930008]
    ]
    rows = map(
        json.loads, (root / "p03_eval_final/eval_ppo.jsonl").read_text().splitlines()
    )
    old = {
        (r["mode"], r["key"]): r
        for r in rows
        if r["axis"] == "zhou_magrobot" and r["rep"] == "B" and r["train_seed"] == 83
    }
    with (
        ProcessPoolExecutor(max_workers=10, initializer=e._worker_init) as pool,
        (out / "batched.jsonl").open("w") as f,
    ):
        for results in pool.map(e._zhou_p03_worker, jobs):
            for r in results:
                o = old[r["mode"], r["key"]]
                delta = {
                    k: [o.get(k), v]
                    for k, v in r.items()
                    if k != "p50_ms" and o.get(k) != v
                }
                print(json.dumps({**r, "delta": delta}), file=f, flush=True)


if __name__ == "__main__":
    run()
