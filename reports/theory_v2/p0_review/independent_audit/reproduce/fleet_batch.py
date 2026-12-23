"""Replay the Fleet dual arm for B83 with 4-scenario grouping, as in the source."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import examples.p03_eval_ood as e

root = Path("runs/theory_v2")
out = Path(__file__).resolve().parent
if __name__ == "__main__":
    ps = [
        e.make_fleet_scenario(robot, sc, seed)
        for robot in ("limo", "scout")
        for sc in e.SCENARIO_NAMES
        for seed in range(960000, 960016)
    ]
    jobs = [
        {
            "ckpt": str(root / "p03_models/ppo_B_s83_ema.pt"),
            "mode": "dual_v2",
            "train_seed": 83,
            "payloads": ps[i : i + 4],
        }
        for i in range(0, len(ps), 4)
    ]
    old = {
        r["key"]: r
        for r in map(
            json.loads,
            (root / "p03_eval_final/eval_ppo_fleet.jsonl").read_text().splitlines(),
        )
        if r["mode"] == "dual_v2" and r["rep"] == "B" and r["train_seed"] == 83
    }
    with (
        ProcessPoolExecutor(max_workers=8, initializer=e._worker_init) as pool,
        (out / "fleet_batch.jsonl").open("w") as f,
    ):
        for results in pool.map(e._fleet_p03_worker, jobs):
            for r in results:
                o = old[r["key"]]
                delta = {
                    k: [o.get(k), v]
                    for k, v in r.items()
                    if k != "p50_ms" and o.get(k) != v
                }
                print(json.dumps({**r, "delta": delta}), file=f, flush=True)
