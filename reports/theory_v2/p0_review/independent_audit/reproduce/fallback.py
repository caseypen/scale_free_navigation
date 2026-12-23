"""Evaluate a zero command in the same state without changing the executed policy."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import examples.p03_eval_ood as e
from scale_free_nav.study.field_policy import verify_candidate_tier2

root = Path("runs/theory_v2")
out = Path(__file__).resolve().parent
original = e.UnifiedScaleFreeController.act


def wrapped(self, obs, drive, fp, nav, **kw):
    u, s2 = original(self, obs, drive, fp, nav, **kw)
    assert (
        self.field_kwargs == {"backup_model": "full"}
        and kw["obs_age_star"] == 0
        and not obs["grid_obs_matched"]
    )
    t = self.last_trace
    counts["steps"] += 1

    def verify(x):
        return verify_candidate_tier2(
            x,
            nav,
            drive,
            fp,
            backup_model="full",
            min_linear_command=kw["min_linear_command"],
        )

    ok, margin, _eps = verify(u)
    assert bool(t["final_cert_ok"]) == ok
    if not ok:
        assert s2 and np.array_equal(u, t["u_final"])
        counts["uncertified"] += 1
        counts["margin_nonpositive"] += int(margin <= 0)
        counts["zero_passes"] += int(verify(np.zeros(2))[0])
    return u, s2


e.UnifiedScaleFreeController.act = wrapped


def worker(r):
    global counts
    counts = Counter()
    row = e._ir_p03_worker(
        dict(r, ckpt=str(root / "p03_models" / f"ppo_C_s{r['train_seed']}_ema.pt"))
    )
    assert all(row[k] == v for k, v in r.items() if k != "p50_ms")
    return {
        "key": r["key"],
        "strict": r["strict"],
        "collision": r["collision"],
        "audit": dict(counts),
    }


if __name__ == "__main__":
    rows = [
        r
        for r in map(
            json.loads,
            (root / "p03_eval_final/eval_ppo.jsonl").read_text().splitlines(),
        )
        if r["axis"] == "unseen_combo" and r["rep"] == "C" and r["mode"] == "dual_v2"
    ]
    assert len(rows) == 216
    with (
        ProcessPoolExecutor(max_workers=8, initializer=e._ir_init) as pool,
        (out / "fallback.jsonl").open("w") as f,
    ):
        for row in pool.map(worker, rows, chunksize=3):
            print(json.dumps(row), file=f, flush=True)
    res = list(map(json.loads, (out / "fallback.jsonl").read_text().splitlines()))
    print(sum((Counter(r["audit"]) for r in res), Counter()))
    print(
        "episodes with certified zero alternate",
        sum(r["audit"].get("zero_passes", 0) > 0 for r in res),
    )
