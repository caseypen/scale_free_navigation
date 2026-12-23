"""Replay the full velocity and coverage matrix and retain per-episode counts."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import examples.study_p0_vel_and_coverage as v

out = Path(__file__).resolve().parent / "replay"
out.mkdir(exist_ok=True)
act = v.UnifiedScaleFreeController.act
observe = v.TrackSensor.observe
old_vel = v._vel_worker
old_cov = v._coverage_worker


def act_wrap(self, *a, **kw):
    u, s2 = act(self, *a, **kw)
    t = self.last_trace
    ctr["steps"] += 1
    ctr["s2"] += int(s2)
    ctr["recovery"] += int(t["s2_recovery"])
    ctr["rejected_final"] += int(not t["final_cert_ok"])
    ctr["executed_rejected"] += int(
        not t["final_cert_ok"] and np.array_equal(u, t["u_final"])
    )
    ctr["occ"] += int(t["occ_modified"])
    return u, s2


def observe_wrap(self, inner, scan):
    nav = observe(self, inner, scan)
    if self.packet_ticks is None:
        ctr["no_packet"] += 1
    elif self.packet_ticks > self.delay:
        ctr["older"] += 1
    else:
        ctr["nominal"] += 1
    return nav


def jobwrap(job, fun):
    global ctr
    ctr = Counter()
    r = fun(job)
    r["audit"] = dict(ctr)
    r["profile"] = str(job.get("profile"))
    r["dt"] = float(v._IR_ENV._episode.dt)
    return r


def vel(job):
    return jobwrap(job, old_vel)


def cov(job):
    return jobwrap(job, old_cov)


v.UnifiedScaleFreeController.act = act_wrap
v.TrackSensor.observe = observe_wrap
v._vel_worker = vel
v._coverage_worker = cov
orig = v.ProcessPoolExecutor


class Pool(orig):
    def map(self, fn, *a, **kw):
        with (out / (fn.__name__ + ".jsonl")).open("w") as f:
            for row in super().map(fn, *a, **kw):
                print(json.dumps(row), file=f, flush=True)
                yield row


v.ProcessPoolExecutor = Pool
if __name__ == "__main__":
    sys.argv = ["vel", "--out", str(out), "--workers", "10"]
    v.main()
    print(
        "matches summary",
        json.loads((out / "summary.json").read_text())
        == json.loads(Path("runs/theory_v2/p0_vel_cov/summary.json").read_text()),
    )
