"""Exploratory 2x2x2 sensor ablation on the same 72 B4 cases, outside the frozen study.

Run with PYTHONPATH=. from the repository root. The age_closed module adapts
the controller and verifier inside worker processes. No frozen sources change.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import age_closed as live

v = live.v
MODES = ("exact_predicted", "exact_loss", "exact_jitter", "exact_repaired",
         "position_only", "position_loss", "velocity_only", "velocity_loss")
CHECKPOINT = "runs/theory_v2/rl_s1/runN_v4_nochunk_delay/s1_rl_350k_ema.pt"
ages = Counter()
timing = {}
base_check = live.check


class NoiseMask:
    """Keep the paired RNG stream. Suppress only the other measurement error."""
    def __init__(self, rng, channel):
        self.rng = rng
        self.channel = channel

    def random(self):
        return self.rng.random()

    def normal(self, *, size):
        assert size == (32, 4)
        noise = self.rng.normal(size=size)
        if self.channel == "velocity":
            noise[:, :2] = 0.
        else:
            assert self.channel == "position"
            noise[:, 2:] = 0.
        return noise


class LoggedSensor(live.Sensor):
    def __init__(self, kind, delay, seed):
        if kind not in MODES[4:]:
            super().__init__(kind, delay, seed)
        else:
            channel, loss = kind.split("_")
            super().__init__("exact_repaired" if loss == "loss" else "exact_jitter", delay, seed)
            self.rng = NoiseMask(self.rng, channel)

    def observe(self, inner, scan):
        nav = super().observe(inner, scan)
        ticks = self.packet_ticks
        timing.update(dt_star=float(inner.dt), period_s=float(inner.simulator.step_time))
        assert inner.command_delay_steps == 0
        assert live.age == (ticks or 0) * inner.dt
        ages["scan_only" if ticks is None else str(ticks)] += 1
        if ticks is not None and not len(self.received):
            ages["empty_track_packet"] += 1
        return nav


def verified(ctrl, act, nav, model, fp, mv, kwargs):
    assert ctrl.field_kwargs["obs_packet_age"] == ctrl.mppi.cfg.obs_packet_age == live.age
    result = base_check(ctrl, act, nav, model, fp, mv, kwargs)
    timing.update(last_step_certified=not bool(result[1]))
    return result


def init():
    v._init_worker()
    live.Sensor = LoggedSensor
    live.check = verified


def run(job):
    ages.clear()
    timing.clear()
    row = live.run(job)
    assert sum(ages[str(i)] for i in range(2, 7)) + ages["scan_only"] == row["steps"]
    assert row["cert_mismatches"] == row["zero_alt_on_uncertified"] == 0
    return dict(row, ages=dict(ages), **timing)


def cases():
    for i, seed in enumerate(range(735000, 735008)):
        for split in v.HOLDOUTS:
            for course in ("fast_cut_in", "dyna_barn", "gate_sync"):
                profile = tuple(v.PROFILES)[i % len(v.PROFILES)] if course == "gate_sync" else None
                for mode in MODES:
                    yield dict(bucket=mode, split=split, course=course, sensor=mode,
                               delay=2, profile=profile, seed=seed, ckpt=CHECKPOINT)


def summarize(rows):
    paired = {}
    for r in rows:
        key = r["split"], r["course"], r["layout_seed"]
        block = paired.setdefault(key, {})
        assert r["group"] not in block
        block[r["group"]] = r
    assert len(paired) == 72 and all(set(b) == set(MODES) for b in paired.values())
    assert all(len({(r["period_s"], r["dt_star"]) for r in b.values()}) == 1
               for b in paired.values())
    summaries = v._summarize(rows)
    for mode in MODES:
        sub = [r for r in rows if r["group"] == mode]
        s = summaries[sub[0]["suite"] + "|" + mode]
        print(mode, {k: s[k] for k in ("episodes", "strict", "certified_strict", "collisions",
                                      "total_steps", "uncertified_steps", "episodes_with_uncertified")})
        print("ticks", dict(sorted(sum((Counter(r["ages"]) for r in sub), Counter()).items())))
        print("collisions with final command certified",
              sum(r["last_step_certified"] and r["collision"] for r in sub))
        if mode == "exact_repaired":
            assert (s["strict"], s["certified_strict"], s["collisions"],
                    s["total_steps"], s["uncertified_steps"]) == (64, 22, 4, 5428, 692)
    for left, right in ((0, 1), (2, 3), (0, 2), (1, 3),
                        (0, 4), (1, 5), (0, 6), (1, 7), (4, 2), (5, 3), (6, 2), (7, 3)):
        changes = {}
        for metric in ("strict", "certified_strict", "collision"):
            deltas = Counter(block[MODES[right]][metric] - block[MODES[left]][metric]
                             for block in paired.values())
            changes[metric] = (deltas[-1], deltas[1])
        print(MODES[left], "to", MODES[right], "(1 to 0, 0 to 1)", changes)
    print("actual simulator period [s]", min(r["period_s"] for r in rows),
          max(r["period_s"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-base", type=Path,
                        help="Use the first four conditions from a previous run.")
    args = parser.parse_args()
    index = {}
    if args.reuse_base:
        for line in args.reuse_base.read_text().splitlines():
            record = json.loads(line)
            if record["group"] in MODES[:4]:
                key = record["layout_seed"], record["split"], record["course"], record["group"]
                assert key not in index
                index[key] = record
        assert len(index) == 288
    def jobkey(job):
        return job["seed"], job["split"], job["course"], job["bucket"]
    jobs = [job for job in cases() if jobkey(job) not in index]
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        index.update(zip(map(jobkey, jobs), pool.map(run, jobs), strict=True))
    results = [index[jobkey(job)] for job in cases()]
    summarize(results)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in results))
