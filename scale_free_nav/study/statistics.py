"""Paired scene analysis with explicit clusters and frozen training replicates.

A deployment is one model/policy condition, not a new independent environment.
Confidence limits condition on the evaluated weights. The min/max across
weights and an optional crossed bootstrap are separate sensitivity measures.
"""

import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

RNG_SEED = 20261212
N_BOOT = 10000
KEY_FIELDS = ("seed", "world", "course", "split", "drift", "forward", "profile")
CHECK_FIELDS = ("scene_hash", "capability", "traffic_hash", "planner_seed")
METRICS = (
    "success",
    "collision",
    "timeout",
    "clear_success",
    "reversed",
    "s2",
    "intervention",
    "success_time",
    "time_penalty",
    "gap",
    "command_change",
    "swept_clear",
    "swept_free",
)


class Records:
    """Read a complete run from the working directory or its portable copy."""

    def __init__(self, root):
        self.root = Path(root)
        self.archives = {}
        manifest = self.root / "manifest.csv"
        if manifest.exists():
            with manifest.open() as f:
                self.archives = {r["run"]: r["archive"] for r in csv.DictReader(f)}

    @lru_cache(maxsize=24)
    def load(self, run):
        source = self.root / run
        if (source / "config.json").is_file():
            cfg = json.loads((source / "config.json").read_text())
            with (source / "episodes.jsonl").open() as stream:
                rows = [json.loads(row) for row in stream]
        elif run in self.archives:
            with (
                ZipFile(self.root / self.archives[run]) as zf,
                zf.open(run + ".jsonl") as stream,
            ):
                cfg = json.loads(next(stream))
                rows = [json.loads(row) for row in stream]
        else:
            with gzip.open(self.root / f"{run}.jsonl.gz", "rt") as stream:
                cfg = json.loads(next(stream))
                rows = [json.loads(row) for row in stream]
        if len(rows) != cfg["count"] or not rows:
            raise ValueError(f"Incomplete {run}: {len(rows)}/{cfg['count']}")
        return cfg, rows

    def select(self, run, **filters):
        rows = self.load(run)[1]
        out = [r for r in rows if all(r.get(k) == v for k, v in filters.items())]
        if not out:
            raise ValueError(f"No records for {run} {filters}")
        return out


def index(rows):
    result = {}
    for r in rows:
        key = tuple(r.get(k) for k in KEY_FIELDS)
        if key in result:
            raise ValueError(f"Duplicate trial {key}. Split conditions before pairing.")
        result[key] = r
    if not result:
        raise ValueError("Empty condition")
    return result


def check_pair(a, b):
    if a.keys() != b.keys():
        raise ValueError(f"Unmatched keys, e.g. {next(iter(a.keys() ^ b.keys()))}")
    for k, ra in a.items():
        rb = b[k]
        for f in CHECK_FIELDS:
            if f in ra and f in rb and ra[f] != rb[f]:
                raise ValueError(f"Mismatch {f}: {k}")


def metrics(r):
    is_dyna = "strict_arrival" in r
    if is_dyna:
        success, collision, timeout = (
            float(r["strict_arrival"]),
            float(r["collision"]),
            float(r["timeout"]),
        )
        gap = r["min_gap_m"]
        strict = success
        duration = r["elapsed_s"]
    else:
        success, collision, timeout = (
            float(r["outcome"] == k) for k in ("success", "collision", "timeout")
        )
        if success + collision + timeout != 1:
            raise ValueError("Unrecognized outcome")
        gap = r.get("min_gap_L", r.get("min_ray_gap_mm", np.nan))
        strict = float(success and gap >= 0.025) if "min_gap_L" in r else np.nan
        duration = r["time_star"] if "time_star" in r else r["time_s"]
    steps = r.get("steps", 1)
    if not steps > 0 or not duration > 0:
        raise ValueError("Invalid duration")
    # Secondary descriptive penalty in IR-SIM only. All studied limits <= 26 T*.
    penalty = (duration if success else 27.0) if "time_star" in r else np.nan
    if "time_star" in r and duration >= 27.0:
        raise ValueError("Penalty must exceed the longest local deadline")
    return (
        success,
        collision,
        timeout,
        strict,
        float(r["reverse_steps"] > 0) if "reverse_steps" in r else np.nan,
        r["s2_steps"] / steps
        if "s2_steps" in r
        else (
            1.0
            if is_dyna and r["policy"] == "cold"
            else r.get("s2_trigger_rate", np.nan)
        ),
        r["interventions"] / steps if "interventions" in r else np.nan,
        duration if success else np.nan,
        penalty,
        gap,
        r.get("mean_du", np.nan),
        float(success and r["swept_lo_L"] >= 0.025) if "swept_lo_L" in r else np.nan,
        float(success and r["swept_lo_L"] > 0) if "swept_lo_L" in r else np.nan,
    )


@lru_cache(maxsize=64)
def _counts(k, n_boot):
    """Integer multiplicities of cluster indices, one row per bootstrap draw."""
    rng = np.random.default_rng(RNG_SEED)
    return rng.multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)


def cluster_estimate(values, clusters, *, n_boot=N_BOOT):
    """Pooled finite-sample mean and percentile interval, resampling clusters.

    All rows sharing one scene seed (or one DynaBARN world) stay together.
    Missing conditional times drop only from the common-success estimand.
    """
    x = np.asarray(values, dtype=float).reshape(len(clusters), -1)
    _, groups = np.unique(clusters, return_inverse=True)
    k = int(groups.max()) + 1
    if np.isinf(x).any():
        raise ValueError("Infinite statistic")
    finite = np.isfinite(x)
    valid = np.bincount(groups, weights=finite.sum(axis=1), minlength=k)
    if not valid.sum():
        return None
    sums = np.bincount(groups, weights=np.nansum(x, axis=1), minlength=k)
    point = float(sums.sum() / valid.sum())
    weights = _counts(k, n_boot)
    denom = weights @ valid
    numerator = weights @ sums
    lo, hi = np.percentile(numerator[denom > 0] / denom[denom > 0], [2.5, 97.5])
    return dict(
        point=point,
        lo=float(lo),
        hi=float(hi),
        n=int(valid.sum()),
        clusters=int((valid > 0).sum()),
    )


def prefixed(key, est):
    if est is None:
        return {}
    return {
        key: est["point"],
        **{f"{key}_{sub}": est[sub] for sub in ("lo", "hi", "n", "clusters")},
    }


class Condition:
    """One column for each training replica and one row for each paired scene."""

    def __init__(self, runs):
        if not runs:
            raise ValueError("No replicates")
        maps = [index(rows) for rows in runs]
        self.example = maps[0]
        for m in maps[1:]:
            check_pair(self.example, m)
        self.keys = sorted(self.example)
        self.clusters = np.array(
            [self.example[k].get("world", k[0]) for k in self.keys]
        )
        self.x = np.array([[metrics(m[k]) for m in maps] for k in self.keys])
        self.episodes = len(self.keys) * len(maps)
        self.weights = len(maps)
        self.steps = sum(r.get("steps", 0) for rows in runs for r in rows)
        self.s2_steps = sum(r.get("s2_steps", 0) for rows in runs for r in rows)
        self.interventions = sum(
            r.get("interventions", 0) for rows in runs for r in rows
        )

    def summarize(self, *, n_boot=N_BOOT, extended=False):
        result = dict(
            scenes=len(self.keys),
            episodes=self.episodes,
            weights=self.weights,
            clusters=len(np.unique(self.clusters)),
        )
        if self.steps:
            result["s2_step_rate"] = self.s2_steps / self.steps
            if "interventions" in next(iter(self.example.values())):
                result["intervention_step_rate"] = self.interventions / self.steps
        for i, name in enumerate(METRICS):
            values = self.x[:, :, i]
            if not np.isfinite(values).any():
                continue
            if (
                name
                in (
                    "success",
                    "collision",
                    "clear_success",
                    "swept_clear",
                    "swept_free",
                )
                or extended
            ):
                result.update(
                    prefixed(
                        name, cluster_estimate(values, self.clusters, n_boot=n_boot)
                    )
                )
            else:
                result[name] = float(np.nanmean(values))
        rates = self.x[:, :, 0].mean(axis=0)
        result.update(min_weight=float(min(rates)), max_weight=float(max(rates)))
        return result

    def paired(self, other, *, n_boot=N_BOOT, aligned=True):
        """For aligned seeds use matched replicas. Otherwise cross all weights."""
        check_pair(self.example, other.example)
        if self.keys != other.keys:
            raise ValueError("Ordering mismatch")
        a, b = self.x, other.x
        if not aligned or (
            self.weights != other.weights and min(self.weights, other.weights) > 1
        ):
            a = a[:, :, None, :]
            b = b[:, None, :, :]
        diff = (a - b).reshape(len(self.keys), -1, len(METRICS))
        out = dict(
            scenes=len(self.keys),
            clusters=len(set(self.clusters)),
            replicas_a=self.weights,
            replicas_b=other.weights,
        )
        for i, name in enumerate(METRICS):
            if name in ("gap", "command_change"):
                continue
            values = diff[:, :, i]
            # For rates, average replicas within the scene. This keeps the
            # denominator a scene count even when one baseline has no ensemble.
            if np.isfinite(values).all():
                values = values.mean(axis=1)
            out.update(
                prefixed(name, cluster_estimate(values, self.clusters, n_boot=n_boot))
            )
        d = diff[:, :, 0]
        effects = d.mean(axis=0)
        out.update(
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            ties=int((d == 0).sum()),
            min_weight_delta=float(min(effects)),
            max_weight_delta=float(max(effects)),
        )
        # Sensitivity to selecting training seeds. If both ensembles have
        # independent draws, a joint bootstrap must not pair their columns.
        if (
            aligned
            and d.shape[1] > 1
            and (self.weights == other.weights or min(self.weights, other.weights) == 1)
        ):
            labels, inv = np.unique(self.clusters, return_inverse=True)
            agg = np.zeros((len(labels), d.shape[1]))
            np.add.at(agg, inv, d)
            counts = _counts(len(labels), n_boot)
            env_means = (counts @ agg) / (counts @ np.bincount(inv))[:, None]
            rng = np.random.default_rng(RNG_SEED + 1)
            weight_draws = rng.multinomial(
                d.shape[1], np.full(d.shape[1], 1 / d.shape[1]), size=n_boot
            )
            crossed = np.sum(env_means * weight_draws, axis=1) / d.shape[1]
            out["crossed_lo"], out["crossed_hi"] = map(
                float, np.percentile(crossed, [2.5, 97.5])
            )
            # Keep the same environment and training draws for the stronger
            # endpoint. This also exposes whether the sign changes by seed.
            swept = diff[:, :, METRICS.index("swept_clear")]
            if np.isfinite(swept).all():
                agg.fill(0)
                np.add.at(agg, inv, swept)
                env_means = (counts @ agg) / (counts @ np.bincount(inv))[:, None]
                joint = np.sum(env_means * weight_draws, axis=1) / swept.shape[1]
                out["swept_crossed_lo"], out["swept_crossed_hi"] = map(
                    float, np.percentile(joint, [2.5, 97.5])
                )
                effects = swept.mean(axis=0)
                out["swept_min_weight_delta"] = float(effects.min())
                out["swept_max_weight_delta"] = float(effects.max())
        return out
