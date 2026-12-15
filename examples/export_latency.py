"""Publish standalone single-core timings, kept apart from parallel throughput."""

import argparse
import csv
import gzip
import json
import os
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from examples.export_study import REPORT, STUDY, text_record

MODES = ("reference", "compiled", "rectangle")
RUNS = (
    "matched",
    "matched_cost",
    "latency_student",
    "latency_cost",
    *(f"latency_{suffix}{m}" for m in MODES for suffix in ("", "mag_")),
)


def tables(root):
    for name in RUNS:
        path = root / name
        payload = json.loads((path / "summary.json").read_text())
        # Original magnetic S2 counters were inaccurate. Use the corrected reruns.
        if "end_to_end" in payload:
            payload.pop("magrobot", None)
        meta = payload["meta"]
        if (
            len(meta["affinity"]) != 1
            or meta.get("threads", meta.get("torch_threads")) != 1
        ):
            raise ValueError(f"{name} was not measured on one core")
        if name.endswith("_cost") and not meta.get("exact_sensor"):
            raise ValueError(f"Wrong ray configuration: {name}")
        yield name + "/summary.json", text_record(payload), payload
        if "magrobot" in payload:
            continue
        data = gzip.decompress((path / "steps.csv.gz").read_bytes())
        raw = defaultdict(list)
        for row in csv.DictReader(StringIO(data.decode())):
            key = row["method"]
            if "backend" in row:
                key = row["backend"] + "/" + key
            raw[key].append(float(row["milliseconds"]))
        expected = payload.get("end_to_end", payload.get("stats"))
        if raw.keys() != expected.keys():
            raise ValueError(f"{name} methods differ")
        for k, v in raw.items():
            if (
                min(v) <= 0
                or len(v) != expected[k]["n"]
                or not np.allclose(
                    [np.mean(v), np.percentile(v, 95)],
                    [expected[k]["mean_ms"], expected[k]["p95_ms"]],
                )
            ):
                raise ValueError(f"{name} {k} raw data disagree with summary")
        yield name + "/steps.csv", data, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=STUDY)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    out = args.report / "source_data" / "timing.zip"
    tmp = out.with_suffix(".tmp")
    flat = []
    with ZipFile(tmp, "w") as z:
        for file, data, payload in tables(args.root):
            z.writestr(ZipInfo(file), data, compress_type=ZIP_DEFLATED)
            if payload:
                for category, methods in payload.items():
                    if category == "meta":
                        continue
                    for key, stats in methods.items():
                        flat.append(
                            dict(
                                run=file.split("/")[0],
                                category=category,
                                method=key,
                                **stats,
                            )
                        )
    os.replace(tmp, out)
    with (args.report / "tables" / "timing.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(k for r in flat for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(flat)
    print(len(flat), "timings", sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
