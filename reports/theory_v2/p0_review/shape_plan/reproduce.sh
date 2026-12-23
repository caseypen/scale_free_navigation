#!/usr/bin/env bash
# Fresh rerun in a temporary directory, leaving every archived record untouched.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
P=reports/theory_v2/p0_review/shape_plan
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0
PY=${SHAPE_PYTHON:-/home/pengchen/miniconda3/envs/mppi/bin/python}
"$PY" -u - "$P" <<'PYTHON'
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys

assert __debug__
src = Path(sys.argv[1])
with TemporaryDirectory(prefix="shape-replay-") as tmp:
    dst = Path(tmp)
    for path in [*src.glob("*.py"), src/"run.sh", src/"viewer.html.in"]:
        shutil.copy(path, dst)
    for task in ["stage0", "smoke", "verify", "report"]:
        subprocess.run([sys.executable, "-u", str(dst/(task+".py"))], check=True)
    for f in ["results/stage0.json", "results/fields.npz", "results/lock.json",
              "results/verification.json", "index.html"]:
        assert (src/f).read_bytes() == (dst/f).read_bytes(), f
    files = sorted((src/"results/episodes").glob("*.json"))
    assert len(files) == 40
    for path in files:
        records = [json.loads(x.read_bytes())["record"] for x in (path, dst/path.relative_to(src))]
        for r in records:
            r.pop("ms")
        assert records[0] == records[1], path
    print("PASS fresh run, matching geometry, fields, lock, verification and HTML.")
    print("40/40 records identical after excluding wall-clock timings.")
PYTHON
