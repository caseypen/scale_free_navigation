#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
P=reports/theory_v2/p0_review/shape_plan
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0
PY=${SHAPE_PYTHON:-/home/pengchen/miniconda3/envs/mppi/bin/python}
for stage in stage0 smoke verify report; do
    if [[ "$#" -eq 0 || "$1" == "$stage" ]]; then
        echo "== $stage =="
        "$PY" -u "$P/$stage.py"
    fi
done
if [[ "$#" -gt 0 && ! "$1" =~ ^(stage0|smoke|verify|report)$ ]]; then
    echo "Expected stage0, smoke, verify or report" >&2
    exit 2
fi
