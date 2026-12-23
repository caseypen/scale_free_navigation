#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT:$ROOT/reports/theory_v2/p0_review/shape_narrow"
export MPLBACKEND=Agg
PY="${SHAPE_PYTHON:-$HOME/.venvs/dcsvf/bin/python}"
if [ ! -x "$PY" ]; then
    PY="/home/pengchen/miniconda3/envs/mppi/bin/python"
fi
mod="$1"
shift
exec "$PY" -u "$ROOT/reports/theory_v2/p0_review/shape_narrow/${mod}.py" "$@"
