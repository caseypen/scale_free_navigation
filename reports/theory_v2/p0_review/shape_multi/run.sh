#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
P=reports/theory_v2/p0_review/shape_multi
export PYTHONPATH=.:reports/theory_v2/p0_review/shape_plan MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset PYTHONOPTIMIZE
PY=${SHAPE_PYTHON:-$HOME/.venvs/dcsvf/bin/python}
if [[ ! -x "$PY" ]]; then PY="$HOME/miniconda3/envs/mppi/bin/python"; fi
task=$1
shift
exec "$PY" -u "$P/$task.py" "$@"
