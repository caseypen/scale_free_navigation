#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=. MPLBACKEND=Agg
module=$1
shift
exec "${P03_PYTHON:-$HOME/.venvs/dcsvf/bin/python}" -u -m "scale_free_nav.p03_main.$module" "$@"
