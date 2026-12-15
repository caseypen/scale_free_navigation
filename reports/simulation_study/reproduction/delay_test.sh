#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_actuation --resume --workers 16 --out runs/study/delay_test --start 899500 --n 24 --backend compiled --drifts load step --input-delays 1 2 --estimators stale online_delay delay_only
