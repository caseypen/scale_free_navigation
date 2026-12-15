#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_magrobot --resume --workers 8 --out runs/study/mag_arcs --start 897000 --n 40 --courses dynamic dynamic_goal --sensors known scan_diff scan_uniform scan_odom scan_arc --policies cold hybrid field_gate --backend compiled --audit-velocity
