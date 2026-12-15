#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_actuation --resume --workers 6 --out runs/study/act_none --start 895000 --n 20 --backend compiled --drifts none
python -u -m examples.study_actuation --resume --workers 6 --out runs/study/act_load --start 895000 --n 20 --backend compiled --drifts load
python -u -m examples.study_actuation --resume --workers 6 --out runs/study/act_step --start 895000 --n 20 --backend compiled --drifts step
