#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_magrobot --resume --workers 14 --out runs/study/mag_baselines --start 840000 --n 60 --courses static dynamic dynamic_goal lag large --sensors known --policies field dwa
