#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_magrobot --resume --workers 14 --out runs/study/mag_v4 --start 840000 --n 60 --courses static dynamic dynamic_goal lag large --sensors known --policies s1 hybrid cold
python -u -m examples.study_magrobot --resume --workers 14 --out runs/study/mag_bc --start 840000 --n 60 --courses static dynamic dynamic_goal lag large --sensors known --policies s1 hybrid --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_magrobot --resume --workers 14 --out runs/study/mag_sense --start 840000 --n 60 --courses dynamic dynamic_goal --policies s1 hybrid cold --sensors none scan_diff
