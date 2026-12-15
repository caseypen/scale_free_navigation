#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_traffic --resume --workers 10 --out runs/study/traffic_bc --start 890000 --n 32 --courses gate_sync gate_empty --delays 0 2 4 --guards none yield slow ready cv_stop tube fixed --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
