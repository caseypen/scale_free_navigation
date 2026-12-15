#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_traffic --resume --workers 10 --out runs/study/traffic_bc_extra --start 891000 --n 20 --courses gate_short gate_double gate_slalom --delays 0 2 --guards none yield ready cv_stop tube fixed --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
