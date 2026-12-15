#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 23 --out runs/study/id_bc --start 830000 --n 24 --courses braking_turn fast_cut_in gate_double right_angle crossing gate_short --sensors tracked --drifts none load step --estimators stale mean quantile prior true probe --policies s1 --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 23 --out runs/study/id_flow --start 830000 --n 24 --courses braking_turn fast_cut_in gate_double right_angle crossing gate_short --sensors tracked --drifts none load step --estimators stale mean quantile prior true probe --policies hybrid
