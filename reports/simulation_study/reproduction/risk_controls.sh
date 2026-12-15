#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 14 --out runs/study/control_reflex --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --sensors tracked --policies reflex --guards none yield
python -u -m examples.study_irsim --resume --workers 14 --out runs/study/bc_safety --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --sensors tracked --policies s1 --ckpt runs/study/ft_bc/s31.pt --guards none yield
python -u -m examples.study_irsim --resume --workers 14 --out runs/study/control_blind --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --sensors visible --policies s1 --ckpt runs/study/ft_bc/s31.pt --guards none slow both
