#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_v4 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate field_gate
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_bc --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_p7 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate --ckpt runs/study/pretrained/s7.pt
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_p11 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate --ckpt runs/study/pretrained/s11.pt
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_p19 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate --ckpt runs/study/pretrained/s19.pt
python -u -m examples.study_dynabarn --resume --workers 12 --out runs/study/dyna_transfer_p23 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --sensors velocity --policies s1_gate --ckpt runs/study/pretrained/s23.pt
