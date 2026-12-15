#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_dynabarn --resume --workers 5 --out runs/study/dyna_bound --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --policies hybrid --sensors oracle velocity positions
python -u -m examples.study_dynabarn --resume --workers 5 --out runs/study/dyna_main --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --policies s1 cold --sensors velocity
python -u -m examples.study_dynabarn --resume --workers 5 --out runs/study/dyna_bc --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 5 --policies hybrid --sensors velocity --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_dynabarn --resume --workers 5 --out runs/study/dyna_bc_s1 --barn-root ../EXACT-mppi/third_party/barn_official --start 850000 --n 1 --policies s1 --sensors velocity --ckpt runs/study/ft_bc/s31.pt
