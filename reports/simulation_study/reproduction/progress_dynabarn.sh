#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_dynabarn --workers 18 --transfer --start 910000 --n 5 --sensors velocity --barn-root ../EXACT-mppi/third_party/barn_official --resume --backend compiled --out runs/study/progress_dynabarn_base --policies field_gate analytic_progress_gate hybrid cold
python -u -m examples.study_dynabarn --workers 18 --transfer --start 910000 --n 5 --sensors velocity --barn-root ../EXACT-mppi/third_party/barn_official --resume --backend compiled --out runs/study/progress_dynabarn_s31 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s31.pt
python -u -m examples.study_dynabarn --workers 18 --transfer --start 910000 --n 5 --sensors velocity --barn-root ../EXACT-mppi/third_party/barn_official --resume --backend compiled --out runs/study/progress_dynabarn_s47 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s47.pt
python -u -m examples.study_dynabarn --workers 18 --transfer --start 910000 --n 5 --sensors velocity --barn-root ../EXACT-mppi/third_party/barn_official --resume --backend compiled --out runs/study/progress_dynabarn_s83 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s83.pt
