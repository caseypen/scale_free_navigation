#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_dynabarn --resume --workers 16 --out runs/study/dense_dyna --barn-root ../EXACT-mppi/third_party/barn_official --start 898000 --n 5 --sensors velocity --policies cold hybrid s1_gate field_gate s1_dense field_dense --backend compiled
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/dense_mag --start 898000 --n 40 --sensors known --courses dynamic dynamic_goal --policies cold hybrid s1_gate field_gate s1_dense field_dense --backend compiled
