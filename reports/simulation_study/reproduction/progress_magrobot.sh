#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_magrobot --workers 24 --transfer --start 909000 --n 64 --sensors scan_arc --courses dynamic dynamic_goal --resume --backend compiled --out runs/study/progress_magrobot_base --policies field_gate analytic_progress_gate hybrid cold
python -u -m examples.study_magrobot --workers 24 --transfer --start 909000 --n 64 --sensors scan_arc --courses dynamic dynamic_goal --resume --backend compiled --out runs/study/progress_magrobot_s31 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s31.pt
python -u -m examples.study_magrobot --workers 24 --transfer --start 909000 --n 64 --sensors scan_arc --courses dynamic dynamic_goal --resume --backend compiled --out runs/study/progress_magrobot_s47 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s47.pt
python -u -m examples.study_magrobot --workers 24 --transfer --start 909000 --n 64 --sensors scan_arc --courses dynamic dynamic_goal --resume --backend compiled --out runs/study/progress_magrobot_s83 --policies s1_gate progress_gate --ckpt runs/study/route13/field_s83.pt
