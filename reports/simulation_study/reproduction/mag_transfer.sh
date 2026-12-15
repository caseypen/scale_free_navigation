#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_v4 --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate field_gate
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_bc --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_p7 --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate --ckpt runs/study/pretrained/s7.pt
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_p11 --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate --ckpt runs/study/pretrained/s11.pt
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_p19 --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate --ckpt runs/study/pretrained/s19.pt
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_transfer_p23 --n 60 --start 840000 --courses static dynamic dynamic_goal lag large --sensors known --policies s1_gate --ckpt runs/study/pretrained/s23.pt
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_gatesense --start 840000 --n 60 --courses dynamic dynamic_goal --sensors none scan_diff --policies s1_gate field_gate
python -u -m examples.study_magrobot --resume --workers 16 --out runs/study/mag_uniform --start 840000 --n 60 --courses dynamic dynamic_goal --sensors scan_uniform --policies s1 hybrid cold s1_gate field_gate
