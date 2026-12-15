#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_traffic --resume --workers 14 --out runs/study/pkt_bc_clean --start 892000 --n 32 --courses gate_sync gate_empty --delays 4 --packet-mode clean --guards tube --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_traffic --resume --workers 14 --out runs/study/pkt_bc_noise --start 892000 --n 32 --courses gate_sync gate_empty --delays 4 --packet-mode noise --guards tube --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_traffic --resume --workers 14 --out runs/study/pkt_bc_loss --start 892000 --n 32 --courses gate_sync gate_empty --delays 4 --packet-mode loss --guards tube --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_traffic --resume --workers 14 --out runs/study/pkt_bc_both --start 892000 --n 32 --courses gate_sync gate_empty --delays 4 --packet-mode both --guards tube tube_x tube_const --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt --sweep 512
python -u -m examples.study_traffic --resume --workers 14 --out runs/study/pkt_bc_early --start 892000 --n 32 --courses gate_sync gate_empty --delays 0 2 --packet-mode both --guards tube tube_x tube_const --backend compiled --policies s1 --ckpt runs/study/ft_bc/s31.pt
