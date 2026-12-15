#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
# Multi-seed fine-tuning spread check (s47, s83) and mixed-distribution BC (ft_bcmix/s31)
# on the 8 route courses (820100) and 3 compositional turn courses (820200).
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc_47 --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1 hybrid --ckpt runs/study/ft_bc/s47.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc_83 --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1 hybrid --ckpt runs/study/ft_bc/s83.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bcmix_31 --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1 hybrid --ckpt runs/study/ft_bcmix/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_bc_47 --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies s1 hybrid --guards none yield --ckpt runs/study/ft_bc/s47.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_bc_83 --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies s1 hybrid --guards none yield --ckpt runs/study/ft_bc/s83.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_bcmix_31 --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies s1 hybrid --guards none yield --ckpt runs/study/ft_bcmix/s31.pt
