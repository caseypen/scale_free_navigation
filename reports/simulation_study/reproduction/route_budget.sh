#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_std --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies cold s1 warm hybrid
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_low --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies cold warm hybrid --samples 24 --iterations 1
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1 hybrid --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc_low --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies warm hybrid --samples 24 --iterations 1 --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_standard --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies cold hybrid s1 --guards none yield
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_bc --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies s1 hybrid --guards none yield --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_reflex --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies reflex --guards none yield
