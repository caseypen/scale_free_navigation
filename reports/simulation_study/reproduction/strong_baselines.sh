#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
# Independent held-out evaluation of frozen non-learning baselines (field, field_gate, dwa)
# and zero-latent / field-gated neural variants on the exact paired grids of 810000, 820100, 820200.

# 1. Nine crossing gates (810000, n=20, visible + tracked)
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/base_cross --start 810000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies field dwa mode mean16
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/base_cross_gate_flow --start 810000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies field_gate s1_gate
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/base_cross_gate_bc --start 810000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies s1_gate --ckpt runs/study/ft_bc/s31.pt

# 2. Eight standard route courses (820100, n=36, visible)
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_base --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies field dwa mode mean16
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_gate_std --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies field_gate s1_gate
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_gate_low --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies field_gate s1_gate --samples 24 --iterations 1
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc_gate_std --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/route_bc_gate_low --start 820100 --n 36 --courses right_angle braking_turn diagonal_pass barn_static dyna_barn dyna_barn_mixed fast_cut_in crossing --sensors visible --policies s1_gate --samples 24 --iterations 1 --ckpt runs/study/ft_bc/s31.pt

# 3. Three compositional turn courses (820200, n=32, tracked, guards none + yield)
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_base --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies field dwa mode --guards none yield
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_gate --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies field_gate s1_gate --guards none yield
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/turn_bc_gate --start 820200 --n 32 --courses gate_bend gate_split gate_slalom --sensors tracked --policies s1_gate --guards none yield --ckpt runs/study/ft_bc/s31.pt
