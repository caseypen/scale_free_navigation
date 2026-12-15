#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_reverse --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies s1_gate hybrid cold field_gate dwa
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_reverse_bc --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_reverse_320 --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies cold --samples 320
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_forward --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies s1_gate hybrid cold field_gate dwa --forward
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_forward_bc --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies s1_gate --ckpt runs/study/ft_bc/s31.pt --forward
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/sweep_forward_320 --start 865000 --n 40 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --sweep 512 --backend compiled --planner-salt 1117 --policies cold --samples 320 --forward
