#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/cost_t --start 863000 --n 48 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --planner-salt 3319 --backend compiled --policies s1_gate s1 cold cold_restart field_gate step1_gate step2_gate coin_gate hybrid dwa
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/cost_t_bc --start 863000 --n 48 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --planner-salt 3319 --backend compiled --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/cost_t_256 --start 863000 --n 48 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --planner-salt 3319 --backend compiled --policies cold --samples 256
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/cost_t_320 --start 863000 --n 48 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --planner-salt 3319 --backend compiled --policies cold --samples 320
python -u -m examples.study_irsim --resume --workers 16 --out runs/study/cost_t_384 --start 863000 --n 48 --courses gate_bend gate_split gate_slalom --sensors exact_tracked --planner-salt 3319 --backend compiled --policies cold --samples 384
