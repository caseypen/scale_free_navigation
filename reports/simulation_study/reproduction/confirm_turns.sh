#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_base --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies cold field_gate reflex_gate dwa
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_p4 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate hybrid --ckpt runs/study/pretrained/s4.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_p7 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate hybrid --ckpt runs/study/pretrained/s7.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_p11 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate hybrid --ckpt runs/study/pretrained/s11.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_p19 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate hybrid --ckpt runs/study/pretrained/s19.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_p23 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate hybrid --ckpt runs/study/pretrained/s23.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_variants --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies mode_gate mean_gate random_gate
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_low --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies cold s1_gate hybrid field_gate --samples 24 --iterations 1
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_bc31 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_bc47 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate --ckpt runs/study/ft_bc/s47.pt
python -u -m examples.study_irsim --resume --workers 24 --out runs/study/ct_bc83 --start 860000 --n 64 --courses gate_bend gate_split gate_slalom --sensors tracked --planner-salt 1853 --policies s1_gate --ckpt runs/study/ft_bc/s83.pt
