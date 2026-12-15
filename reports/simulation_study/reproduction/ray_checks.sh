#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_irsim --resume --workers 5 --out runs/study/sensors_bc --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies s1 --sensors endpoint exact_visible exact_tracked exact_disc_hit exact_track_pos exact_ray_pos --ckpt runs/study/ft_bc/s31.pt
python -u -m examples.study_irsim --resume --workers 5 --out runs/study/sensors_v4 --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies s1 --sensors endpoint exact_visible exact_tracked exact_disc_hit exact_track_pos exact_ray_pos 
python -u -m examples.study_irsim --resume --workers 5 --out runs/study/sensors_plan --start 820000 --n 20 --courses fast_cut_in crossing gate_early gate_sync gate_late gate_empty gate_double gate_short gate_sprint --policies hybrid cold --sensors exact_visible exact_tracked
