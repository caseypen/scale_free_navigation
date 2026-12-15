#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.train_crossings --data runs/study/target --anchor runs/study/anchor.npz --steps 2400 --batch 384 --seeds 31 47 83 --paired --head flow --lr 0.0003 --out runs/study/pair_target_flow
python -u -m examples.train_crossings --data runs/study/target --anchor runs/study/anchor.npz --steps 2400 --batch 384 --seeds 31 47 83 --paired --head direct --lr 0.0003 --out runs/study/pair_target_direct
python -u -m examples.train_crossings --data runs/study/target --anchor runs/study/anchor.npz --steps 2400 --batch 384 --seeds 31 47 83 --paired --head bc --lr 0.0003 --out runs/study/pair_target_bc
echo DONE
