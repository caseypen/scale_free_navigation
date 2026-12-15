#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.collect_turns --workers 6 --out runs/study/turn_teacher
for group in all strict matched; do
    if [ ! -f "runs/study/student_${group}/s83.json" ]; then
        python -u -m examples.train_crossings --data "runs/study/turn_teacher/$group" --anchor runs/study/anchor.npz --steps 2400 --batch 384 --seeds 31 47 83 --head bc --lr 0.0004 --out "runs/study/student_${group}"
    fi
done
if [ ! -f runs/study/student_flow/s83.json ]; then
    python -u -m examples.train_crossings --data runs/study/turn_teacher/strict --anchor runs/study/anchor.npz --steps 2400 --batch 384 --seeds 31 47 83 --head flow --lr 0.00005 --out runs/study/student_flow
fi
