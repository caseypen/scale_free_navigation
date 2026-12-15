#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
for b in compiled reference rectangle; do
    if [ ! -s "runs/study/latency_${b}/summary.json" ]; then
        taskset -c "${SFN_CPU:-4}" python -u -m examples.study_latency --backend "$b" --out "runs/study/latency_${b}"
    fi
done
