#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
if [ ! -s runs/study/matched/summary.json ]; then
    taskset -c "${SFN_CPU:-4}" python -u -m examples.study_matched_latency --out runs/study/matched
fi
for b in reference compiled rectangle; do
    if [ ! -s "runs/study/latency_mag_${b}/summary.json" ]; then
        taskset -c "${SFN_CPU:-4}" python -u -m examples.study_latency --backend "$b" --out "runs/study/latency_mag_${b}" --mag-only
    fi
done
echo DONE
