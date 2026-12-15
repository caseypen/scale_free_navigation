#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
if [ ! -s runs/study/matched_cost/summary.json ]; then
  taskset -c "${SFN_CPU:-4}" python -u -m examples.study_matched_latency --out runs/study/matched_cost --cost-only --start 867000
fi
if [ ! -s runs/study/latency_cost/summary.json ]; then
  taskset -c "${SFN_CPU:-4}" python -u -m examples.study_latency --backend compiled --cost-only --out runs/study/latency_cost
fi
