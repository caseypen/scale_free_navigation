#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u -m examples.study_representation --resume --out runs/study/representation --masks polar polar_cnn
python -u -m examples.study_representation --resume --out runs/study/representation --masks pi keep_backup permute --sizes 896
