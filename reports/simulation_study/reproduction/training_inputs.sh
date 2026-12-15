#!/usr/bin/env bash
# Run from a fresh copy of the repository, without existing study runs.
set -eu
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
meta="${SFN_META:-../EXACT-mppi/outputs/dcsvf/barn_flow_v4_meta}"
mkdir -p runs/study/pretrained
cp -n "$meta/meta_anchor_buffer_v4.npz" runs/study/anchor.npz
for s in 4 7 11 19 23; do
  cp -n "$meta/flow_meta_v4_s$s/flow_policy.pt" "runs/study/pretrained/s$s.pt"
done
cmp checkpoints/flow_meta_v4_s4.pt runs/study/pretrained/s4.pt
echo 'fbdde08bbaee8ebf22ba10696d1f5890782dd32f743486ba53fb48ee40de13fe  runs/study/anchor.npz' | sha256sum --check
python -u -m examples.study_traffic --calibrate --start 650000 --n 480 --out runs/study/traffic_cal --workers 2 --resume
for distribution in target mix; do
  python -u -m examples.collect_crossings --distribution "$distribution" --episodes 1024 --workers "${SFN_WORKERS:-16}" --out "runs/study/$distribution"
done
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_bc
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.25 --replay 0.5 --out runs/study/ft_bcfocus
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/mix --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_bcmix
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0002 --head flow --focus 0.25 --replay 0.5 --out runs/study/ft_brake
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/mix --steps 2400 --batch 384 --lr 0.0002 --head flow --focus 0.0 --replay 0.5 --out runs/study/ft_mix
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_nofield --mask field
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_nopi --mask pi
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_nopolar --mask polar
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0004 --head bc --focus 0.0 --replay 0.5 --out runs/study/ft_scratch --scratch
python -u -m examples.train_crossings --anchor runs/study/anchor.npz --seeds 31 47 83 --data runs/study/target --steps 2400 --batch 384 --lr 0.0002 --head flow --focus 0.0 --replay 0.5 --out runs/study/ft_target
