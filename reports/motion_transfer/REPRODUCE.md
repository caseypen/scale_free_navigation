# Reproducing the motion transfer audit

The repository root is the working directory. The evaluation started from commit `ca694146678e7cfdafcb14d0be1f0633faed6179` with the experiment additions in this workspace. The controller defaults and original checkpoints are unchanged.

## Rebuild the supplement

Use the repository Python environment with NumPy, SciPy, PyTorch, Matplotlib and simulator imports available. The environment used locally was `mppi`. Analysis reads [the archive](episodes.zip) directly. It requires no BARN download, SB3 installation, training pools or neural checkpoints.

```bash
export PYTHONPATH=. MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.analyze_motion_transfer
python -m examples.plot_motion_transfer
python -m pytest -q
```

Each new suite contains ordered JSON Lines and its run configuration. The archive includes the four historical episode subsets used by the analysis, nine training manifests, the original seed 31 training manifest and the All-9 adaptation cost ledgers. The scripts validate the new trial grid, count, model digests in the manifests, training specification, paired layouts and paired phases. The source CSVs use percentages and percentage points. A contrast is the first method minus its reference. The figure reverses the sign of full minus drop2 in panel C to show the effect of removal. Ambiguous cases failing the required IR-SIM or Jackal clearance remain in the denominator. The outcome classes in those rows need not sum to 100% with strict success.

## Rerun simulations

These commands are for a fresh output directory on a machine with the original training and evaluation assets. Set `BARN_ROOT` to the official world tree, which was `$HOME/EXACT-mppi/third_party/barn_official` locally. The magnetic baseline also needs Stable-Baselines3, the original `~/MagRobotNavGym/scripts/train.py` policy class, and its 3M-step checkpoint. Set `STTRL_CHECKPOINT` if that checkpoint is elsewhere. See [the combination runner](../../examples/study_magrobot_combinations.py) for the exact paths to the frozen and adapted policies. The original 60k checkpoints were reused.

```bash
export BARN_ROOT="$HOME/EXACT-mppi/third_party/barn_official"
out=runs/motion_transfer_repeat
python -m examples.study_motion_transfer --out "$out" --workers 12
python -m examples.study_transfer_controls --suite crossing --out "$out" --workers 12
python -m examples.study_magrobot_combinations --out "$out" --workers 12
python -m examples.study_irsim --courses gate_bend gate_slalom gate_split \
  --sensors exact_tracked --policies vfg_analytic analytic_guided \
  --ckpt runs/study/sr_unified/vfg_gru_s31.pt --backend compiled \
  --sweep 512 --padding 0.05 --forward --start 920000 --n 48 \
  --planner-salt 71023 --workers 10 --out "$out/replay"
```

For the matched ablations, copy the existing `runs/motion_transfer/weights` folder into the new output directory to use exactly the same nine models. Alternatively, retrain from the original four pools using the commands below. Repeating GPU training may change the numerical weights. The current workspace contains the verified training inputs, including the recovered moving-target pool.

```bash
python -m examples.train_sr_unified --stage backbone --route field --out "$out/weights"
for channel in 1 2; do
  python -m examples.train_sr_unified --stage backbone --route field \
    --drop-channel "$channel" --out "$out/weights"
done
```

Run the controls and archive the repeat under a new filename. The packaging step reads the original historical runs under `runs/study` and the All-9 cost ledgers under `runs`. It refuses to overwrite an existing archive.

```bash
for suite in irsim_channels magrobot_channels replication extension dynabarn_channels timing timing_cap; do
  python -m examples.study_transfer_controls --suite "$suite" --out "$out" --workers 12
done
python -m examples.analyze_motion_transfer --pack "$out" \
  --archive "$out/episodes.zip" --out "$out"
python -m examples.plot_motion_transfer --out "$out"
```

Use `--resume` on an interrupted suite with the same protocol and PyTorch version. Run configs record the worker count and PyTorch version. Evaluation used the compiled backend. The local host used PyTorch 2.13.0 and NumPy 2.2.6, and Pangolin used PyTorch 2.15.0 CPU and NumPy 2.5.5. Stable-Baselines3 2.9.2 on Pangolin warned about loading learning-rate and clipping schedules for the native policies. In deterministic evaluation, six local cross-checks (seed 986000, three scenarios, two native checkpoints) matched Pangolin in initial hash, outcome, step count and minimum recorded ray gap. No throughput inference uses these parallel simulations.
