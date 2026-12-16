# Scale-Free Navigation (`DCSVF-FlowMPPI v4`)

A dual-horizon $\Pi$-FiLM navigation model evaluated in simulation with rectangular footprints. The benchmarks include a conditioned flow, deterministic policies, and sampling-based controllers.

**Research manuscript (2026-12-16)** · [English PDF](reports/simulation_study/sr_next/manuscript/MANUSCRIPT_DRAFT_EN.pdf) · [Editable manuscript](reports/simulation_study/sr_next/manuscript/MANUSCRIPT_DRAFT_EN.md) · [实机待办与排程](reports/simulation_study/sr_next/manuscript/HARDWARE_TODO_ZH.md). All measured results are from simulation. The hardware protocol is prospective.

**DCSVF-VFG manuscript audit (2026-12-16)** · [Findings and recommended experiments](reports/motion_transfer/README.md) · [Approach speed and braking input](reports/motion_transfer/timing.pdf) · [Transfer across simulators](reports/motion_transfer/transfer.pdf) · [Source data and reproduction](reports/motion_transfer/REPRODUCE.md). The audit covers 35,386 additional simulations and distinguishes the current manuscript model from the earlier v4 demonstrations below.

**Simulation study (2026-12-13)** · [中文 PDF](reports/simulation_study/STUDY_ZH.pdf) · [Manuscript figure](reports/simulation_study/figures/main_figure.pdf) · [中文研究报告](reports/simulation_study/FINISHING_REPORT_ZH.md) · [Source data and reproduction](reports/simulation_study/reproduction/README_ZH.md) · [Protocol](reports/simulation_study/protocol_zh.md). Controller timings exclude sensing and actuation. Inputs vary by experiment, including simulated externally tracked obstacles. The size range describes simulations. Hardware transfer remains open.

<p align="center">
  <img src="assets/overview.png" alt="Triple-Domain Scale-Free Navigation Results" width="96%"/>
</p>

## Challenging Multi-Simulator Demos (Identical Frozen 5.7 MB Weights)

All six animations below are generated directly by the **exact same frozen checkpoint** (`checkpoints/flow_meta_v4_s4.pt`) on a **single CPU core** — spanning **6.0 mm magnetic microrobots → 0.25–2.40 m IR-SIM rovers → 2.0 m/s Jackal BARN/DynaBARN** with **zero god's view** and **zero collisions** (blue trail: fast System 1 Flow; magenta trail: System 2 Flow-MPPI):

| Simulator & Physical Scale | **Challenging Static Clutter** | **Challenging Dynamic Clutter** |
| :--- | :---: | :---: |
| **1. Official Jackal BARN & DynaBARN**<br/>`0.42 × 0.33 m`, `2.0 m/s`<br/>1-Core CPU (`H=12, N=64`) | **BARN Static World #290** (Hard slalom, `3.2 cm` min gap)<br/><img src="assets/demo_barn_static.gif" alt="BARN Static Hard Slalom" width="380"/> | **DynaBARN World #54** (Hard crowd, 23 movers, `8.7 cm` min gap)<br/><img src="assets/demo_barn_dynamic.gif" alt="DynaBARN Dynamic Hard Crowd" width="380"/> |
| **2. IR-SIM Macro Rovers**<br/>`0.25 m` slender (`W/L=0.30`) vs<br/>`2.40 m` square (`W/L=1.00`) — **9.6× span** | **Static Clutter (`barn_static`)** across 9.6× scale & 3.3× aspect<br/><img src="assets/demo_irsim_static.gif" alt="IR-SIM Static Multi-Scale" width="380"/> | **Mixed Dynamic Clutter (`dyna_barn_mixed`)** across 9.6× scale<br/><img src="assets/demo_irsim_dynamic.gif" alt="IR-SIM Dynamic Multi-Scale" width="380"/> |
| **3. Zhou 6.0 mm Magnetic Microrobot**<br/>`100×` smaller, `450×` slower<br/>Forward-only, **0 micro training steps** | **Schema-3 `orig100`** tight static clutter (`0%` collision)<br/><img src="assets/demo_magrobot_static.gif" alt="MagRobot 6mm Static" width="340"/> | **10 Moving Obs + Moving Target** (2-frame ego `scan_diff`)<br/><img src="assets/demo_magrobot_dynamic.gif" alt="MagRobot 6mm Dynamic" width="340"/> |

## Highlights

- **Full Technical Proposal & Architecture Dossier (100% Offline Self-Contained HTML):** [English Version](reports/scale_free_dcsvf_flowmppi_proposal.html) | [中文版 (Chinese Version)](reports/scale_free_dcsvf_flowmppi_proposal_zh.html) — includes complete Buckingham-$\Pi$ derivations, SVG neural architecture diagrams, all 5 publication figures at 300 DPI, and full benchmark tables.

- **Exact Buckingham-$\Pi$ Scale Invariance ($<10^{-12}$ across 100× length / 450× speed):** Projects strictly ego-centric 2D range scans + known robot self-model into a **4×11×11 Dimensionless Control-Space Viability Field (DCSVF)** and a 30-$\mu$s **4×64 Dual-Scale Far-Field Polar Map** (`0–12 L` + `0–3 L` + radial/tangential obstacle speeds), modulated by **$\Pi$-FiLM** (`1.48M` parameters, `5.65 MB` FP32).
- **Simulator and observation options:** Bundles lightweight, clean copies of both **IR-SIM** (`0.25–2.40 m` macro agile rovers) and **Zhou's `MagRobotNavGym`** (`3.0–9.75 mm` forward-only magnetic microrobots), plus pure-Python **BARN / DynaBARN** loaders (no 271 MB BARN world archive bundled) and a standalone **Synthetic 5-Submode Hard-DR** simulator.
- **Verified Zero-Shot & Few-Shot Benchmarks (Pretrained `checkpoints/flow_meta_v4_s4.pt`):**
  - **Historical Jackal BARN-10 and DynaBARN-60 runs** (`H=12, N=64`, CPU). BARN-10 reached 10/10 strict. Across five checkpoints, DynaBARN averaged **55.8/60 strict** (58, 55, 57, 54, 55) and **56.2/60 without contact** (58, 55, 58, 54, 56). The original dynamic benchmark used information derived from future motion. See the independent current-velocity audit before comparing methods.
  - **IR-SIM 8-Course Extreme-$\Pi$ Holdout & 16-Cell Matrix (`0.25–2.40 m × W/L 0.30–1.00`):** **82.6 ± 1.8% (best 84.9%)** 8-course zero-shot (**94.3%** `s4` / **94.1%** Meta-FT on the 16-cell matrix vs. `79.1%` Known-Scale DWA and `36.9%` Fixed-Scale MPPI).
  - **Zhou 6.0 mm Magnetic Microrobot (`100×` smaller, `450×` slower, 0 micro training steps):** **96.8 ± 1.0% (best 98.0%, 0% CR)** on Official Schema-3 `orig100`, **0 / 900 collisions** across `3.0 → 9.75 mm`, beating 3M-step native `STTRL-DVO` on **5 / 6** stress benchmarks strictly zero-shot (`8.27 ms` p50 CPU).

---

## Repository Layout

```text
scale_free_navigation/
├── scale_free_nav/              # Core Buckingham-Pi DCSVF-FlowMPPI v4 library
│   ├── dynamics.py              # DriveParameters & DimensionlessDrive (Buckingham-Pi ODE)
│   ├── geometry.py              # PolygonFootprint & vectorized exact _rect_cover SDF
│   ├── capabilities.py          # UNIVERSAL_RANGES & dimensionless holdout splits
│   ├── representation.py        # Observation, DCSVF viability_field, v4 far_polar_map
│   ├── scale_free_mppi.py       # ScaleFreeModalMPPI (Homotopy-Modal RC-PropESS + Multi-Backup)
│   ├── flow_policy.py           # DCSVFFlowPolicy v4 (Dual-Horizon Pi-FiLM) & FlowMPPIController
│   ├── dwa.py                   # Known-Scale / Fixed-Scale PhysicalDWA & FixedScalePhysicalMPPI
│   └── envs/
│       ├── irsim_env.py         # IR-SIM multi-scale Gymnasium env, 8-course & 16-cell evaluators
│       ├── irsim_courses.py     # Classic-5 & Random-3 IR-SIM holdout courses
│       ├── magrobot_env.py      # Zhou 6.0 mm MagRobotNavGym zero-shot adapter (Range-Only & scan_diff)
│       └── barn_env.py          # Official BARN/DynaBARN + standalone Synthetic 5-Submode Hard-DR env
├── simulators/                  # Cleanly vendored minimal simulators (zero heavy assets)
│   ├── irsim/                   # Vendored IR-SIM core engine
│   ├── mag_robot_nav/           # Vendored Zhou MagRobotNavGym core engine
│   ├── mag_robot_nav_configs/   # Minimal YAML configs for Schema-3 & stress scenarios
│   └── barn_loader/             # Pure-Python BARN/DynaBARN loaders ONLY (see barn_loader/README.md)
├── examples/                    # Ready-to-run cases across all simulators
│   ├── run_case_irsim.py        # Case 1: IR-SIM 8-Course Holdout & 16-Cell Scale x Aspect Matrix
│   ├── run_case_magrobot.py     # Case 2: Zhou 6.0 mm Microrobot (orig100, 3-9.75 mm sweep, stress)
│   ├── run_case_barn.py         # Case 3: Official Jackal BARN-10 & DynaBARN-60 (requires BARN_ROOT)
│   ├── run_case_synthetic_hard_dr.py  # Case 4: Pure-NumPy 5-Submode Hard-DR (zero BARN download!)
│   ├── train_meta_foundation.py # Pretrain Meta-Foundation v4 (--barn-root OR --synthetic-only)
│   ├── finetune_meta.py         # Few-shot real-scale Meta-FT (irsim / magrobot / jackal)
│   ├── bench_latency.py         # Clean uncontended 1-core CPU latency benchmark
│   └── record_demo_gifs.py      # Regenerate all 6 static + dynamic challenging demo GIFs
├── checkpoints/
│   └── flow_meta_v4_s4.pt       # Pretrained Meta-Foundation v4 weights (5.7 MB, ready to run!)
├── assets/
│   ├── overview.png             # Triple-domain benchmark overview figure
│   └── demo_*.gif               # 6 challenging static + dynamic demos across all 3 simulators
├── reports/                     # 100% self-contained bilingual HTML technical reports (EN & ZH)
└── tests/                       # Unit & multi-simulator integration tests (no BARN needed)
```

---

## Installation

```bash
git clone git@github.com:caseypen/scale_free_navigation.git
cd scale_free_navigation

# Install in editable mode (Python >= 3.10)
pip install -e ".[dev]"

# Verify installation (runs all core invariance, IR-SIM, MagRobot, and synthetic Hard-DR tests)
pytest
```

> Both vendored simulators (`irsim` and `mag_robot_nav`) are registered automatically by `scale_free_nav` — no manual `PYTHONPATH` configuration is needed.

---

## Runnable Cases

All cases below (except Case 3, which reads an optional external BARN directory) run **immediately out-of-the-box** using the bundled pretrained checkpoint `checkpoints/flow_meta_v4_s4.pt`.

### Case 1: IR-SIM Macro Agile Rovers (`0.25 m → 2.40 m`, `W/L 0.30 → 1.00`)

```bash
# Quick multi-scale smoke demo (~20 s): 3 courses + 0.25 m & 2.40 m extremes
python examples/run_case_irsim.py --mode quick --workers 4

# Full 8-Course Extreme-Pi Holdout (384 unseen episodes)
python examples/run_case_irsim.py --mode courses --episodes-per-split 16 --workers 8

# Full 16-Cell Scale (0.25-2.40 m) x Aspect Ratio (0.30-1.00) Matrix
python examples/run_case_irsim.py --mode matrix --episodes-per-course 8 --workers 8

# Compare against pure System 1 or baselines (cold_mppi, dwa_known, dwa_fixed, mppi_fixed)
python examples/run_case_irsim.py --mode courses --pure-s1
python examples/run_case_irsim.py --mode matrix --controller dwa_known
```

### Case 2: Zhou 6.0 mm Magnetic Microrobot (`100×` Smaller, Zero-Shot)

```bash
# Quick zero-shot demo (orig100 + 0.2s delay + 1.5x enlarged body + 2-frame ego scan_diff)
python examples/run_case_magrobot.py --mode quick --episodes 10 --workers 4

# Official Schema-3 orig100 (100 episodes, forward-only magnetic actuation)
python examples/run_case_magrobot.py --mode orig100

# Continuous Micro Scale Sweep (3.00 -> 9.75 mm, 0% collision!)
python examples/run_case_magrobot.py --mode sweep --episodes 50 --workers 6

# Full 9-Task Stress Suite (delay02, dyngoal, square, vessel, maze, dynamic scan_diff)
python examples/run_case_magrobot.py --mode stress --episodes 50 --workers 6
```

### Case 3: Official Jackal BARN-10 & DynaBARN-60 (Optional External BARN Dataset)

Official BARN & DynaBARN world files (~271 MB) are **not** downloaded or bundled in this repository. To run the Jackal benchmark, link your local BARN/DynaBARN directory following [`simulators/barn_loader/README.md`](simulators/barn_loader/README.md), then run:

```bash
export BARN_ROOT=/path/to/barn_official

# Exact BR-V8.6-matched Official BARN-10 & DynaBARN-60 (H=12, N=64, 1-core CPU)
python examples/run_case_barn.py --suite both --mppi-horizon 12 --workers 8

# Pure neural System 1 or Cold-MPPI / Known-Scale DWA comparison
python examples/run_case_barn.py --suite dynabarn --pure-s1 --workers 8
python examples/run_case_barn.py --suite dynabarn --kind cold_mppi --mppi-horizon 12 --workers 8
```

### Case 4: Standalone Synthetic 5-Submode Hard-DR (No BARN Download Required)

```bash
# Runs curved sinusoidal crowds, fast perpendicular cut-ins (|v*|<=1.4), wall-pinch & braking corners
python examples/run_case_synthetic_hard_dr.py --episodes 20
python examples/run_case_synthetic_hard_dr.py --episodes 20 --pure-s1
```

### Single-Core CPU Latency Benchmark

```bash
python examples/bench_latency.py --episodes 3
# Optionally include Official Jackal DynaBARN timing:
python examples/bench_latency.py --episodes 3 --barn-root /path/to/barn_official
```

---

## Training & Few-Shot Meta-Learning Fine-Tuning

```bash
# Pretrain Meta-Foundation v4 WITHOUT BARN (pure synthetic 5-submode Hard-DR)
python examples/train_meta_foundation.py \
  --synthetic-only --no-shape-dr --use-far-polar --use-film \
  --cond-dim 192 --hidden-dim 256 --n-blocks 4 --horizon 8 --teacher-horizon 12 \
  --base-episodes 800 --dagger-rounds 1 --dagger-episodes 300 --epochs-base 40 \
  --output runs/meta_v4_synth

# Pretrain Full Meta-Foundation v4 WITH external Official BARN + DynaBARN
python examples/train_meta_foundation.py \
  --barn-root "$BARN_ROOT" --no-shape-dr --hard-dr --use-far-polar --use-film \
  --cond-dim 192 --hidden-dim 256 --n-blocks 4 --barn-prob 0.35 --crossing-prob 0.30 \
  --forward-only-prob 0.40 --dt-star-min 0.03 --dt-star-max 0.50 \
  --horizon 8 --teacher-horizon 12 --base-episodes 2000 --dagger-rounds 2 \
  --dagger-episodes 700 --epochs-base 55 --epochs-dagger 25 \
  --save-anchor-buffer runs/meta_anchor_buffer_v4.npz --output runs/meta_v4_s4

# Few-Shot Real-Scale Meta-Learning Fine-Tuning (50 / 150 / 300 episodes; 7-31 s on GPU)
python examples/finetune_meta.py --platform irsim \
  --meta-ckpt checkpoints/flow_meta_v4_s4.pt \
  --budgets 50 150 300 --output-dir runs/ft_irsim --workers 8

python examples/finetune_meta.py --platform magrobot \
  --meta-ckpt checkpoints/flow_meta_v4_s4.pt \
  --budgets 50 150 300 --output-dir runs/ft_magrobot --workers 8
```

---

## Verified Benchmark Summary

| Platform / Benchmark | Meta-ZS v4 (Zero-Shot) | Meta-FT v4 (300 ep) | Key Reference Baselines |
| :--- | :---: | :---: | :--- |
| **Jackal DynaBARN-60** (`H=12`, CPU) | **55.8/60 strict**, 56.2/60 no contact | Best strict **58/60** (s4) | BR-V8.6 GPU Modal `56/60`; Cold-MPPI `53/60` (`21.1 ms`); Fixed DWA `23/60` |
| **Jackal BARN-10** (CPU) | **10/10** (50/50 strict) | **10/10** (Pure S1 **9/10**) | Known DWA `10/10`; Std MPPI `8/10` |
| **IR-SIM 8-Course Holdout** (384 eps) | **82.6 ± 1.8%** (best **84.9%**) | **82.2%** (`50ep`) / Pure S1 **61.9%** | Known DWA `70.6%`; PPO `51.0%`; LiDAR+vp `25.3%` |
| **IR-SIM 16-Cell Matrix** (`0.25–2.40 m`) | **93.4%** (`s4`: **94.3%**, 3.7% CR) | **94.1%** (3.7% CR) | Known DWA `79.1%`; Fixed DWA `44.1%`; Fixed MPPI `36.9%` |
| **Zhou 6.0 mm `orig100`** (100× smaller) | **96.8 ± 1.0%** (best **98%**, **0% CR**) | **96.7%** (**0% CR**) | Native 3M-step `STTRL-DVO` `98.0%`; Known DWA `18%`; Fixed DWA `0%` |
| **Zhou `3.0 → 9.75 mm` Scale Sweep** | **98.7% → 83.3% (0/900 CR)** | — | LiDAR+vp `32% → 14%` (66–86% CR) |
| **Uncontended 1-Core CPU Latency** | Jackal `11.1 ms` / Micro `8.3 ms` | Jackal `11.0 ms` (`14.99 ms` mean) | Cold-MPPI `H=12` `21.1 ms`; BR-V8.6 Native GPU `16.7 ms` |

## Acknowledgments

- Vendored simulation engines retain their original licenses:
  - **IR-SIM** (`simulators/irsim/LICENSE`)
  - **MagRobotNavGym** (`simulators/mag_robot_nav/LICENSE`)
- External BARN / DynaBARN benchmarks are provided by UT Austin / GMU (see `simulators/barn_loader/README.md`).
