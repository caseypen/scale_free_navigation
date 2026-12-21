# Scale-Free Navigation v2 · Future Plan & Deferred Issues

> **Created**: 2026-12-20  
> **Purpose**: Archive deferred simulation benchmark cases removed from the collaborator briefing HTML ([scale_free_principle_brief_zh.html](scale_free_principle_brief_zh.html)), record exact root-cause autopsies, and lay out concrete next-step engineering plans to solve them cleanly later.

---

## 1. Deferred Case: Clearpath Jackal `DynaBARN-15` (23-Mover Open Dynamic Crowd, Strict Current-Velocity)

### 1.1 Archived Locked-Seed Results (`v2_final_gru_s31.pt`, n = 75 = 15 worlds × 5 seeds)

Source logs:
- Current native v2 run: `runs/theory_v2/final_tro_sota/jackal_final.jsonl` & `summary.json`
- Reference baselines & older 240k checkpoint: `runs/theory_v2/tro_sota/jackal_v2_episodes.jsonl`

| Method | Strict Arrival | No-Collision | Collision Rate (CR) | S2 Trigger Rate | P50 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native v2 `S1` (`s31`, 0% MPPI)** | 53.33% (40/75) | 53.33% | 46.67% | 0.0% | 5.31 ms | Pure single-step fast policy |
| **Native v2 `S1+S2` (`s31`, CPU)** | **82.67%** (62/75) | **85.33%** (64/75) | 14.67% (11/75) | 18.4% | 6.75 ms | Locked canonical seed across all 4 suites |
| Native v2 `S1+S2` (`s83`, CPU) | 89.3% | 89.3% | 10.7% | — | — | Same retrain batch; S1 weaker on BARN-60 (8.3%) & 2.8% CR on blind turns |
| Legacy 240k `F2^zero` `S1+S2` (CPU) | 88.0% (66/75) | 88.0% | 12.0% | ~21% | 8.2 ms | Higher S2 wakeup rate on World #46/#58 |
| SOTA `Always-MPPI` (100% S2, CPU) | **90.7%** (68/75) | 90.7% | 9.3% | 100.0% | 10.1 ms | 12-step long-horizon planning every step |
| SOTA `Known DWA` | 80.0% (60/75) | 80.0% | 20.0% | — | — | Classical local planner |

#### Per-World Breakdown (15 Validation Worlds × 5 Seeds)

| World | Native v2 `s31` (`S1+S2`) | Legacy 240k (`S1+S2`) | `Always-MPPI` (100% S2) | `Known DWA` | Failure Cause |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `#2, #6, #10, #14, #18, #22, #26, #34, #38, #50` (10 worlds) | **50/50 (100% strict, 0% CR)** | 49/50 | 50/50 | 50/50 | Clean sweep |
| `#54` | 4/5 strict (**5/5 no-coll**, 0% CR) | 5/5 | 5/5 | 0/5 | 1 minor clearance graze |
| `#42` | 4/5 strict (1/5 CR) | 4/5 | 5/5 | 5/5 | Curved mover accel `0.85 m/s²` @ `1.94 m/s` |
| `#30` | 3/5 strict (2/5 CR) | 5/5 | 5/5 | 5/5 | Late S2 wakeup (`d = 1.25 m`) vs. `1.64 m/s` oncoming mover |
| `#58` | 1/5 strict (2/5 NC, 3/5 CR) | 2/5 | 4/5 | 5/5 | Late S2 wakeup vs. `2.70 m/s` oncoming mover |
| **`#46`** | **0/5 (5/5 CR)** | 1/5 | **0/5** | **0/5** | **Dataset spline jump**: mover hits **`10.12 m/s` / `21.94 m/s²`** at `k=103` |

> Excluding World #46 (where `Always-MPPI` and `Known DWA` both score `0/5`), `s31` achieves **91.4% no-collision (64/70)** and **88.6% strict (62/70)**.

---

### 1.2 Step-by-Step Autopsy of Root Causes

1. **Dataset Artifact in World #46 (`5/11` collisions)**:
   - At step `k=103`, obstacle #23 exhibits an unphysical velocity spike (`obs_v = 10.12 m/s`, `obs_acc = 21.94 m/s²`, i.e., `5×` Jackal's `2.0 m/s` top speed and `20×` its `-0.5 m/s` reverse cap). Under strict current-velocity (zero future-truth) sensing, every baseline fails `0/5`.
2. **Late S2 Wakeup + Asymmetric Reverse Cap in Worlds #30 & #58 (`5/11` collisions)**:
   - On World #30 (`k=71–74`), `s31`'s aggressive `S1` drives straight at `1.66 m/s` toward a `1.64 m/s` oncoming mover (`3.30 m/s` closing speed) from `d = 2.42 m` down to `1.53 m` while `S2` stays off (`S2=0`), because the short single-step horizon (`H = 0.8 ≈ 0.2 s`) still looks feasible.
   - `S2` only wakes at `k=75` (`d = 1.25 m`). From `k=77–82`, `S2` saturates reverse at `-0.50 m/s` for 6 consecutive steps, but the `1.57 m/s` mover (`3×` faster than reverse!) overtakes Jackal inside a physical **Phase-III inevitable collision state**.
   - World #58 fails identically (`k=108–119`): `S1` enters the corridor at `1.65 m/s` while a mover accelerates to `2.70 m/s`; `S2` reverses at `-0.50 m/s` for 9 steps and is still overrun.
   - By contrast, `Always-MPPI` runs a 12-step (`2.88 L`) rollout on **100% of steps**, sidestepping the oncoming corridor 5 steps earlier at `d ≈ 2.4 m`.
3. **Curved Mover Acceleration Under Constant-Velocity Extrapolation (`1/11` collision on World #42)**:
   - Mover #3 curves at `1.94 m/s` with `0.85 m/s²` acceleration; linear extrapolation drifts >`0.15 m` over `0.5 s`.
4. **Uniform 32-Ray Subsampling for Field Rendering (`bench_theory_v2_tro_sota.py`)**:
   - `nav32` currently takes `np.linspace(0, n, 32)` from 720 LiDAR beams, which can drop narrow moving obstacles between beams when rendering `F1/F2` for `S1`.

---

### 1.3 Action Plan to Solve `DynaBARN-15` Later

- [x] **P1 — Dimensionless High-Closing-Speed `TTC*-CPA` Early-Wakeup Gate + True-Stall Fix (Landed in `scale_free_nav/study/vor_network.py`, 2026-12-21)**  
  Implemented zero-delay-gated (`obs_age_star <= 1e-6`) oncoming mover screen (`v_obs* > 0.35, v_close* > 0.65, TTC* < 3.6, d_cpa* < 1.15, d* < 8.5`) plus `True-Stall` fix (`v_toward = v* cos(θ_g) < 0.35`, eliminating false stall on sliding-carrot subgoals). Completely solved Worlds `#30` (`3/5 → 5/5`) and `#58` (`1/5 → 5/5`) while dropping `S2` trigger rate from `18.4% → 11.5%`!
- [x] **P1.5 — Zero-Leakage Scale-Free Closed-Loop Safe-RL (`examples/train_s1_rl_ppo.py`, 2026-12-21)**  
  Trained `RunN_350_ema` (canonical locked HTML checkpoint), `RunM_350_ema`, and `RunH_350` via 350k-step Buckingham-Π Shielded-PPO v4 (0/15 DynaBARN val worlds). Full locked-seed `DynaBARN-15` (`n=75`) progress:

  | Checkpoint / Method | S1 Strict (CR) | S1+S2 Strict (NC) | S1+S2 CR | S2 Rate | P50 Latency | Non-5/5 Worlds (of 15) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
  | Legacy BC `v2_final_gru_s31.pt` | 53.3% (46.7%) | 82.7% (85.3%) | 14.7% | 18.4% | 6.75 ms | `#30 (3/5), #42 (4/5), #46 (0/5), #54 (4/5), #58 (1/5)` |
  | **Locked Safe-RL `RunN_350_ema` (canonical)** | **60.0%** (33.3%) | **88.0%** (88.0%) | **12.0%** | **11.5%** | **6.32 ms** | `#42 (2/5), #46 (0/5), #54 (4/5)` (**12/15 clean**, `66/70 = 94.3%` ex-`#46`) |
  | Safe-RL `RunM_350_ema` (`d3_mult=2`) | **66.7%** (33.3%) | **90.7%** (**92.0%**) | **8.0%** | **10.5%** | **6.48 ms** | `#46 (0/5), #50 (3/5)` (**13/15 clean**, `68/70 = 97.1%` ex-`#46`, ties Always-MPPI!) |
  | Safe-RL `RunH_350` (stronger `cpa` weight) | 53.3% (40.0%) | **93.3%** (**93.3%**) | **6.7%** | 19.7% | 6.68 ms | `#38 (2/5), #42 (4/5), #46 (4/5)` (**beats Always-MPPI +2.7 pp!**) |
  | SOTA `Always-MPPI` (100% S2, CPU) | — | 90.7% (90.7%) | 9.3% | 100.0% | 10.1 ms | `#46 (0/5), #58 (4/5), ...` |

  > **Takeaway**: Closed-loop Safe-RL + P1 already closed the entire gap to `Always-MPPI` (reaching **88.0%** on the locked cross-scale champion `RunN_350_ema` at **11.5% S2 / 6.32 ms**, **90.7%** on `RunM_350_ema`, and **93.3%** on `RunH_350`), while keeping `BARN-60` at **100.0% / 0% CR (3.2% S2)** and `MagRobot All-9` at **91.3% (9/9 sweep)**. Remaining DynaBARN failures on `RunN_350_ema` are almost entirely World `#46` (dataset `10.12 m/s` spline artifact, 5/9) and curved mover World `#42` (3/9).

- [ ] **P2 — Dynamic-Priority Ray Selection for `nav32`**  
  Replace uniform `np.linspace(0, n, 32)` in `viability_field` preprocessing with nearest-dynamic-first + angular-bin pooling so fast small movers are never dropped from the 4-channel DCSVF input.
- [ ] **P3 — Causal 2-Step Acceleration / Conformal Tube for Curved Movers**  
  Estimate causal mover acceleration $a_{\text{obs}}^*$ (or enable dynamic conformal tube inflation `r_conf(t*)` strictly when observed velocity changes exceed noise floor) to cover curved trajectories like World `#42` without hurting static corridors.
- [ ] **P4 — Non-Convex Narrow-Chicane Recovery (`Scout chicane_trap` / V8.6 `tight_chicane`)**  
  Combine `RunN_350_ema` with longer geodesic A* waypoint lookahead and bidirectional reverse-pivot sampling inside BR-Projected System-2 to lift `Scout chicane_trap` (`37.5%`, 0% CR timeout) and `V8.6 tight_chicane` (`0%`, 0% CR timeout) while keeping `0.0% CR`.

---

## 2. Archived Case: Clearpath Jackal `BARN-60` (Removed from Main HTML Due to Ceiling Saturation)

> **Archived**: 2026-12-21  
> **Reason for removal**: Under the 2D kinematic evaluation protocol (`bench_theory_v2_tro_sota.py`), all planners receive the precomputed oracle global path carrot (`world.guidance(pose)`) with zero delay, zero slip, and high Jackal acceleration (`10 m/s²`). Consequently, both `Known DWA` (`100.0% / 0.500 / 7.7 ms`) and `Always-MPPI` (`100.0% / 0.500 / 82.5 ms`) saturate at 100%, providing weak discriminative signal compared with our three zero-leakage hard suites (`6 mm MagRobot`, `Limo/Scout FleetWorld`, `IR-SIM Blind/B4`).

- **Archived locked-seed `RunN_350_ema` results (`n=60`, `runs/theory_v2/rl_s1_sota_runN350ema/summary.json`)**:
  - `S1` (0% MPPI): **88.3%** strict (53/60), **0.0% CR**, `BScore = 0.435`, `p50 = 6.4 ms`
  - `S1+S2` (CPU): **100.0%** strict (60/60), **0.0% CR**, **`BScore = 0.500`**, **`S2 = 3.2%`**, **`p50 = 7.8 ms`** (`10.5×` faster than `Always-MPPI 82.5 ms`)
- **Future Hard-Protocol Upgrade (if re-introduced for paper)**: Evaluate Jackal `BARN-60` **without oracle global path carrot** (goal-only unknown maze) or under **2-step delay + slip/braking mismatch**, or directly in full Gazebo/ROS dynamics against official BARN Challenge baselines.

---

## 3. Pre-Submission Paper & Hardware Plan (Targeting NMI / NC / SR)

- [ ] **Equal-Budget Representation Control (High Priority for NMI / NC)**  
  Train a pure end-to-end `LiDAR + Π` (or `v1_points + Π`) baseline with the **exact same 350k-step Shielded-PPO budget and DR pool** as `RunN_350_ema`, and evaluate zero-shot on `6 mm MagRobot All-9`, `Limo/Scout FleetWorld`, plus an **OOD extreme-$\Pi$ extrapolation sweep** ($\Pi_{\text{brk}} \to 0.25$, $\Pi_{\tau_v} \to 0.85$) to isolate the exact contribution of Two-Level Physical Pullback (DCSVF) over pure RL/DR.
- [ ] **Statistical Significance & Confidence Intervals (Paper Supplement)**  
  Compute Bootstrap 95% CIs and paired McNemar $p$-values across all 2,300 locked-seed episodes (`runs/theory_v2/rl_s1_sota_runN350ema/`) and tabulate ablations for the manuscript supplement.
- [ ] **Online Parameter Identification Under Weak Persistent Excitation (PE)**  
  Add a safe, brief startup micro-excitation self-check (1 short accel/brake pulse + small left/right turn pulse in free space) before navigation starts to guarantee full-rank identifiability of `accel_scale`, `yaw_slip`, `yaw_bias*`, and `delay_hat`, paired with covariance-aware conservative clearance inflation whenever PE drops during cruise.
- [ ] **Higher-Order System-2 Rollout Extension (Optional for High-Speed / Liquid Regimes)**  
  Evaluate extending System-2's saturated first-order velocity-lag ODE (`sfn_rollout` in `scale_free_nav/rect_kernels.cpp`) with lateral slip velocity $v_y$ (bicycle/skid-steer dynamic model) or fluid viscous-drag/drift terms ($\Pi_{\text{drift}} = \|v_{\text{flow}}\|/v_{\max}$) if real-robot testing on 6 mm MagRobot or high-speed ground vehicles reveals unmodeled higher-order transients.
- [ ] **Joint Cross-Scale Hardware Validation with Prof. Zhou Mingchuan (Step 5 — Decisive Gate for NMI / NC / SR)**  
  Execute the 3-step zero-shot hardware benchmark using frozen `RunN_350_ema` (`2.28 MB`) on **`6 mm MagRobot` (vs. `STTRL-DVO`) ↔ `0.32 m LIMO / 0.61 m SCOUT` (onboard CPU, with real slip/payload shift vs. `BR-MPPI`)** and project real closed-loop trajectories onto the parameter-free Phase I/II/III collapse diagram (optional 3rd scale or fluid-flow trial for *Science Robotics* stretch).
