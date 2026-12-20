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

- [ ] **P1 — Dimensionless High-Closing-Speed TTC Early-Wakeup Gate (No Retraining Needed)**  
  In `UnifiedScaleFreeController`, trigger `S2` early whenever any dynamic obstacle satisfies:
  $$\|v_{\text{obs}}^*\| > 0.35 \quad \text{and} \quad v_{\text{close}}^* = \max\!\left(0,\, -\frac{p_{\text{obs}}^* \cdot v_{\text{rel}}^*}{\|p_{\text{obs}}^*\|}\right) > 0.6 \quad \text{and} \quad \text{TTC}^* = \frac{\|p_{\text{obs}}^*\|}{v_{\text{close}}^*} < 3.5$$
  This wakes 12-step `S2` ~4–5 steps earlier (`d ≈ 2.4 m`) strictly on fast oncoming movers, with **zero effect** on static suites (`BARN-60`, static mazes, `blind_rand_occ`).
- [ ] **P2 — Dynamic-Priority Ray Selection for `nav32`**  
  Replace uniform `np.linspace(0, n, 32)` in `viability_field` preprocessing with nearest-dynamic-first + angular-bin pooling so fast small movers are never dropped from the 4-channel DCSVF input.
- [ ] **P3 — Causal 2-Step Acceleration / Conformal Tube for Curved Movers**  
  Estimate causal mover acceleration $a_{\text{obs}}^*$ (or enable dynamic conformal tube inflation `r_conf(t*)` strictly when observed velocity changes exceed noise floor) to cover curved trajectories like World #42 without hurting static corridors.
- [ ] **P4 — Re-benchmark & Target**  
  Target `DynaBARN-15` strict arrival **≥ 90%** (matching/beating `Always-MPPI` `90.7%` at `< 30%` S2 rate and faster CPU latency), while confirming zero regression on `BARN-60` (100%), MagRobot `All-9` (91.5%), `FleetWorld` (0% CR), and IR-SIM (0% CR).

---

## 2. Other Deferred Real-World & Modeling Enhancements (Step 5 / Post-Submission)

- [ ] **Online Parameter Identification Under Weak Persistent Excitation (PE)**  
  Add a safe, brief startup micro-excitation self-check (1 short accel/brake pulse + small left/right turn pulse in free space) before navigation starts to guarantee full-rank identifiability of `accel_scale`, `yaw_slip`, `yaw_bias*`, and `delay_hat`, paired with covariance-aware conservative clearance inflation whenever PE drops during cruise.
- [ ] **Higher-Order System-2 Rollout Extension (Optional for High-Speed / Liquid Regimes)**  
  Evaluate extending System-2's saturated first-order velocity-lag ODE (`sfn_rollout` in `scale_free_nav/rect_kernels.cpp`) with lateral slip velocity $v_y$ (bicycle/skid-steer dynamic model) or fluid viscous-drag/drift terms if real-robot testing on 6 mm MagRobot or high-speed ground vehicles reveals unmodeled higher-order transients.
- [ ] **Joint Cross-Scale Hardware Validation with Prof. Zhou Mingchuan**  
  Execute the 3-step zero-shot hardware benchmark (`6 mm MagRobot ↔ 0.32 m LIMO / 0.61 m SCOUT`) and project real closed-loop trajectories onto the parameter-free Phase I/II/III collapse diagram.
