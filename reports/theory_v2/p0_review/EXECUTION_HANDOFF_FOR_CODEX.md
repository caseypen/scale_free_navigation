# Execution Handoff & Verification Pack for Codex

Date: 2026-12-22

Base commit: `99264649bdf1a2b4b9ffc79854600beb5f866aa9` (plus Codex's uncommitted `scale_free_nav/p03_main/` & `representation.py` `ideal_motion_on_backup_clock`)

Both requested tracks have been executed end-to-end with **zero source drift after protocol freeze** (`lock.py protocol` and `lock.py weights` both verify 100% `source_manifest()` SHA-256 parity on the final working tree):
1. **Option-A Strict Final Tier-2 Safety Veto & Boundary Fixes** (closing every blocking code/theory defect raised in `independent_audit/README.md` §2–§3).
2. **Full Clean Representation Study (`scale_free_nav/p03_main`)**: data audit, Pilot seed `907` gate, protocol freeze, all 24 formal models (8 paired seeds × 3 arms, 8.45M PPO steps), all 144 weights locked, all **27,648 formal test episodes**, all 8 seeds' development learning curves (`0/10/20/40/60/86`), and pre-registered 30,000-draw two-way paired bootstrap statistics (`scale_free_nav/p03_main/analyze.py`, locked into `freeze.json` prior to training).

---

## 0. One-Shot Independent Verification Commands for Codex

Run from repository root (`/home/pengchen/scale_free_navigation`):

```bash
export P03_PYTHON=/home/pengchen/miniconda3/envs/mppi/bin/python
export PYTHONPATH=. MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

# 1. Full unit & regression suite (89 passed, including Option-A veto / drift / Eq. 5.2a / API tests)
"$P03_PYTHON" -m pytest -q tests/

# 2. Original constructed moving-obstacle certificate probe (all 4 combos now veto to certified [0., 0.])
"$P03_PYTHON" reports/theory_v2/p0_review/regression/tier1.py

# 3. Clean representation study pipeline tests (5/5 passed)
bash scale_free_nav/p03_main/run.sh test_study

# 4. Verify protocol freeze & source manifest parity (zero drift across scale_free_nav/, examples/, simulators/)
bash scale_free_nav/p03_main/run.sh lock protocol

# 5. Verify all 24 formal training runs (8.45M steps, 0% held-out exposure, max_logp_diff < 0.002, 144 weights)
bash scale_free_nav/p03_main/run.sh lock weights

# 6. Independently re-verify all 27,648 paired test episodes & recompute 30,000-draw two-way bootstrap CIs
bash scale_free_nav/p03_main/run.sh analyze

# 7. Optional full re-run of Option-A 864-episode dual-system veto audit (~2 min on 22 workers)
# "$P03_PYTHON" examples/verify_option_a_safety_veto.py --workers 22
```

Key immutable SHA-256 anchors:
- `runs/theory_v2/p03_main_v2/20261222_01/freeze.json`: `45e34f9d1e4c9d09a1189c4a8905d00d588b0ef29786c45613b814e7cb537e2f`
- `runs/theory_v2/p03_main_v2/20261222_01/weight_lock.json`: `08c676d578b9862bf1c811a17013c418f48b6d91a8e6851d99d38f027a9d0273`
- `scale_free_nav/p03_main/design.json`: unchanged from Codex's pre-registered `reports/theory_v2/p0_review/p03_main_plan/design.json` (`7b446b75c7205d439a521f3bf51a0986b96add8eb267513e88e32fd1ad489e0b`).

---

## 1. Option-A Safety Veto & Boundary Fixes

### Code & Theory Changes
| File | What changed |
|---|---|
| `scale_free_nav/representation.py` | (1) `_evaluate_backup_clearances`, `_projected_cbf_backup_rollout`, and `backup_clearance_single` now propagate cumulative drift (`-max_drift * times`) across every trajectory node and subtract `observation.obstacle_tube` when present (leaving the C++ fast path untouched when `max_drift == 0` and `obstacle_tube is None`). (2) Added exact analytical `static_delayed_stop_distance(...)` implementing corrected Eq. (5.2a) with queue acceleration (`x_queue + d_stop(v_act)`). |
| `scale_free_nav/__init__.py` | Exported `static_delayed_stop_distance`. |
| `scale_free_nav/study/field_policy.py` | (1) Changed `accepts_certified` default `grid_obs_matched: bool = False` (explicit opt-in only) and excluded `obstacle_tube is not None` from Tier-1 eligibility. (2) Forwarded `max_drift` from `verify_candidate_tier2` to `backup_clearance_single`. (3) Added unified final arbitrator `certify_final_candidate_tier2(...)` + `_grid_progress_candidates(...)`: strictly vetoes any uncertified primary action whenever a certified candidate exists in the candidate/braking pool, and otherwise selects minimum violation (`argmax(margin - eps)`) explicitly tagged `final_cert_ok=False, uncertified_event=True`. (4) Wired `FieldGateController.act()` to the same final Tier-2 veto when `gate_mode != "magic"`. |
| `scale_free_nav/study/vor_network.py` | (1) Fixed packet-age bug: `cert_kw["obs_packet_age"] = float(obs_age_star)` instead of `setdefault`. (2) Separated unverified negative controls (`s15_verify_mode in ("none", "brake")`) and `gate_mode="magic"` so they are never tagged `final_cert_ok=True`. (3) Wired S2 final output to `certify_final_candidate_tier2(...)` across primary, pre-occlusion, speed-damped primary (`0.75/0.50/0.25`), nearest MPPI candidates, top positive-margin grid progress cells, zero-steer, `[0, 0]` brake, `[0, ±1]` pure turn, and `[min_v, 0]` reverse brake. Added separate counters `s2_veto_interventions` and `uncertified_steps` (distinct from `s2_recovery_steps`). |
| `tests/test_theory_v2.py` | Strengthened `test_p02_tier1_moving_counterexample_rejected_both_backends` to assert `final_cert_ok=True` and independent Tier-2 pass on `u_out`; added `test_option_a_safety_veto_drift_default_api_and_eq52a` covering default `grid_obs_matched=False`, Codex's `-0.085` drift probe, `obstacle_tube`, Codex's `0.82496051665126` Eq. (5.2a) ODE probe, surrounded min-violation trap, live `obs_age_star` override, and `magic` non-certification. Total: **89/89 passed**. |
| `reports/theory_v2/scale_free_viability_theory.md` | Updated Eq. (5.2a) to exact queue-activation braking formula, Theorem 3.4 to 7-condition Tier-1 + unified final Tier-2 veto + drift/numerical-model scope, and Theorem 5.1 to exact `clip(ηn, 2, n)` & well-conditioned range notes. |
| `examples/verify_option_a_safety_veto.py` | Standalone 864-episode dual-system auditor independently re-calling `verify_candidate_tier2` on every executed action and verifying zero missed `[0, 0]` fallbacks. Output saved in `runs/theory_v2/option_a_veto_eval/{summary.json,episodes.jsonl}`. |

### Dual-System Verification Results (`runs/theory_v2/option_a_veto_eval/summary.json`, 864 episodes / 75,414 steps)

Every executed step across all 864 episodes passed two hard invariants:
- **`cert_mismatches = 0`** (100% agreement between `ctrl.last_trace["final_cert_ok"]` and independent `verify_candidate_tier2(act_executed, ...)`).
- **`zero_alt_on_uncertified = 0`** (down from **1,567** missed certified `[0, 0]` fallbacks in C alone prior to Option A).

| Benchmark Group (episodes) | Strict | **Certified-Strict** (strict & 0 uncert steps) | Collisions | Total Steps | Veto Interventions | Uncertified Steps (%) | Eps w/ Uncert | Missed `[0,0]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Old P0-3 `unseen_combo / dual_v2` — A (216) | 179 (82.87%) | **165 (76.39%)** *(was 4.6%)* | **0** | 20,327 | 5,477 | 294 (1.45%) *(was 2,872)* | 24 *(was 206)* | **0** |
| Old P0-3 `unseen_combo / dual_v2` — B (216) | 188 (87.04%) | **184 (85.19%)** *(was 8.3%)* | **0** | 19,826 | 5,562 | 766 (3.86%) *(was 2,482)* | 18 *(was 198)* | **0** |
| Old P0-3 `unseen_combo / dual_v2` — C (216) | 181 (83.80%) | **171 (79.17%)** *(was 8.3%)* | **1** *(was 3)* | 19,495 | 5,285 | 692 (3.55%) *(was 2,063)* | 26 *(was 198)* | **0** |
| `RunN_350_ema` passive — `blind_rand_occ` (72) | 72 (100.00%) | **72 (100.00%)** | **0** | 3,896 | 28 | **0 (0.00%)** | **0** | **0** |
| `RunN_350_ema` passive — `turns_visible` (72) | 59 (81.94%) | **55 (76.39%)** | **0** | 6,512 | 1,666 | 253 (3.89%) | 9 | **0** |
| `RunN_350_ema` passive — `B4_delay_loss` (72) | 66 (91.67%) | **23 (31.94%)** | 4 | 5,358 | 1,467 | 654 (12.21%) | 49 | **0** |

*Note*: The tradeoff is completely transparent—enforcing the exact `0.8`-hold Tier-2 veto strictly on S2 eliminates all uncertified returns whenever a certified alternative exists (raising certified-strict from 5–8% to 76–85% on `unseen_combo` and cutting C collisions 3→1), while adding modest conservative timeouts (~10–12 pp vs unvetoed S2). On `B4_delay_loss`, 49/72 episodes still experience genuinely uncertifiable delayed states (explicitly marked `uncertified_event=True`, 0 missed `[0,0]` fallbacks).

---

## 2. Clean Representation Study (`runs/theory_v2/p03_main_v2/20261222_01/`)

### Data Audit & Pilot Gate (Seed 907)
- `audit.py` → `verified_data.json`: **2,356 kept episodes / 146,786 kept frames** across `d1_barn_dyna` (37,584), `d2_irsim_guided` (48,565; all 18 cells supported with 21–36 eps), `d3_cross_delay` (38,975; all 8 cells supported with 70–80 eps), `d4_moving` (21,662). **0% holdout hits**, exact Ch0/1/3 equality between B' and C, up to 12 footprint vertices retained without truncation.
- Pilot seed `907` (`pilot_10.json`, 108 dev episodes/arm, pure S1):
  - **A**: BC `57/108` (42 coll) → iter 10 **`59/108`** (40 coll, `0` BC-strict→PPO-coll)
  - **B'**: BC `65/108` (15 coll) → iter 10 **`79/108`** (10 coll, `1` BC-strict→PPO-coll)
  - **C**: BC `76/108` (1 coll) → iter 10 **`100/108` (92.6%, 0 coll, `0` BC-strict→PPO-coll)**
  - `continue = False` (zero degradation in any arm).

### Formal 27,648-Episode Paired Results (`analysis_summary.json` / `analysis_summary.md`)

All metrics below are pure S1 (zero shield, zero S1.5, zero S2, zero F2 reward/gating during PPO), 8 independent paired seeds (`101, 113, 127, 139, 151, 163, 179, 191`) × 48 layout blocks × 3 courses = **1,152 episodes per cell per arm per stage**. 95% CIs from 30,000 two-way paired bootstrap resamples (`seed=2026122402`, independent resampling over seeds & layout blocks).

#### Strict Arrival Rate (%)
| Stage | Cell | A (Points) | B' (Matched-Clock Ideal) | C (Full DCSVF) | C − A [95% CI] | C − B' [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| BC (8k) | strong_short | 63.11% | 82.38% | 77.95% | +14.84 [+5.30, +23.70] | −4.43 [−13.54, +3.99] |
| BC (8k) | strong_long | 59.72% | 78.04% | 81.51% | +21.79 [+12.33, +30.73] | +3.47 [−4.51, +10.42] |
| BC (8k) | weak_short | 62.93% | 53.47% | 51.48% | −11.46 [−27.43, +2.69] | −2.00 [−16.32, +12.15] |
| BC (8k) | **weak_long (HELD-OUT)** | 55.73% | 44.88% | 57.03% | +1.30 [−14.06, +16.67] | **+12.15 [+0.95, +22.57]** |
| PPO EMA | strong_short | 66.41% | 88.89% | 93.32% | +26.91 [+15.45, +37.76] | +4.43 [−2.26, +10.07] |
| PPO EMA | strong_long | 63.63% | 86.98% | 93.92% | +30.30 [+21.09, +39.15] | **+6.94 [+0.35, +13.02]** |
| PPO EMA | weak_short | 72.92% | 86.72% | 92.80% | +19.88 [+12.07, +27.95] | +6.08 [−1.22, +12.76] |
| PPO EMA | **weak_long (HELD-OUT)** | **70.92%** | **82.90%** | **94.18%** | **+23.26 [+15.71, +30.64]** | **+11.28 [+4.86, +17.19]** |

#### Collision Rate (%)
| Stage | Cell | A | B' | C | C − A [95% CI] | C − B' [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| BC (8k) | **weak_long (HELD-OUT)** | 32.64% | 19.88% | **2.00%** | **−30.64 [−34.90, −26.39]** | **−17.88 [−24.22, −12.24]** |
| PPO EMA | strong_short | 22.14% | 1.22% | **0.26%** | −21.88 [−29.25, −14.41] | −0.95 [−2.43, +0.26] |
| PPO EMA | strong_long | 26.74% | 1.82% | **0.69%** | −26.04 [−34.72, −17.36] | −1.13 [−3.12, +0.87] |
| PPO EMA | weak_short | 18.75% | 4.77% | **0.52%** | −18.23 [−25.95, −11.46] | **−4.25 [−7.38, −1.48]** |
| PPO EMA | **weak_long (HELD-OUT)** | **21.61%** | **8.16%** | **0.95%** | **−20.66 [−29.60, −13.19]** | **−7.20 [−10.76, −3.99]** |

#### Pre-Specified Interpretive Checks on Held-Out `weak_long`
1. **① Primary (`C − A`)**: **+23.26 pp** `[+15.71, +30.64]` strict (**8/8 seeds positive**, LOSO `[+21.33, +25.79]`, paired wins `304` vs `36`); **−20.66 pp** `[−29.60, −13.19]` collision (**8/8 seeds safer**, `0.95%` vs `21.61%`).
2. **② Single-Channel Mechanism (`C − B'`)**: **+11.28 pp** `[+4.86, +17.19]` strict (**7/8 seeds positive**, LOSO `[+10.02, +13.69]`, paired wins `187` vs `57`); **−7.20 pp** `[−10.76, −3.99]` collision (**8/8 seeds safer**, `0.95%` vs `8.16%`). Already positive at BC (**+12.15 pp** `[+0.95, +22.57]` strict, **−17.88 pp** collision).
3. **③ Held-Out vs Seen Interaction**:
   - `C − B'` held-out minus seen mean = **+5.47 pp** `[+1.30, +9.90]` (strictly positive 95% CI; 2×2 DiD = `+2.69 pp` `[−2.69, +8.33]`). The isolated backup-dynamics channel produces a significantly larger arrival gain on the unseen weak-brake × long-lag cell than on the seen cells.
   - `C − A` held-out minus seen mean = **−2.43 pp** `[−8.56, +3.79]` (2×2 DiD = `+0.00 pp` `[−4.43, +4.60]`). C leads A strongly (+20 to +30 pp) across all four cells rather than growing selectively on the held-out cell; papers should state this honestly.
4. **④ Training Dynamics (`PPO − BC`)**: **Zero degradation in A**—all three arms improved in BOTH strict arrival and collision rate after PPO:
   - A: `55.73% → 70.92%` (**+15.19 pp** `[+4.08, +27.86]`), collisions `32.64% → 21.61%`.
   - B': `44.88% → 82.90%` (**+38.02 pp** `[+26.39, +49.31]`), collisions `19.88% → 8.16%`.
   - C: `57.03% → 94.18%` (**+37.15 pp** `[+24.83, +50.69]`), collisions `2.00% → 0.95%`.
   - `C(PPO) − A(BC)`: **+38.45 pp** `[+31.16, +48.35]`.
5. **Single-Method Inference Latency (CPU, `weak_long` PPO EMA)**: A `p50=1.44 ms` (`p95=1.48 ms`), B' `p50=4.25 ms` (`p95=4.39 ms`), C `p50=4.00 ms` (`p95=4.14 ms`).
