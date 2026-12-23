# Pre-Registered Protocol — Geometry-Separating Narrow-Passage Transfer (`shape_narrow`)

Date: 2026-12-23 · Baseline commit: `9428fb3` · Zero edits to the 217 frozen source files · Zero retraining of the 8 frozen `C` models (`formal/C*/ema_86.pt`)

## 1. Scientific Question (Side Conclusion of Main Paper)

Complementing the wide-passage pure-S1 study (`shape_multi`, where all 144 maps are feasible for bounding box `B`), we test the **geometry-separating narrow-passage regime**:

> Using the exact same 8 frozen `C` weights (`formal/C*/ema_86.pt`, zero fine-tuning, fixed 11×11 action-field architecture) inside the paper's verified dual-system controller (`UnifiedScaleFreeController` with Option-A final Tier-2 veto, S1.5 HOCBF, and S2 MPPI), when a wide-payload non-rectangular robot (`T`, `F`, `L`, total width `W = 0.84 L`, core width `0.28 L` — both inside `UNIVERSAL_RANGES aspect ∈ [0.25, 1.0]`, crossbar thickness `0.18 L`) faces sealed narrow passages where bounding box `B` (`1.00 × 0.84 L`) is **mathematically proven infeasible** at the strict `0.025 L` clearance margin:
> 1. Does supplying the exact non-convex polygon footprint (`TT_dual`, `FF_dual`, `LL_dual`) unlock strictly safe, certified passage that bounding-box approximation (`TB_dual`, `FB_dual`, `LB_dual`) cannot accomplish?
> 2. Does it avoid the payload collisions incurred when ignoring the protruding geometry (`TR_dual`, `FR_dual`, `LR_dual`)?
> 3. How does the full verified dual-system (`Exact_dual`) compare against frozen pure neural S1 alone (`Exact_s1`)?

## 2. Locked Geometries & 24 Preflight-Certified Scenarios

- **Shapes** (all verified to `< 1e-8 L` SDF parity against Shapely and overlapping-box union, and every body strictly contains its reference/LiDAR origin `(0, 0)` with `>= 0.12 L` boundary margin):
  - `R`: `1.00 × 0.28 L` base chassis
  - `B`: `1.00 × 0.84 L` conservative bounding box
  - `T`: rear crossbar `[-0.50, -0.32] × [-0.42, 0.42]` + stem `[-0.32, 0.50] × [-0.14, 0.14]`
  - `F`: front crossbar `[0.32, 0.50] × [-0.42, 0.42]` + stem `[-0.50, 0.32] × [-0.14, 0.14]`
  - `L`: offset stem `[-0.50, 0.50] × [-0.42, 0.12]` + rear crossbar `[-0.50, -0.32] × [-0.42, 0.42]`
- **24 Maps (6 independent base layout blocks, 12 Static + 12 Dynamic/Hybrid)**:
  - `chicane` (blocks 0–2 × 2 vertical mirrors × `{static, hybrid}` = 12 maps; evaluated for `T` and `F`)
  - `portal` (blocks 3–5 × 2 vertical mirrors × `{static, hybrid}` = 12 maps; chamfered 70° narrow portal with bisector-sealed inner jamb eliminating single-frame LiDAR self-occlusion; evaluated for `T` and `F` on all 12, and chiral `L` on the 6 left-turn maps where `L`'s empty front-left quadrant faces the inner jamb)
- **Preflight Mathematical Certificates (zero policy calls)**:
  - Every map uses overlapping `r = 0.09 L` wall posts (diameter `0.18 L` >> 2° angular spacing of the 180-ray live LiDAR, with `< 0.003 L` tangent self-occlusion).
  - Every map passes an exhaustive 3D SE(2) connectivity proof over all `θ ∈ [0, π)` (exact 180° symmetry of `B`) with conservative cell-step Lipschitz padding `pad`: **`B` has ZERO continuous path at clearance ≥ 0.025 L**.
  - Every map passes an exact SE(2) bottleneck feasibility check (`>= 0.065 L`) for every assigned exact shape (`T`, `F`, `L`).

## 3. Fair Controller & Comparison Matrix

- **Zero guidance confound**: `use_guidance=False` and `use_occlusion_guard=False` identically across all arms, eliminating any aspect-dependent A* inflation confound between `Exact` and `B`.
- **Network input**: identical 32-ray `viability_field(..., grid_size=11, horizon=0.8, steps_per_phase=12, terminal_hold=0.5, backup_model="full")` + `build_aux_p03` fed to the exact 8 frozen `C` models (`seeds = [101, 113, 127, 139, 151, 163, 179, 191]`).
- **Dual-system verifier**: identical 180-ray (`2°`) live visible scan, Option-A final Tier-2 veto (`horizon=0.42, steps_per_phase=24, terminal_hold=0.5`, strictly $\ge \Delta t^* = 0.15$ recursive braking theorem Eq. 3.10), S1.5 HOCBF (`full`), S2 MPPI (`horizon=10, n_samples=96, n_iters=2, proj=True, proj_cbf_margin=0.025, clr_band=0.14, w_clr=2.0, w_prog=3.6`), episode limit `140` steps (`21.0 T*`).
- **4 Arms per real body**:
  1. `Exact_dual` (`TT_dual`, `FF_dual`, `LL_dual`)
  2. `B_dual` (`TB_dual`, `FB_dual`, `LB_dual`) — bounding-box conservative approximation
  3. `R_dual` (`TR_dual`, `FR_dual`, `LR_dual`) — core-chassis underestimated approximation
  4. `Exact_s1` (`TT_s1`, `FF_s1`, `LL_s1`) — frozen pure S1 ablation (no S1.5/Tier-2/S2)

## 4. Endpoints & Pre-Registered Inference

- **Primary endpoint**: Strict arrival (zero real-body collision, reaches within `0.30 L` of goal within `140` steps, and 256-substep Shapely swept clearance lower bound `≥ 0.025 L`).
- **Secondary endpoints**: Certified-strict arrival (strict AND `uncertified_steps == 0`), real-body collision rate, timeout rate, step-level independent Tier-2 certification mismatches (must be 0), and single-step CPU latency.
- **Inference**: 30,000 paired two-way bootstrap resamples (`seed=2026122398`), independently resampling with replacement across the 8 training seeds and the layout blocks, reporting paired percentage-point differences and 2.5/97.5% intervals.
