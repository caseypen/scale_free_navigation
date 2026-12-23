# Clean Representation Study — Pre-Registered Statistical Summary

- Total verified paired episodes: **27,648** (8 seeds × 48 layout blocks × 3 courses × 4 cells × 3 arms × 2 stages)
- Bootstrap: **30,000** two-way paired draws (`seed=2026122402`)
- `freeze.json` SHA-256: `45e34f9d1e4c9d09a1189c4a8905d00d588b0ef29786c45613b814e7cb537e2f`
- `weight_lock.json` SHA-256: `08c676d578b9862bf1c811a17013c418f48b6d91a8e6851d99d38f027a9d0273`

## Strict Arrival Rate (%) Across Factorial Cells

| Stage | Cell | A (Points) | B' (Matched-Clock Ideal) | C (Full DCSVF) | C − A [95% CI] | C − B' [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| bc_8000 | strong_short | 63.11% | 82.38% | 77.95% | +14.84 [+5.30, +23.70] | -4.43 [-13.54, +3.99] |
| bc_8000 | strong_long | 59.72% | 78.04% | 81.51% | +21.79 [+12.33, +30.73] | +3.47 [-4.51, +10.42] |
| bc_8000 | weak_short | 62.93% | 53.47% | 51.48% | -11.46 [-27.43, +2.69] | -2.00 [-16.32, +12.15] |
| bc_8000 | **weak_long (HELD-OUT)** | 55.73% | 44.88% | 57.03% | +1.30 [-14.06, +16.67] | +12.15 [+0.95, +22.57] |
| ppo_ema_final | strong_short | 66.41% | 88.89% | 93.32% | +26.91 [+15.45, +37.76] | +4.43 [-2.26, +10.07] |
| ppo_ema_final | strong_long | 63.63% | 86.98% | 93.92% | +30.30 [+21.09, +39.15] | +6.94 [+0.35, +13.02] |
| ppo_ema_final | weak_short | 72.92% | 86.72% | 92.80% | +19.88 [+12.07, +27.95] | +6.08 [-1.22, +12.76] |
| ppo_ema_final | **weak_long (HELD-OUT)** | 70.92% | 82.90% | 94.18% | +23.26 [+15.71, +30.64] | +11.28 [+4.86, +17.19] |

## Collision Rate (%) Across Factorial Cells

| Stage | Cell | A | B' | C | C − A [95% CI] | C − B' [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| bc_8000 | strong_short | 30.90% | 1.56% | 0.61% | -30.30 [-34.81, -25.26] | -0.95 [-2.52, +0.43] |
| bc_8000 | strong_long | 36.11% | 3.04% | 0.87% | -35.24 [-39.24, -31.68] | -2.17 [-4.34, -0.35] |
| bc_8000 | weak_short | 24.91% | 8.94% | 0.69% | -24.22 [-29.95, -18.32] | -8.25 [-12.24, -4.77] |
| bc_8000 | **weak_long** | 32.64% | 19.88% | 2.00% | -30.64 [-34.90, -26.39] | -17.88 [-24.22, -12.24] |
| ppo_ema_final | strong_short | 22.14% | 1.22% | 0.26% | -21.88 [-29.25, -14.41] | -0.95 [-2.43, +0.26] |
| ppo_ema_final | strong_long | 26.74% | 1.82% | 0.69% | -26.04 [-34.72, -17.36] | -1.13 [-3.12, +0.87] |
| ppo_ema_final | weak_short | 18.75% | 4.77% | 0.52% | -18.23 [-25.95, -11.46] | -4.25 [-7.38, -1.48] |
| ppo_ema_final | **weak_long** | 21.61% | 8.16% | 0.95% | -20.66 [-29.60, -13.19] | -7.20 [-10.76, -3.99] |

## Pre-Specified Interaction & Training Dynamics (Strict Arrival)

- `ppo_ema_final|C_minus_A` held-out minus seen mean: **-2.43 pp** [-8.56, +3.79]; 2×2 DiD: **+0.00 pp** [-4.43, +4.60]
- `ppo_ema_final|C_minus_B_prime` held-out minus seen mean: **+5.47 pp** [+1.30, +9.90]; 2×2 DiD: **+2.69 pp** [-2.69, +8.33]
- Held-out `C(PPO) − A(BC)`: **+38.45 pp** [+31.16, +48.35]
- Held-out `A` PPO − BC: **+15.19 pp** [+4.08, +27.86] (BC strict 642 → PPO strict 817, BC strict → PPO collision: 85)
- Held-out `B` PPO − BC: **+38.02 pp** [+26.39, +49.31] (BC strict 517 → PPO strict 955, BC strict → PPO collision: 23)
- Held-out `C` PPO − BC: **+37.15 pp** [+24.83, +50.69] (BC strict 657 → PPO strict 1085, BC strict → PPO collision: 9)
