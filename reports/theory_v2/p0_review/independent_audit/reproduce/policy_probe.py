"""Diagnostic of the PPO mirror likelihood ratio at initialization. No optimizer step."""

from pathlib import Path

import numpy as np
import torch

from examples.p03_train_bc_ppo import (
    P03ActorCritic,
    P03RepresentationPolicy,
    mirror_p03_batch,
)

torch.set_num_threads(1)
root = Path("runs/theory_v2")
with torch.no_grad(), np.load(root / "p03_data/d2_irsim_turns.npz") as z:
    indices = np.random.default_rng(20261222).choice(
        len(z["seed"]), size=512, replace=False
    )
    aux = torch.as_tensor(z["aux"][indices])
    mv = aux[:, -1]
    for rep, key in zip("ABC", ["raw_pts", "field_b", "field_c"]):
        m = torch.as_tensor(z[key][indices])
        fp = torch.as_tensor(z["fp_verts"][indices]) if rep == "A" else None
        for seed in (31, 47, 83):
            policy = P03RepresentationPolicy.load(
                root / f"p03_models/bc_{rep}_s{seed}.pt"
            )
            ac = P03ActorCritic(policy).eval()
            torch.manual_seed(101)
            u, logp, _, mean = ac.act_batch(m, fp, aux, mv)
            mm, aa, ff, uu = mirror_p03_batch(rep, m, aux, fp, u)
            m0, a0, f0, u0 = mirror_p03_batch(rep, mm, aa, ff, uu)
            assert (
                torch.equal(m0, m)
                and torch.equal(a0, aux)
                and (fp is None or torch.equal(f0, fp))
                and torch.equal(u0, u)
            )
            assert torch.allclose(logp, ac.evaluate_actions(m, fp, aux, mv, u)[0])
            log_new = ac.evaluate_actions(mm, ff, aa, mv, uu)[0]
            ratio = (log_new - logp).exp()
            print(
                rep,
                seed,
                "outside clipping band",
                int(((ratio < 0.85) | (ratio > 1.15)).sum()),
                "/512",
                "median absolute ratio shift",
                round(float((ratio - 1.0).abs().median()), 4),
            )
for name, L, W, V, b, tau, omega, alpha in [
    ("mag_nom", 0.006, 0.003, 0.00267, 0.015, 0.05, 2.0, 12.0),
    ("limo_nom", 0.322, 0.22, 0.6, 0.5, 0.04, 0.8, 1.0),
    (
        "limo_matched_b",
        0.322,
        0.22,
        np.sqrt(0.5 * 0.322 / (0.015 * 0.006 / 0.00267**2)),
        0.5,
        0.04,
        0.8,
        1.0,
    ),
    ("zhou_6_model", 6, 3, 2, 2, 1, np.pi / 4, np.pi / 2),
]:
    T = L / V
    B = b * L / V**2
    lag = tau / T
    print(
        name,
        "V, brk, lag, turn, alpha, W/L, dt*, stop*",
        *[
            round(x, 6)
            for x in (
                V,
                B,
                lag,
                omega * T,
                alpha * T / omega,
                W / L,
                (0.2 if name.startswith("zhou") else 0.1) / T,
                lag + max(1 - B * lag, 0) ** 2 / (2 * B),
            )
        ],
    )
