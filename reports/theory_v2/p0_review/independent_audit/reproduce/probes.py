"""Additional audit probes, run with PYTHONPATH=. from the project root."""

import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import examples.p03_eval_ood as e
import examples.study_p0_stage0_diagnostics as s
from scale_free_nav import (
    DimensionlessDrive,
    Observation,
    viability_field,
)
from scale_free_nav.scale_free_mppi import _solve_rc_propess_weights
from scale_free_nav.study.field_policy import accepts_certified, verify_candidate_tier2

torch.set_num_threads(1)
base = Path("reports/theory_v2/p0_review/regression/tier1.py")
scope = runpy.run_path(str(base))
controller = scope["UnifiedScaleFreeController"]
original = controller.act


def trace(self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    print("old probe final", self.last_trace)
    return result


with patch.object(controller, "act", trace):
    scope["probe"]("compiled", "full")
fp = scope["body"]
print(
    "old probe zero alternative",
    verify_candidate_tier2(
        np.zeros(2), scope["nav"], scope["drive"], fp, min_linear_command=0.0
    ),
)
from scale_free_nav.representation import _conformal_radius, conformal_rate_upper_bound

rng = np.random.default_rng(20261222)
for i in range(1000):
    stop = rng.uniform(0.03, 4.0)
    tt = np.linspace(0.0, stop, 1001)
    kw = {
        "dyn_conformal_q": rng.uniform(0.001, 8.0),
        "obs_packet_age": rng.uniform(0.0, 1.0),
        "dt_ref_star": rng.uniform(0.01, 0.35),
        "dyn_conformal_t_cap": rng.uniform(0.0, 2.0) if i % 2 else None,
        "dyn_conformal_cap": rng.uniform(0.0, 1.0) if i % 4 >= 2 else None,
    }
    rate = conformal_rate_upper_bound(stop, **kw)
    assert (np.diff(_conformal_radius(tt, **kw)) / np.diff(tt)).max() <= rate + 1e-8
print("1000 cap/age numerical slope checks passed")
d = DimensionlessDrive(1.5, 0.6, 2.2, 3.0, 0.15, 0.10)
coarse = Observation([[6.0, 0]], [0.5, 0], [5.0, 0], [[0.0, 0.0]], 0.025)
dense = Observation(
    [[0.95, 0], [6.0, 0]], [0.5, 0], [5.0, 0], [[0.0, 0.0], [0.0, 0.0]], 0.025
)
f = viability_field(d, fp, coarse, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
for kw in ({}, {"grid_obs_matched": False}):
    print(
        "grid",
        kw,
        accepts_certified(
            f.channels, [0.8, 0], dense, d, fp, backup_raw=f.backup_clearance, **kw
        ),
    )
stationary = Observation([[0.7, 0]], [0.0, 0], [4.0, 0], [[0.0, 0.0]], 0.025)
print(
    "drift=0.2",
    verify_candidate_tier2([0, 0], stationary, scope["drive"], fp, max_drift=0.2),
    "gap if drift toward point at t=1.3",
    0.7 - 0.5 - 0.025 - 1.3 * 0.2,
)
for costs in (
    np.arange(6.0),
    np.arange(10.0),
    1e14 + np.arange(10.0),
    np.r_[0.0, 1e-13, 2e-13, 1.0, 2.0, 3.0],
):
    w, lam = _solve_rc_propess_weights(costs, 0.22, 0.001, 50.0)
    print(
        "cost0",
        costs[0],
        "n",
        len(w),
        "eta*n",
        0.22 * len(w),
        "ESS",
        1 / (w @ w),
        "lambda",
        lam,
        "w0",
        w[0],
    )
b, tau = 0.65, 0.1
brake = lambda v: v * tau if v <= b * tau else 0.5 * (v * v / b + b * tau * tau)
d = DimensionlessDrive(1.0, 4.0, b, 3.0, tau, 0.1)
delay = 0.2
v1 = 1 - 0.4 * np.exp(-1.75)
x1 = 0.5 * 0.025 + 2 * 0.025**2 + 0.175 - 0.04 * (1 - np.exp(-1.75))
phi = brake(0.5) + delay + 0.5 * (1 + np.hypot(0.5, 0.25)) * 0.01
st = np.array([0, 0, 0, 0.5, 0.0])
for i in range(5200):
    st = d.step(st, [float(i < 200), 0.0], 0.001)
print(
    "Eq5.2a",
    phi,
    "h",
    0.55,
    "activation",
    x1,
    v1,
    "total",
    x1 + brake(v1),
    "sim",
    st[0],
)
print(
    "MagRobot constants",
    e.MAX_VELOCITY,
    e.MAX_ACCELERATION,
    "STRESS_SUITE",
    [(k, c["robot_scale"]) for k, c in e.STRESS_SUITE.items()],
)
stored = json.loads(Path("runs/theory_v2/p0_stage0/summary.json").read_text())[
    "diag_b_physics"
]
for model in ["projected_cbf", "full"]:

    def field(*args, selected_model=model, **kwargs):
        assert kwargs["backup_model"] == "projected_cbf"
        kwargs["backup_model"] = selected_model
        return viability_field(*args, **kwargs)

    with patch.object(s, "viability_field", field):
        r = s.run_diag_b(s.RUNN_CKPT)
    print(
        "RunN",
        model,
        "same as Stage0",
        stored == r,
        "gap",
        [t["first_decel_gap_L"] for t in r["B2_eq25_high_speed_saturated"]],
        r["B3_counterfactual_2x2"],
    )
