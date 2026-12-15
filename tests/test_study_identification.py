"""Numerical checks for the diagnostic distance and causal ID filters."""

from dataclasses import replace

import numpy as np
import pytest

from scale_free_nav import DimensionlessDrive
from scale_free_nav.online_id import (
    BayesianDriveID,
    DelayAwareDriveID,
    stopping_distance,
)
from scale_free_nav.study.evaluation import excite, shifted_model

MODEL = DimensionlessDrive(1.4, 1.45, 1.3, 3.0, 0.25, 0.15)


@pytest.mark.parametrize("v", [0.0, 0.15, 0.325, 0.85, 1.0])
def test_stopping_distance_integrates_to_the_same_limit(v):
    x = MODEL.sample_held_command([0.0, 0.0, 0.0, v, 0.0], [0.0, 0.0], 10.0, 2048)
    assert stopping_distance(MODEL, v, 0.1) == pytest.approx(
        0.1 * v + x[-1, 0], abs=1e-7
    )


def test_filter_cannot_identify_a_stationary_plant_without_excitation():
    est = BayesianDriveID(MODEL)
    prior = est.estimate_mean()
    for _ in range(10):
        est.update([0.65, 0.0], [0.65, 0.0], [0.65, 0.0], 0.10)
    assert est.linear_excitations == est.angular_excitations == 0
    assert est.estimate_mean() == prior
    with pytest.raises(ValueError):
        est.estimate_safe(0.6)
    load = shifted_model(MODEL, "load", 0.0)
    excite(est, load, 0.14, 0.0, 799)
    assert est.linear_excitations > 0
    assert abs(est.estimate_mean().braking - load.braking) < abs(
        prior.braking - load.braking
    )
    est.reset()
    assert est.estimate_mean() == prior


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_delay_identification_only_from_past_and_current_inputs(delay):
    est = DelayAwareDriveID(MODEL)
    plant = replace(MODEL, braking=1.0, linear_lag=0.29)
    pending = [np.zeros(2) for _ in range(delay)]
    x = np.zeros(5)
    for u in np.random.default_rng(78).uniform(-0.8, 0.8, size=(36, 2)):
        pending.append(u)
        new = plant.step(x, pending.pop(0), 0.145)
        est.update(x[3:], u, new[3:], 0.145)
        x = new
    assert est.delay_steps == delay
    assert est.probabilities[delay] > 0.95
    est.reset()
    assert np.allclose(est.probabilities, 1 / 3)
