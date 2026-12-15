from types import SimpleNamespace

import numpy as np
import pytest

from scale_free_nav.dynamics import DimensionlessDrive, _actuator_step
from scale_free_nav.study.traffic import (
    PROFILES,
    brake_displacements,
    split_quantile,
    stop_cap,
    trajectory,
)


@pytest.mark.parametrize("profile", PROFILES)
def test_exogenous_traffic_is_reproducible_and_causal(profile):
    plan = trajectory(-2.4, 1.3, 0.13, 200, profile, np.random.default_rng(24))
    mirror = trajectory(2.4, -1.3, 0.13, 200, profile, np.random.default_rng(24))
    np.testing.assert_allclose(plan.y, -mirror.y)
    np.testing.assert_allclose(plan.v, -mirror.v)
    np.testing.assert_allclose(np.diff(plan.y), plan.dt * plan.v[1:], atol=1e-12)
    assert np.max(np.abs(plan.y)) < 3.9 and np.max(np.abs(plan.v)) <= 2.15
    assert plan.score() == pytest.approx(np.abs(np.diff(plan.v)).max() / plan.dt)
    if profile in ("return", "feint"):
        assert plan.v.min() < 0
    if profile == "feint":
        assert plan.y.max() < 0
    if profile == "pause":
        assert np.count_nonzero((abs(plan.y) < 0.15) & (abs(plan.v) < 0.01)) >= 2


def test_calibration_uses_finite_sample_order_statistic():
    assert split_quantile(np.arange(10), 0.90) == 9
    with pytest.raises(ValueError):
        split_quantile([1, 2, 3], 0.99)
    with pytest.raises(ValueError):
        split_quantile([1, np.nan, 2], 0.5)


def test_braking_first_hold_then_zero_monotone_and_exact():
    model = DimensionlessDrive(1.0, 1.4, 0.64, 2.0, 0.12, 0.20)
    commands = np.linspace(0.0, 1.0, 21)
    times = np.linspace(0.0, 1.25, 21)
    dist = brake_displacements(0.62, commands, times, 0.125, model)
    for i, u in enumerate(commands):
        v = 0.62
        pos = 0.0
        for j, dt in enumerate(np.diff(times)):
            v, dx = _actuator_step(v, u if j < 2 else 0.0, 0.12, 1.4, 0.64, dt)
            pos += dx
            assert dist[i, j + 1] == pytest.approx(pos)
    assert (np.diff(dist, axis=0) >= -1e-10).all()
    assert (np.diff(dist, axis=1) >= -1e-10).all()


def test_tube_monotone_for_given_tracks_and_packet_age():
    model = DimensionlessDrive(1.0, 1.4, 0.64, 2.0, 0.12, 0.20)
    nav = SimpleNamespace(velocity=np.array([0.68, 0.0]))
    args = model, 0.53, 0.11
    assert stop_cap(nav, np.empty((0, 5)), *args, 0, 2.0) == 1.0
    for x in np.linspace(0.7, 2.0, 10):
        items = np.array([[x, -1.7, 0.0, 1.0, 0.25]])
        now = stop_cap(nav, items, *args, 0.0, 0.0)
        tube = stop_cap(nav, items, *args, 0.0, 1.8)
        old = stop_cap(nav, items, *args, 0.5, 1.8)
        assert 0 <= old <= tube <= now <= 1.0
