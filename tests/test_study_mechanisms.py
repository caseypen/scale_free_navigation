"""Guard against accidental leakage in the actuation, risk and network experiments."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.study_representation import split_ids
from scale_free_nav import DimensionlessDrive, Observation
from scale_free_nav.study import ablation, sensing
from scale_free_nav.study.actuation import Compensation, project
from scale_free_nav.study.clearance import minimum_distance
from scale_free_nav.study.traffic import traffic_guard

MODEL = DimensionlessDrive(1.4, 1.45, 1.3, 3.0, 0.25, 0.15)


def scan():
    return Observation([[1.0, 2.0]], [0.7, 0.0], [4.0, 0.0], [[0.0, 1.0]])


def test_delayed_state_rotates_translates_and_advects_only_obstacles():
    obs = scan()
    assert project(obs, MODEL, [], 0.1) is obs
    commands = np.array([[0.5, 0.7], [0.1, 0.4]])
    state = np.r_[np.zeros(3), obs.velocity]
    for u in commands:
        state = MODEL.step(state, u, 0.1)
    new = project(obs, MODEL, commands, 0.1)
    c, s = np.cos(state[2]), np.sin(state[2])
    rot = np.array([[c, s], [-s, c]])
    np.testing.assert_allclose(new.goal, rot @ (obs.goal - state[:2]))
    np.testing.assert_allclose(new.points[0], rot @ ([1.0, 2.2] - state[:2]))
    np.testing.assert_allclose(new.obstacle_velocity[0], [s, c])
    np.testing.assert_array_equal(obs.points, [[1.0, 2.0]])
    np.testing.assert_allclose(new.velocity, state[3:])


def test_stale_and_zero_delay_agree_and_oracle_requires_plant():
    obs = scan()
    for method in ("known_delay", "stale"):
        comp = Compensation(method, MODEL)
        comp.update(obs.velocity, np.ones(2), obs.velocity, 0.1)
        m, o = comp.decide(obs, 0.1, known_delay=0)
        assert m is MODEL and o is obs
    with pytest.raises(ValueError):
        Compensation("oracle_delay", MODEL).decide(obs, 0.1, known_delay=2)


def test_hidden_contact_and_inconclusive_sweep():
    def contact(i, t):
        return np.abs(t - 0.25)

    assert minimum_distance([0.25, 0.75], 1.0, contact, 4)[:2] == (0.0, 0.0)
    lo, hi, _ = minimum_distance([0.25, 0.75], 1.0, contact, 2)
    assert lo == 0 and hi > 0
    with pytest.raises(ValueError):
        minimum_distance([0.25, 0.75], 0.01, contact, 8)
    with pytest.raises(ValueError):
        minimum_distance([0.25, 0.75], 1.0, contact, 3)


def test_nested_fixed_validation_and_mask_independent_of_gate():
    a, v = split_ids(100, 32, 1)
    b, w = split_ids(100, 128, 1)
    assert set(a) < set(b) and sum(b % 2) == 64 and not set(v) & set(b)
    np.testing.assert_array_equal(v, w)
    field = np.arange(4 * 121).reshape(4, 11, 11)
    obs = dict(field=field.copy(), aux=np.ones(14), polar=np.ones((64, 3)))
    policy = SimpleNamespace(
        encoding="field",
        aux_mean=SimpleNamespace(
            detach=lambda: SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros(14))
            )
        ),
    )
    for mask in ("field", "permute", "backup", "keep_backup", "pi"):
        view = ablation.inputs(obs, mask, policy)
        np.testing.assert_array_equal(obs["field"], field)
        np.testing.assert_array_equal(obs["aux"], 1.0)
        if mask == "field":
            assert not np.any(view["field"])
        if mask == "permute":
            assert not np.array_equal(field, view["field"])
            np.testing.assert_array_equal(np.sort(view["field"].ravel()), field.ravel())


def test_packet_draws_stay_paired_across_methods(monkeypatch):
    monkeypatch.setattr(sensing, "endpoint_scan", lambda inner, s, **kw: s)
    monkeypatch.setattr(sensing, "_pose", lambda inner: np.zeros(3))
    monkeypatch.setattr(
        sensing, "tracked_discs", lambda inner: np.array([[2.0, 1.0, 0.0, -0.1, 0.25]])
    )
    sensors = [
        sensing.TrackSensor("exact_" + name, 4, 17)
        for name in ("repaired", "loss", "jitter")
    ]
    rows = []
    for _ in range(80):
        for sensor in sensors:
            sensor.observe(SimpleNamespace(dt=0.1), scan())
        rows.append([sensor.packet_ticks for sensor in sensors])
    assert all(a == b for a, b, _ in rows)
    assert any(a and a > 4 for a, _, _ in rows)
    assert all(c == 4 for _, _, c in rows[4:])
    assert rows[:4] == [[None] * 3] * 4


def test_missing_packet_guard_does_not_command_forward():
    u, used = traffic_guard(
        "tube_x",
        np.array([0.4, 0.15]),
        scan(),
        MODEL,
        0.5,
        0.1,
        0.0,
        SimpleNamespace(received=None),
        1.0,
    )
    np.testing.assert_allclose(u, [0.0, 0.15])
    assert used


def test_circle_velocity_from_only_ranges_and_measured_twist():
    from scale_free_nav.study.arc_sensor import ArcVelocity

    def local_scan(center):
        angles = np.deg2rad(np.arange(360) - 90.0)
        unit = np.column_stack((np.cos(angles), np.sin(angles)))
        along = unit @ center
        disc = along**2 - (center @ center - 1.2**2)
        laser = np.where(
            (disc >= 0) & (along > 0), along - np.sqrt(np.maximum(0.0, disc)), 20.0
        )
        return SimpleNamespace(
            laser_data=laser,
            laser_max=20.0,
            dt=0.2,
            robot=SimpleNamespace(vx=0.5, vy=0.0, vw=0.0),
        )

    est = ArcVelocity()
    p = np.array([[4.0 - 1.2, 0.0]])
    # First frame has no velocity. Disc advances by 0.06, robot by 0.10.
    np.testing.assert_array_equal(
        est.update_and_estimate(local_scan(np.array([4.0, 0.0])), p), 0.0
    )
    u = est.update_and_estimate(local_scan(np.array([3.96, 0.0])), p - [0.04, 0.0])
    np.testing.assert_allclose(u, [[0.3, 0.0]], atol=1.0e-7)
    est.reset()
    np.testing.assert_array_equal(
        est.update_and_estimate(local_scan(np.array([4.0, 0.0])), p), 0.0
    )


def test_distillation_keeps_only_complete_executed_chunks():
    from examples.collect_turns import chunk

    rows = [({"field": i, "aux": 2 * i, "polar": -i}, [i, -i]) for i in range(11)]
    batch = chunk(rows)
    assert len(batch["sp"]) == 4
    np.testing.assert_array_equal(batch["act"][:, 0, 0], batch["sp"])
    np.testing.assert_array_equal(batch["act"][-1, :, 0], np.arange(3, 11))


def test_clearance_filter_equalizes_random_subset_by_course_and_split():
    from examples.collect_turns import COURSES, HOLDOUTS, subsets

    rows = [
        dict(course=c, split=s, retained=ret, swept_lo_L=g)
        for c in COURSES
        for s in HOLDOUTS
        for ret, g in ((0, 0.03), (5, 0.023), (6, 0.025), (1, 0.2))
    ]
    idx = subsets(rows)
    assert idx == subsets(rows)
    assert set(idx["strict"]) < set(idx["all"])
    for c in COURSES:
        for s in HOLDOUTS:
            for group in ("strict", "matched"):
                assert (
                    sum(
                        rows[i]["course"] == c and rows[i]["split"] == s
                        for i in idx[group]
                    )
                    == 2
                )


def test_dense_check_can_only_veto(monkeypatch):
    from scale_free_nav import representation
    from scale_free_nav.study.field_policy import FieldGateController

    controller = FieldGateController(None, dense_check=True)
    accepted = np.ones((4, 11, 11))
    rejected = accepted.copy()
    rejected[2] = -1.0

    def reject(*args, **kw):
        return SimpleNamespace(channels=rejected)

    monkeypatch.setattr(representation, "viability_field", reject)

    # Use a stub planner so a fallback call is unambiguous.
    class Fallback(Exception):
        pass

    def fallback(*args, **kw):
        raise Fallback

    monkeypatch.setattr(controller.mppi, "solve", fallback)
    with pytest.raises(Fallback):
        controller.act(
            {"field": accepted},
            MODEL,
            None,
            scan(),
            min_linear_command=0.0,
            prev_u=np.zeros(2),
            dt_star=0.1,
        )
    assert controller.s2_triggers == 1
    controller.dense_check = False
    _, s2 = controller.act(
        {"field": accepted},
        MODEL,
        None,
        scan(),
        min_linear_command=0.0,
        prev_u=np.zeros(2),
        dt_star=0.1,
    )
    assert not s2
