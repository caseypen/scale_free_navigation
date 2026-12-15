"""Sensor interventions must be causal and agree on the same physical axes."""

from types import SimpleNamespace

import numpy as np
import pytest

from scale_free_nav import HOLDOUTS, DimensionlessDrive, Observation
from scale_free_nav.envs.irsim_courses import CUT_IN_CASES, TURN_CASES, make_course
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.envs.magrobot_env import ObstacleShape, known_hit_velocities
from scale_free_nav.study.crossings import track_scan
from scale_free_nav.study.risk import guard_action, yield_speed
from scale_free_nav.study.sensing import (
    TrackSensor,
    detected_discs,
    tracked_discs,
    transform_tracks,
)


def test_track_replaces_hits_and_only_matched_disc_is_visible():
    scan = Observation(
        [[0.75, 0.0], [1.0, 1.0]], [0.7, 0.0], [4.0, 0.0], [[0.0, 1.0], [0.0, 0.0]]
    )
    tracks = np.array([[1.0, 0.0, 0.0, 1.0, 0.25], [2.0, 2.0, 0.0, -1.0, 0.5]])
    seen = detected_discs(scan, tracks)
    np.testing.assert_allclose(seen, tracks[:1])
    obs = track_scan(scan, seen)
    assert obs.points.shape == (13, 2)
    np.testing.assert_allclose(obs.points[0], [1.0, 1.0])
    np.testing.assert_allclose(
        np.linalg.norm(obs.points[1:] - [1.0, 0.0], axis=1), 0.25
    )
    assert np.all(obs.obstacle_velocity[1:] == [0.0, 1.0])
    with pytest.raises(ValueError):
        track_scan(scan, [[0.0, 1.0, 0.0, 0.0, -0.3]])


def test_reproject_stale_tracks_and_advance_only_packet_velocity():
    # Origin faces north, current ego faces west and moved 1 L north.
    packet = np.array([[2.0, 0.0, 0.0, -1.0, 0.4]])
    origin = np.array([0.0, 0.0, np.pi / 2])
    now = np.array([0.0, 1.0, np.pi])
    old = transform_tracks(packet, origin, now)
    pred = transform_tracks(packet, origin, now, 0.5)
    np.testing.assert_allclose(old, [[0.0, -1.0, -1.0, 0.0, 0.4]], atol=1e-12)
    np.testing.assert_allclose(pred, [[-0.5, -1.0, -1.0, 0.0, 0.4]], atol=1e-12)
    np.testing.assert_allclose(packet, [[2.0, 0.0, 0.0, -1.0, 0.4]])


def test_mag_obstacle_velocity_excludes_ego_motion_and_uses_body_rotation():
    env = SimpleNamespace(
        is_static=False,
        robot=SimpleNamespace(yaw=np.pi / 2, x=0.0, y=1.0, vx=0.4),
        obstacles=[
            SimpleNamespace(
                shape=ObstacleShape.circle,
                x=0.0,
                y=4.0,
                radius=1.0,
                yaw=0.0,
                vx=0.2,
                vy=0.1,
            )
        ],
    )
    v = known_hit_velocities(env, np.array([[2.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(v, [[0.1, -0.2], [0.0, 0.0]], atol=1e-12)


def test_gate_and_turn_layout_seeds_have_legal_clear_openings():
    for name in (*CUT_IN_CASES, *TURN_CASES):
        for seed in range(40):
            c = make_course(name, np.random.default_rng(seed), 1.0, 1.0)
            discs = [x for x in c.obstacles if not x["static"]]
            assert len(discs) == (
                0 if name == "gate_empty" else 2 if name == "gate_double" else 1
            )
            for wall in (x for x in c.obstacles if x["static"]):
                vertices = np.asarray(wall["shape"]["vertices"]) + wall["state"][:2]
                assert np.all(np.ptp(vertices, axis=0) > 0.0)
                for d in discs:
                    delta = abs(vertices[:, 0] - d["state"][0])
                    assert (
                        not vertices[:, 0].min()
                        <= d["state"][0]
                        <= vertices[:, 0].max()
                    )
                    assert delta.min() >= d["shape"]["radius"]


def test_ir_hidden_target_and_delayed_packet_do_not_leak():
    env = CapabilityEnv("lidar_vel")
    try:
        env.reset(
            seed=716000, options=dict(course="gate_sync", split=next(iter(HOLDOUTS)))
        )
        inner = env._episode
        scan = inner.navigation_observation()
        assert len(tracked_discs(inner)) == 1
        assert np.allclose(scan.obstacle_velocity, 0.0)
        now = TrackSensor("tracked", 0, 19).observe(inner, scan)
        assert len(now.points) == len(scan.points) + 12
        old = TrackSensor("predicted", 1, 19)
        assert old.observe(inner, scan) is scan
        env.step([0.6, 0.3])
        raw = inner.navigation_observation()
        fused = old.observe(inner, raw)
        np.testing.assert_allclose(
            fused.points[-12:].mean(axis=0), tracked_discs(inner)[0, :2], atol=0.008
        )
    finally:
        env.close()


def test_yield_is_inactive_on_empty_road():
    model = DimensionlessDrive(1.0, 1.0, 1.0, 1.0, 0.25, 0.25)
    nav = Observation([[1.5, -1.5]], [0.9, 0.0], [5.0, 0.0], [[0.0, 1.0]])
    assert 0 <= yield_speed(nav, model, 0.5, 0.15) < 0.7
    empty = Observation(np.empty((0, 2)), [0.9, 0.0], [5.0, 0.0], np.empty((0, 2)))
    u, change = guard_action("yield", np.ones(2), empty, model, 0.5, 0.15, 0.0)
    assert not change and np.all(u == 1.0)
