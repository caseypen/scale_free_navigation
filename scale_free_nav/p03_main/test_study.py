"""Pipeline checks. All stochastic examples use simulation training streams."""

from unittest.mock import patch

import numpy as np
import torch

from scale_free_nav import representation

from .core import (
    ARMS,
    CELLS,
    CFG,
    encode,
    factorial,
    held,
    init,
    synthetic,
    train_check,
)
from .online import Rollout, reward_parts
from .train import gae, schedule


def test_split():
    assert held(0.98, 0.316) and not held(0.981, 0.316) and not held(0.98, 0.315)
    for i in range(48):
        caps = factorial(481091, i)
        for k, v in caps.items():
            assert held(v.braking, v.linear_lag) == (k == CELLS[-1])
        assert (
            len(
                {
                    (
                        v.turn,
                        v.length,
                        v.speed,
                        v.angular_lag,
                        v.aspect,
                        v.acceleration,
                        v.angular_acceleration,
                    )
                    for v in caps.values()
                }
            )
            == 1
        )
        assert caps[CELLS[0]].braking == caps[CELLS[1]].braking
        assert caps[CELLS[1]].linear_lag == caps[CELLS[3]].linear_lag


def test_clock():
    init()
    w, _ = synthetic(24)
    nav = w.scan(32)
    with patch.object(
        representation,
        "_evaluate_backup_clearances",
        wraps=representation._evaluate_backup_clearances,
    ) as f:
        result = encode("all", w.drive, w.fp, nav, w.aspect, w.dt, w.previous, w.min_v)
    (bp, bt), (cp, ct) = [c.args[:2] for c in f.call_args_list]
    np.testing.assert_array_equal(bt, ct)
    assert bt.shape == (37, 121) and not np.array_equal(bp, cp)
    assert np.all(bp[13:] == bp[12])
    assert np.allclose(bp[12, 115], [0.8, 0, 0])
    np.testing.assert_array_equal(
        result["field_b"][[0, 1, 3]], result["field_c"][[0, 1, 3]]
    )
    assert not np.array_equal(result["field_b"][2], result["field_c"][2])


def test_mirror():
    for anc in [False, True]:
        ix = schedule(907, [100] * 4, 10, anc)
        assert ix.shape == (10, 256 if anc else 512)
        for half in np.split(ix, 2, axis=1):
            np.testing.assert_array_equal(
                np.bincount(half.ravel() // 100),
                np.array(CFG["bc"]["domain_counts"]) * 5 // (2 if anc else 1),
            )


def test_gae():
    reward = np.array([[1.0, 1.0], [10.0, 10.0]])
    value = np.array([[2.0, 2.0], [999.0, 999.0]])
    done = np.array([[True, True], [False, False]])
    _, ret = gae(
        reward,
        value,
        np.array([1.0, 1.0]),
        done,
        np.full_like(value, 0.15),
        {(0, 1): 3.0},
    )
    np.testing.assert_allclose(ret[0], [1, 1 + 0.98 * 3])
    np.testing.assert_allclose(ret[1], [10.98, 10.98])
    assert (
        reward_parts(
            np.ones(2), np.zeros(2), 0.15, 0.025, 1, 0, False, False, False, 10, 0
        )[5]
        == -0.08
    )


def test_same_action_and_restore():
    init()
    torch.set_num_threads(1)
    modes = set()
    for worker in range(8):
        arms = [Rollout(a, 907, worker) for a in ARMS]
        first = [e.reset() for e in arms]
        for e in arms:
            train_check(e.drive)
            modes.add(e.mode)
        for x in first:
            np.testing.assert_array_equal(x[2], first[0][2])
        for u in ([0.55, 0.4], [0.6, -0.1], [-1.2, 0.5]):
            out = [e.step(u) for e in arms]
            for x in out:
                assert x[1:3] == out[0][1:3] and x[4] == out[0][4]
                np.testing.assert_array_equal(x[5], out[0][5])
                np.testing.assert_array_equal(x[0][2], out[0][0][2])
        for e, x in zip(arms, out, strict=True):
            restored = e.restore(e.snapshot())
            for a, b in zip(x[0], restored, strict=True):
                np.testing.assert_array_equal(a, b)
    assert modes == {"synth", "barn", "dyna"}


if __name__ == "__main__":
    for check in (
        test_split,
        test_clock,
        test_gae,
        test_mirror,
        test_same_action_and_restore,
    ):
        check()
        print(check.__name__, "passed", flush=True)
