import numpy as np
import pytest

from scale_free_nav.study.statistics import Condition, cluster_estimate


def make(success, seed, **kwargs):
    return dict(
        seed=seed,
        course="turn",
        outcome="success" if success else "collision",
        min_gap_L=0.01,
        steps=7,
        time_star=3.1,
        s2_steps=1,
        scene_hash=str(seed),
        **kwargs,
    )


def test_replicates_do_not_increase_scene_counts():
    a = Condition([[make(True, 1), make(True, 2)], [make(False, 1), make(True, 2)]])
    b = Condition([[make(False, 1), make(True, 2)]])
    d = a.paired(b, n_boot=500)
    assert d["scenes"] == 2 and d["success_n"] == 2
    assert d["success"] == 0.25
    assert d["collision"] == -0.25
    assert d["success_time"] == 0
    assert d["clear_success"] == 0
    assert d["min_weight_delta"] == 0 and d["max_weight_delta"] == 0.5


def test_fail_closed_on_unmatched_or_duplicate_pairing():
    with pytest.raises(ValueError, match="Duplicate"):
        Condition([[make(True, 1), make(False, 1)]])
    a = Condition([[make(False, 1)]])
    with pytest.raises(ValueError, match="Unmatched"):
        a.paired(Condition([[make(True, 2)]]))
    b = make(True, 1)
    b["scene_hash"] = "mismatch"
    with pytest.raises(ValueError, match="scene_hash"):
        a.paired(Condition([[b]]))


def test_cluster_bootstrap_weights_scenes_and_keeps_blocks():
    ci = cluster_estimate([0, 0, 1], [1, 1, 2], n_boot=1000)
    assert ci["point"] == pytest.approx(1 / 3)
    assert ci["clusters"] == 2 and ci["n"] == 3
    assert ci["lo"] == 0 and ci["hi"] == 1
    assert cluster_estimate([np.nan], [2]) is None
