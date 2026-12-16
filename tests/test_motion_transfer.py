"""Integrity checks for paired transfer experiments. No external assets needed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples import analyze_motion_transfer as audit
from examples import train_sr_unified as train
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy


def test_layouts_are_disjoint_and_crossing_phases_are_paired():
    grid = audit.expected("replication")
    seeds = {r["seed"] for r in grid}
    assert len(grid) == 24 * 3 * 3 * 3 * 8 and len(seeds) == 24
    assert seeds.isdisjoint({r["seed"] for r in audit.expected("irsim_channels")})
    cases = audit.expected("crossing")
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        assert a["jitter"] == 0 and b == dict(a, jitter=1.2)
    for suite in ("barn", "dynabarn"):
        assert "oracle" not in {r["sensor"] for r in audit.expected(suite)}


def test_cap_repeats_the_same_motion_schedule():
    rows = audit.expected("timing")
    capped = audit.expected("timing_cap")
    assert {r["profile"] for r in capped} == {"rush", "pause"}
    assert capped == [dict(r, guard="startup_cap") for r in rows if r["profile"]]
    assert all(r["guard"] == ("none" if r["profile"] else "startup_cap") for r in rows)


def test_ledger_rejects_misalignment():
    grid = audit.expected("barn")
    audit.check_grid("barn", grid)
    with pytest.raises(ValueError):
        audit.check_grid("barn", grid[:-1])
    with pytest.raises(ValueError, match="identity"):
        audit.check_grid("barn", grid[::-1])
    row = dict(seed=1, course="gate_bend", scene_hash="a", planner_seed=1,
               profile="pause", traffic_hash="first")
    for change in ({"scene_hash": "b"}, {"planner_seed": 2}, {"traffic_hash": "second"}):
        with pytest.raises(ValueError, match="Unmatched"):
            audit.check_pairing([row, {**row, **change}])


def test_replicates_and_holdouts_share_a_seed_cluster():
    rows = [dict(course="gate_split", seed=1, split=d, outcome="success", steps=5,
                 swept_lo_L=0.024 if s == 31 else 0.025, s2_steps=2, training_seed=s)
            for s in (31, 47, 83) for d in ("a", "b", "c")]
    _, _, out = audit.aggregate(rows)
    assert (out["passes"], out["trials"], out["layouts"], out["clusters"]) == (6, 9, 3, 1)
    assert out["success"] == pytest.approx(200 / 3)
    with pytest.raises(ValueError, match="unbalanced"):
        audit.aggregate(rows[:-1])


def test_scaling_uses_realized_separation_and_unsaturated_ranks():
    entry = dict(d_avail_L=.35, d_stop_L=.5, tau_obs_star=.2, delta_d_star=-.55)
    np.testing.assert_allclose(audit.features([entry], "margin"), [[-.15, .2]])
    y = np.array([0., 1.])
    assert audit.scores(y, np.array([100., 200.]))["auc"] == 1
    assert audit.scores(y, np.array([100., 100.]))["auc"] == .5


def test_training_mask_survives_unified_checkpoint_loader(tmp_path, monkeypatch):
    domains = [(torch.ones(2, 4, 11, 11), torch.zeros(2, 15), torch.zeros(2, 8, 2),
                torch.zeros(2, 4, 64)) for _ in range(4)]
    monkeypatch.setattr(train, "load_four_domains", lambda *_: (
        domains, [.25] * 4, np.zeros(15), np.ones(15), {}))
    args = SimpleNamespace(root=tmp_path, device="cpu", out=tmp_path, seeds=[31],
                           route="field", steps=1, lr=.0004, drop_channel=2)
    train.train_backbone(args)
    assert all(torch.count_nonzero(d[0][:, 2]) == 0 and (d[0][:, 1] == 1).all() for d in domains)
    policy = UnifiedDCSVFPolicy.load(tmp_path / "backbone_field_drop2_s31.pt")
    field = np.zeros((4, 11, 11), np.float32)
    aux = np.zeros(15, np.float32)
    before = policy.propose_chunk(field, aux, min_linear_command=0.)[0]
    field[2] = 1.
    after = policy.propose_chunk(field, aux, min_linear_command=0.)[0]
    np.testing.assert_array_equal(before, after)
    assert (field[2] == 1).all()
