"""Causal isolation and persistence of the new routing options."""

import numpy as np
import pytest
import torch

from scale_free_nav import DCSVFFlowPolicy


def build(route):
    torch.manual_seed(747)
    return DCSVFFlowPolicy(
        encoding="v2",
        horizon=8,
        cond_dim=192,
        hidden_dim=256,
        n_blocks=4,
        use_far_polar=True,
        use_film=True,
        policy_type="unimodal_bc",
        context_route=route,
    ).eval()


@pytest.mark.parametrize("route", ["field", "local", "polar", "steering", "joint"])
def test_visible_branches_and_roundtrip(route, tmp_path):
    model = build(route)
    grid, aux, polar = (
        torch.randn(3, 4, 11, 11),
        torch.randn(3, 15),
        torch.randn(3, 4, 64),
    )
    saved = grid.clone()
    original = model.predict_bc(grid, aux, polar)
    new = model.predict_bc(grid, aux, -polar)
    if route in ("field", "local"):
        torch.testing.assert_close(new, original)
    if route == "steering":
        torch.testing.assert_close(new[:, ::2], original[:, ::2])
        assert not torch.allclose(new[:, 1::2], original[:, 1::2])
    if route in ("polar", "local"):
        altered = grid.clone()
        altered[:, 2] += 2.0
        torch.testing.assert_close(model.predict_bc(altered, aux, polar), original)
    if route == "joint":
        torch.testing.assert_close(
            model.bc_head(model.encode(grid, aux, polar)), original
        )
    torch.testing.assert_close(grid, saved)
    loss = model.flow_loss(grid, aux, torch.zeros(3, 8, 2), polar)
    torch.testing.assert_close(loss, original.square().mean())
    loss.backward()
    assert torch.isfinite(loss)
    model.save(tmp_path / "model.pt")
    recovered = DCSVFFlowPolicy.load(tmp_path / "model.pt")
    assert recovered.context_route == route
    pred = recovered.sample_chunks(
        grid[0], aux[0], obs_polar=polar[0], min_linear_command=-1.0, n_samples=1
    )
    np.testing.assert_allclose(
        pred.reshape(-1), original[0].clamp(-1.0, 1.0).detach().numpy(), atol=2.0e-6
    )


def test_disallow_routing_for_a_flow_head():
    with pytest.raises(ValueError):
        DCSVFFlowPolicy(context_route="field")
