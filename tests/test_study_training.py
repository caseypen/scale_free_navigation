import numpy as np
import torch

from examples.train_crossings import initialize, paired_indices, state_digest
from scale_free_nav import DEFAULT_CHECKPOINT, DCSVFFlowPolicy


def test_paired_schedule_not_affected_by_torch():
    first = paired_indices(47, 16, 20, 4, 30, 35, "cpu")
    torch.rand(16)
    other = paired_indices(47, 16, 20, 4, 30, 35, "cpu")
    assert first[-1] == other[-1]
    for i in (0, 1):
        assert torch.equal(first[i], other[i])
    assert first[-1] != paired_indices(48, 16, 20, 4, 30, 35, "cpu")[-1]


def test_matched_direct_head_same_weights_and_deterministic(tmp_path):
    torch.manual_seed(83)
    flow = initialize(DEFAULT_CHECKPOINT, "cpu", "flow", False, True)
    torch.manual_seed(83)
    direct = initialize(DEFAULT_CHECKPOINT, "cpu", "direct", False, True)
    assert state_digest(direct) == state_digest(flow)
    path = tmp_path / "det.pt"
    direct.eval().save(path)
    loaded = DCSVFFlowPolicy.load(path)
    arr = np.zeros((4, 11, 11))
    aux = np.zeros(15)
    u = loaded.sample_chunks(arr, aux, n_samples=4, min_linear_command=0.0)
    assert np.all(u[..., 0] >= 0.0)
    np.testing.assert_array_equal(
        u, np.repeat(direct.sample_chunks(arr, aux, min_linear_command=0.0), 4, axis=0)
    )
    sp = torch.zeros(3, *arr.shape)
    loss = direct.flow_loss(sp, torch.zeros(3, 15), torch.ones(3, direct.horizon, 2))
    loss.backward()
    assert direct.out_head[-1].weight.grad.norm() > 0
    assert direct.in_proj.weight.grad.norm() == 0
