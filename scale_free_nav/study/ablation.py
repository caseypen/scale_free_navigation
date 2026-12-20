"""Inputs for paired action-field ablations, shared by training and evaluation."""

from copy import copy

import numpy as np

MASKS = (
    "none",
    "field",
    "polar",
    "pi",
    "polar_cnn",
    "backup",
    "keep_backup",
    "permute",
)
# Retain the same spatial order at train and test. This keeps every number,
# but removes the regular adjacency of the two action axes.
ORDER = np.random.default_rng(7041).permutation(121)
_ORDERS = {121: ORDER}


def _perm_order(n_cells: int) -> np.ndarray:
    order = _ORDERS.get(n_cells)
    if order is None:
        order = np.random.default_rng(7041 + n_cells).permutation(n_cells)
        _ORDERS[n_cells] = order
    return order


def transform(spatial, aux, polar, mask, aux_mean):
    """Apply to [...,C,V,W] and [...,C,A] arrays without mutating inputs."""
    if mask not in MASKS:
        raise ValueError(mask)
    if mask == "polar_cnn":
        return np.ascontiguousarray(polar.swapaxes(-1, -2)), aux, polar
    if mask == "pi":
        aux = aux.copy()
        aux[..., 5:12] = aux_mean[5:12]
    elif mask == "polar":
        polar = np.zeros_like(polar)
    elif mask == "field":
        spatial = np.zeros_like(spatial)
    elif mask in ("backup", "keep_backup"):
        spatial = spatial.copy()
        if mask == "backup":
            spatial[..., 2, :, :] = 0.0
        else:
            spatial[..., [0, 1, 3], :, :] = 0.0
    elif mask == "permute":
        n_cells = spatial.shape[-2] * spatial.shape[-1]
        flat = spatial.reshape(*spatial.shape[:-2], n_cells)
        spatial = np.ascontiguousarray(flat[..., _perm_order(n_cells)].reshape(spatial.shape))
    return spatial, aux, polar


def inputs(obs, mask, policy):
    if mask == "none":
        return obs
    if (policy.encoding == "lidar_vel") != (mask == "polar_cnn"):
        raise ValueError("64-bin polar CNN requires the matching mask and checkpoint")
    if mask == "polar_cnn" and policy.scan_size != 64:
        raise ValueError("Expected 64 polar bins")
    view = copy(obs)
    spatial, view["aux"], view["polar"] = transform(
        obs["field"],
        obs["aux"],
        obs["polar"],
        mask,
        policy.aux_mean.detach().cpu().numpy(),
    )
    view["scan" if mask == "polar_cnn" else "field"] = spatial
    return view
