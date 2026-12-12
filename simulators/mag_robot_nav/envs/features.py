"""Observation-ablation configuration and feature composition utilities.

The ablation deliberately distinguishes the physical sensor resolution
(``raw_ray_count``) from the number of LiDAR channels consumed by STTRL
(``effective_lidar_dim``).  This prevents a dual representation from being
mistaken for a higher-resolution sensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


VALID_FEATURE_MODES = frozenset({"baseline", "signed", "dual"})


@dataclass(frozen=True)
class FeatureSpec:
    """Resolved observation feature settings."""

    mode: str
    raw_ray_count: int
    effective_lidar_dim: int
    clearance_max: float

    @property
    def feature_count(self) -> int:
        return self.effective_lidar_dim


def resolve_feature_spec(config: Mapping) -> FeatureSpec:
    """Validate and resolve the feature settings in a loaded config.

    ``network_param.lidar_dim`` is treated as derived state and must agree
    with the selected mode.  A stale value fails loudly instead of allowing a
    checkpoint and environment to silently disagree about the observation.
    """
    feature = config.get("feature", {})
    mode = feature.get("mode", config.get("experiment", {}).get("feature_mode"))
    if mode not in VALID_FEATURE_MODES:
        raise ValueError(
            "feature.mode must be exactly one of baseline, signed, dual; "
            f"got {mode!r}"
        )

    raw_ray_count = int(feature.get("raw_ray_count", 360))
    if raw_ray_count <= 0 or 360 % raw_ray_count != 0:
        raise ValueError("feature.raw_ray_count must be a positive divisor of 360")

    expected_dim = raw_ray_count * (2 if mode == "dual" else 1)
    configured_dim = int(config["network_param"]["lidar_dim"])
    configured_input_dim = int(config["network_param"].get("lidar_input_shape", configured_dim))
    if configured_input_dim != expected_dim:
        raise ValueError(
            "network_param.lidar_input_shape mismatch: "
            f"mode={mode!r}, raw_ray_count={raw_ray_count} requires "
            f"{expected_dim}, got {configured_input_dim}"
        )
    if configured_dim != expected_dim:
        raise ValueError(
            "network_param.lidar_dim mismatch: "
            f"mode={mode!r}, raw_ray_count={raw_ray_count} requires "
            f"{expected_dim}, got {configured_dim}"
        )

    clearance_max = float(feature.get("clearance_max", 0.0))
    if clearance_max <= 0:
        raise ValueError("feature.clearance_max must be positive")

    return FeatureSpec(mode, raw_ray_count, expected_dim, clearance_max)


def compose_lidar_features(
    distance_normalized: np.ndarray,
    signed_normalized: np.ndarray | None,
    mode: str,
) -> np.ndarray:
    """Compose normalized LiDAR channels in the documented mode layout.

    The dual representation is ``[all distance rays, all signed rays]``.
    Keeping each representation contiguous matches the existing STTRL
    encoder's one-dimensional channel input and makes exact section-wise
    equivalence testable.
    """
    if mode not in VALID_FEATURE_MODES:
        raise ValueError(f"Unknown feature mode: {mode!r}")
    distance = np.asarray(distance_normalized, dtype=np.float64)
    if mode == "baseline":
        return distance.copy()
    if signed_normalized is None:
        raise ValueError(f"signed features are required for mode={mode!r}")
    signed = np.asarray(signed_normalized, dtype=np.float64)
    if signed.shape != distance.shape:
        raise ValueError(
            "distance and signed feature shapes must match; "
            f"got {distance.shape} and {signed.shape}"
        )
    return signed.copy() if mode == "signed" else np.concatenate((distance, signed))
