"""Scale-Free Physical Intelligence: DCSVF-FlowMPPI v4 (Buckingham-Pi Navigation)."""

from ._paths import (
    DEFAULT_CHECKPOINT,
    MAG_CONFIG_BASE,
    MAG_CONFIG_ORIG,
    REPO_ROOT,
    SIMULATORS_DIR,
    ensure_simulators_on_path,
    resolve_barn_root,
)
from .capabilities import (
    HOLDOUTS,
    RANGES,
    UNIVERSAL_RANGES,
    Capability,
    sample_capability,
    sample_universal_capability,
)
from .dwa import FixedScalePhysicalMPPI, PhysicalDWA
from .dynamics import DimensionlessDrive, DriveParameters
from .flow_policy import DCSVFFlowPolicy, FlowMPPIController
from .geometry import PolygonFootprint
from .representation import (
    FAR_POLAR_CHANNELS,
    Observation,
    far_polar_map,
    viability_field,
)
from .scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig

ensure_simulators_on_path()

__all__ = [
    "Capability",
    "DCSVFFlowPolicy",
    "DEFAULT_CHECKPOINT",
    "DimensionlessDrive",
    "DriveParameters",
    "FAR_POLAR_CHANNELS",
    "FixedScalePhysicalMPPI",
    "FlowMPPIController",
    "HOLDOUTS",
    "MAG_CONFIG_BASE",
    "MAG_CONFIG_ORIG",
    "Observation",
    "PhysicalDWA",
    "PolygonFootprint",
    "RANGES",
    "REPO_ROOT",
    "SIMULATORS_DIR",
    "ScaleFreeMPPIConfig",
    "ScaleFreeModalMPPI",
    "UNIVERSAL_RANGES",
    "ensure_simulators_on_path",
    "far_polar_map",
    "resolve_barn_root",
    "sample_capability",
    "sample_universal_capability",
    "viability_field",
]
