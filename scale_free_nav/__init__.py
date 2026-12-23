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
from .occlusion import (
    OcclusionResult,
    apply_occlusion_peeking_guard,
    detect_occlusion_frontiers,
)
from .online_id import BayesianDriveID, DelayAwareDriveID, OnlinePlantID
from .representation import (
    FAR_POLAR_CHANNELS,
    Observation,
    backup_clearance_single,
    far_polar_map,
    hocbf_safe_closing_speed,
    lipschitz_cert_margin,
    lipschitz_constants,
    project_command_cbf,
    static_delayed_stop_distance,
    viability_field,
)
from .scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig

ensure_simulators_on_path()

__all__ = [
    "BayesianDriveID",
    "Capability",
    "DCSVFFlowPolicy",
    "DEFAULT_CHECKPOINT",
    "DelayAwareDriveID",
    "DimensionlessDrive",
    "DriveParameters",
    "FAR_POLAR_CHANNELS",
    "FixedScalePhysicalMPPI",
    "FlowMPPIController",
    "HOLDOUTS",
    "MAG_CONFIG_BASE",
    "MAG_CONFIG_ORIG",
    "Observation",
    "OcclusionResult",
    "OnlinePlantID",
    "PhysicalDWA",
    "PolygonFootprint",
    "RANGES",
    "REPO_ROOT",
    "SIMULATORS_DIR",
    "ScaleFreeMPPIConfig",
    "ScaleFreeModalMPPI",
    "UNIVERSAL_RANGES",
    "apply_occlusion_peeking_guard",
    "backup_clearance_single",
    "detect_occlusion_frontiers",
    "ensure_simulators_on_path",
    "far_polar_map",
    "hocbf_safe_closing_speed",
    "lipschitz_cert_margin",
    "lipschitz_constants",
    "project_command_cbf",
    "resolve_barn_root",
    "sample_capability",
    "sample_universal_capability",
    "static_delayed_stop_distance",
    "viability_field",
]
