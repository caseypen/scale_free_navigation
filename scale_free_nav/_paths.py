"""Repository path helpers and automatic simulator path registration."""

from __future__ import annotations

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATORS_DIR = REPO_ROOT / "simulators"
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "flow_meta_v4_s4.pt"

MAG_CONFIG_ORIG = (
    SIMULATORS_DIR
    / "mag_robot_nav_configs"
    / "params_comparison"
    / "V84_original"
    / "original_sttrl.yaml"
)
MAG_CONFIG_BASE = (
    SIMULATORS_DIR
    / "mag_robot_nav_configs"
    / "params_baseline"
    / "STTRL_DVO"
    / "config.yaml"
)


def ensure_simulators_on_path() -> None:
    """Ensure vendored simulators (irsim, mag_robot_nav, barn_loader) are importable."""
    sim_str = str(SIMULATORS_DIR)
    if sim_str not in sys.path:
        sys.path.insert(0, sim_str)


def resolve_barn_root(barn_root: str | Path | None = None) -> Path | None:
    """Resolve an external BARN/DynaBARN dataset root from argument or BARN_ROOT env var."""
    raw = barn_root if barn_root is not None else os.environ.get("BARN_ROOT")
    if raw is None or str(raw).strip() == "":
        return None
    return Path(raw).expanduser().resolve()
