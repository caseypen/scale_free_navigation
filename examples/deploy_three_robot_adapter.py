"""Modular Three-Robot Deployment Runtime & <1 MB Adapter Exporter.

Demonstrates and enforces the core modular meta-prior architecture:
  - ONE shared frozen 2.28 MB Buckingham-Pi base (`runs/study/sr_unified/vfg_gru_s{31,47,83}.pt`)
  - THREE hot-swappable <1 MB (`248,496` params, `970.7 KB` FP32) Pi-FiLM + Head adapters:
      * `magrobot` (Zhou 6.0 x 3.0 mm magnetic microrobot)
      * `limo`     (AgileX Limo 0.322 x 0.220 m wheeled robot)
      * `scout`    (AgileX Scout Mini 0.612 x 0.580 m skid-steer robot)
  - Mathematically guaranteed 0.00% cross-robot catastrophic forgetting.

Usage:
  python examples/deploy_three_robot_adapter.py \
      --export-adapters --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from shapely.geometry import box
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale_free_nav import (
    DriveParameters,
    Observation,
    PolygonFootprint,
    ScaleFreeMPPIConfig,
    UNIVERSAL_RANGES,
    native,
    viability_field,
)
from scale_free_nav.study.guidance import LocalGeodesicGuidance
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

# Exact 18 trainable Pi-FiLM + Action-Chunk Head tensors (248,496 params = 970.7 KB FP32)
ADAPTER_PREFIXES = (
    "encoder.aux_net.",
    "encoder.geo_norm.",
    "encoder.geo_film.",
    "encoder.fuse.",
    "bc_head.",
)
PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")


@dataclass(frozen=True)
class RobotDeploymentProfile:
    robot_key: str
    display_name: str
    length_m: float
    width_m: float
    v_min_mps: float
    v_max_mps: float
    w_max_radps: float
    accel_mps2: float
    brake_mps2: float
    ang_accel_radps2: float
    linear_lag_s: float
    angular_lag_s: float
    dt_s: float
    clearance_m: float
    grid_size: int
    lookahead_L: float
    mppi_horizon: int
    mppi_dt_star: float

    @property
    def aspect(self) -> float:
        return self.width_m / self.length_m

    @property
    def min_v_cmd(self) -> float:
        return self.v_min_mps / max(1e-9, self.v_max_mps)

    def drive_parameters(self) -> DriveParameters:
        return DriveParameters(
            length=self.length_m,
            v_max=self.v_max_mps,
            omega_max=self.w_max_radps,
            acceleration=self.accel_mps2,
            braking=self.brake_mps2,
            angular_acceleration=self.ang_accel_radps2,
            linear_lag=self.linear_lag_s,
            angular_lag=self.angular_lag_s,
        )

    def footprint(self) -> PolygonFootprint:
        return PolygonFootprint(box(-0.5, -self.aspect / 2.0, 0.5, self.aspect / 2.0))


ROBOT_PROFILES: dict[str, RobotDeploymentProfile] = {
    "magrobot": RobotDeploymentProfile(
        robot_key="magrobot",
        display_name="Zhou 6.0 mm Magnetic Microrobot",
        length_m=0.006,
        width_m=0.003,
        v_min_mps=0.0,
        v_max_mps=0.00267,
        w_max_radps=2.0,
        accel_mps2=0.015,
        brake_mps2=0.015,
        ang_accel_radps2=12.0,
        linear_lag_s=0.05,
        angular_lag_s=0.05,
        dt_s=0.10,
        clearance_m=0.00045,
        grid_size=39,
        lookahead_L=2.2,
        mppi_horizon=8,
        mppi_dt_star=0.25,
    ),
    "limo": RobotDeploymentProfile(
        robot_key="limo",
        display_name="AgileX Limo (0.322 x 0.220 m)",
        length_m=0.322,
        width_m=0.220,
        v_min_mps=-0.25,
        v_max_mps=0.60,
        w_max_radps=0.80,
        accel_mps2=0.50,
        brake_mps2=0.50,
        ang_accel_radps2=1.00,
        linear_lag_s=0.04,
        angular_lag_s=0.04,
        dt_s=0.10,
        clearance_m=0.024,
        grid_size=75,
        lookahead_L=2.6,
        mppi_horizon=12,
        mppi_dt_star=0.24,
    ),
    "scout": RobotDeploymentProfile(
        robot_key="scout",
        display_name="AgileX Scout Mini (0.612 x 0.580 m)",
        length_m=0.612,
        width_m=0.580,
        v_min_mps=-0.20,
        v_max_mps=0.50,
        w_max_radps=0.50,
        accel_mps2=1.00,
        brake_mps2=1.00,
        ang_accel_radps2=5.00,
        linear_lag_s=0.04,
        angular_lag_s=0.04,
        dt_s=0.10,
        clearance_m=0.024,
        grid_size=75,
        lookahead_L=2.6,
        mppi_horizon=12,
        mppi_dt_star=0.24,
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def is_adapter_key(key: str) -> bool:
    return any(key.startswith(p) for p in ADAPTER_PREFIXES)


def canonical_source_checkpoints(seed: str) -> dict[str, Path]:
    runs = REPO_ROOT / "runs"
    return {
        "base": runs / "study" / "sr_unified" / f"vfg_gru_{seed}.pt",
        "magrobot": runs / f"ft_{seed}_all9_safeppo_v3" / "safe_ppo_film_head_60k.pt",
        "magrobot_s1": runs / f"ft_{seed}_all9_safeppo_v3" / "safe_ppo_film_head_100k.pt",
        "limo": runs / f"ft_limo_{seed}_safeppo_v2" / "limo_safe_ppo_film_head_30k.pt",
        "scout": runs / f"ft_scout_{seed}_safeppo_v2" / "scout_safe_ppo_film_head_30k.pt",
    }


def export_adapter(
    base_ckpt: Path,
    ft_ckpt: Path,
    out_path: Path,
    *,
    robot_key: str,
    seed: str,
    note: str = "",
) -> dict:
    """Extract ONLY the 18 trainable Pi-FiLM + Head tensors into a standalone <1 MB .pt file."""
    base_raw = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    ft_raw = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    base_bb = base_raw["backbone_state"]
    ft_bb = ft_raw["backbone_state"]

    adapter_state = {}
    frozen_max_diff = 0.0
    frozen_params = 0
    adapter_params = 0
    for k, v_ft in ft_bb.items():
        if is_adapter_key(k):
            adapter_state[k] = v_ft.detach().cpu().contiguous()
            adapter_params += int(v_ft.numel())
        else:
            diff = float((base_bb[k].float() - v_ft.float()).abs().max().item())
            frozen_max_diff = max(frozen_max_diff, diff)
            frozen_params += int(v_ft.numel())

    # Guardrail: frozen convolutional encoders must have undergone zero gradient updates
    # (allow <= 1e-5 for float32 EMA rounding only)
    assert frozen_max_diff < 1e-5, f"Unexpected drift in frozen encoder weights: {frozen_max_diff:.3e}"
    assert adapter_params == 248_496, f"Expected 248,496 adapter params, got {adapter_params}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "dcsvf_pi_film_head_adapter_v1",
        "robot_key": robot_key,
        "seed": seed,
        "base_ckpt_name": base_ckpt.name,
        "base_sha256": sha256_file(base_ckpt),
        "source_ft_ckpt": str(ft_ckpt.relative_to(REPO_ROOT)),
        "adapter_params": adapter_params,
        "frozen_backbone_params": frozen_params,
        "note": note,
        "adapter_state": adapter_state,
    }
    torch.save(payload, out_path)
    size_bytes = out_path.stat().st_size
    assert size_bytes < 1_048_576, f"Adapter exceeds 1 MiB ({size_bytes} bytes)"
    return {
        "robot_key": robot_key,
        "seed": seed,
        "adapter_path": str(out_path.relative_to(REPO_ROOT)),
        "adapter_params": adapter_params,
        "file_kb": round(size_bytes / 1024.0, 2),
        "file_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "frozen_max_ema_ulp": frozen_max_diff,
        "adapter_sha256": sha256_file(out_path),
    }


class ThreeRobotAdapterRuntime:
    """Single-base, hot-swappable multi-robot deployment runtime (0.00% cross-robot forgetting)."""

    def __init__(self, base_ckpt: str | Path, device: str = "cpu"):
        self.base_ckpt = Path(base_ckpt)
        self.device = device
        self.base_sha256 = sha256_file(self.base_ckpt)
        self.policy = UnifiedDCSVFPolicy.load(self.base_ckpt, device=device)
        self.policy.eval()
        # Snapshot exact frozen tensors + default base adapter for instant zero-forgetting reset
        self._base_adapter_state = {
            k: v.detach().clone()
            for k, v in self.policy.backbone.state_dict().items()
            if is_adapter_key(k)
        }
        self._frozen_snapshot = {
            k: v.detach().clone()
            for k, v in self.policy.backbone.state_dict().items()
            if not is_adapter_key(k)
        }
        self.active_adapter: str = "base_0shot"

    def reset_to_base(self) -> float:
        t0 = perf_counter()
        self.policy.backbone.load_state_dict(self._base_adapter_state, strict=False)
        self.policy.invalidate_cache()
        self.active_adapter = "base_0shot"
        return (perf_counter() - t0) * 1000.0

    def load_adapter(self, adapter_path: str | Path, *, verify_base_hash: bool = True) -> float:
        """Hot-swap a <1 MB robot adapter onto the frozen base in-place; returns swap latency (ms)."""
        t0 = perf_counter()
        payload = torch.load(adapter_path, map_location=self.device, weights_only=False)
        if payload.get("format") != "dcsvf_pi_film_head_adapter_v1":
            raise ValueError(f"Unsupported adapter format: {payload.get('format')}")
        if verify_base_hash and payload.get("base_sha256") != self.base_sha256:
            raise ValueError(
                f"Base checkpoint SHA-256 mismatch: expected {payload.get('base_sha256')[:12]}, "
                f"loaded {self.base_sha256[:12]}"
            )
        state = payload["adapter_state"]
        invalid = [k for k in state if not is_adapter_key(k)]
        if invalid:
            raise ValueError(f"Adapter attempts to overwrite frozen keys: {invalid}")
        self.policy.backbone.load_state_dict(state, strict=False)
        self.policy.invalidate_cache()
        self.active_adapter = f"{payload['robot_key']}_{payload['seed']}"
        return (perf_counter() - t0) * 1000.0

    def verify_frozen_untouched(self) -> float:
        """Return max absolute difference across ALL frozen convolutional weights (must be 0.0)."""
        cur = self.policy.backbone.state_dict()
        return max(
            float((cur[k].float() - ref.float()).abs().max().item())
            for k, ref in self._frozen_snapshot.items()
        )

    def build_controller(
        self,
        robot_key: str,
        adapter_path: str | Path | None = None,
        *,
        seed: int = 0,
    ) -> tuple[UnifiedScaleFreeController, RobotDeploymentProfile]:
        if robot_key not in ROBOT_PROFILES:
            raise KeyError(f"Unknown robot_key={robot_key}; choose from {list(ROBOT_PROFILES)}")
        if adapter_path is not None:
            self.load_adapter(adapter_path)
        else:
            self.reset_to_base()
        prof = ROBOT_PROFILES[robot_key]
        mppi_cfg = ScaleFreeMPPIConfig(
            horizon=prof.mppi_horizon,
            dt_star=prof.mppi_dt_star,
            n_samples=64,
            n_iters=2,
        )
        ctrl = UnifiedScaleFreeController(
            self.policy,
            mppi_config=mppi_cfg,
            seed=seed,
            margin=0.055,
            use_guidance=True,
            use_warm_start=True,
            use_dyn_screen=True,
            use_vor_gate=False,
            use_learned_frontier=False,
            enable_goal_lead=True,
        )
        ctrl.guidance = LocalGeodesicGuidance(
            grid_size=prof.grid_size,
            lookahead_L=prof.lookahead_L,
            enable_goal_lead=True,
        )
        return ctrl, prof


def _make_synthetic_obs(prof: RobotDeploymentProfile, rng: np.random.Generator):
    """Create a realistic dimensionless DCSVF observation + dense scan for self-testing."""
    phys = prof.drive_parameters()
    fp = prof.footprint()
    d_model = phys.dimensionless()
    dt_star = prof.dt_s / phys.time_scale

    angles = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    ranges = prof.length_m * rng.uniform(1.4, 5.5, size=len(angles))
    pts_b = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
    vels_b = np.zeros_like(pts_b)
    vels_b[:8] = rng.uniform(-0.2, 0.2, size=(8, 2)) * prof.v_max_mps
    goal_b = np.array([prof.length_m * 4.2, prof.length_m * 0.9], dtype=float)
    actual_vel = np.array([0.45 * prof.v_max_mps, 0.05 * prof.w_max_radps], dtype=float)
    prev_u = np.array([0.45, 0.05], dtype=np.float32)

    nav_dense = Observation.from_physical(
        phys, pts_b, actual_vel, goal_b, obstacle_velocity=vels_b, safety_clearance=prof.clearance_m
    )
    idx32 = np.linspace(0, len(pts_b), 32, endpoint=False, dtype=int)
    nav32 = Observation.from_physical(
        phys, pts_b[idx32], actual_vel, goal_b, obstacle_velocity=vels_b[idx32], safety_clearance=prof.clearance_m
    )
    pi_vals = [float(np.clip(getattr(d_model, k), *UNIVERSAL_RANGES[k])) for k in PI_KEYS]
    dist = float(np.linalg.norm(nav32.goal))
    heading = float(np.arctan2(nav32.goal[1], nav32.goal[0]))
    aux = np.r_[
        nav32.velocity, dist, np.sin(heading), np.cos(heading),
        pi_vals, float(np.clip(prof.aspect, *UNIVERSAL_RANGES["aspect"])), dt_star, prev_u,
    ].astype(np.float32)
    field = viability_field(
        d_model, fp, nav32, steps_per_phase=12, terminal_hold=0.5, min_linear_command=prof.min_v_cmd
    ).channels.astype(np.float32)
    return field, aux, d_model, fp, nav_dense, dt_star


def run_self_test(seed: str = "s31", n_iters: int = 40) -> dict:
    torch.set_num_threads(1)
    native.configure("compiled")
    src = canonical_source_checkpoints(seed)
    adapter_dir = REPO_ROOT / "runs" / "adapters"
    rt = ThreeRobotAdapterRuntime(src["base"], device="cpu")
    rng = np.random.default_rng(2026)

    results = {"seed": seed, "base_sha256": rt.base_sha256[:16], "parity": {}, "forgetting": {}, "latency_ms": {}}

    # 1. Exact parity check vs full 2.28 MB checkpoints + hot-swap timing
    cached_obs = {}
    first_mag_out = None
    for rk in ("magrobot", "limo", "scout"):
        prof = ROBOT_PROFILES[rk]
        field, aux, d_model, fp, nav_dense, dt_star = _make_synthetic_obs(prof, rng)
        cached_obs[rk] = (field, aux, d_model, fp, nav_dense, dt_star)

        ad_path = adapter_dir / f"{rk}_{seed}_adapter.pt"
        swap_ms = rt.load_adapter(ad_path)
        u_mod, _ = rt.policy.propose_chunk(field, aux, min_linear_command=prof.min_v_cmd)

        full_pol = UnifiedDCSVFPolicy.load(src[rk], device="cpu")
        full_pol.eval()
        u_full, _ = full_pol.propose_chunk(field, aux, min_linear_command=prof.min_v_cmd)

        max_diff = float(np.max(np.abs(u_mod - u_full)))
        assert max_diff < 1e-5, f"Parity failed for {rk}: max_diff={max_diff:.3e}"
        results["parity"][rk] = {"max_abs_diff": max_diff, "swap_ms": round(swap_ms, 3)}
        if rk == "magrobot":
            first_mag_out = u_mod.copy()

    # 2. Exact 0.00% Cross-Robot Forgetting Proof (magrobot -> limo -> scout -> magrobot)
    rt.load_adapter(adapter_dir / f"magrobot_{seed}_adapter.pt")
    field_m, aux_m, *_ = cached_obs["magrobot"]
    u_mag_after, _ = rt.policy.propose_chunk(field_m, aux_m, min_linear_command=ROBOT_PROFILES["magrobot"].min_v_cmd)
    forget_diff = float(np.max(np.abs(u_mag_after - first_mag_out)))
    frozen_diff = rt.verify_frozen_untouched()
    assert forget_diff == 0.0, f"Cross-robot forgetting detected: {forget_diff:.3e}"
    assert frozen_diff == 0.0, f"Frozen encoder mutated: {frozen_diff:.3e}"
    results["forgetting"] = {
        "magrobot_after_limo_scout_max_diff": forget_diff,
        "frozen_encoder_max_diff": frozen_diff,
    }

    # 3. Single-core CPU latency audit across all 3 robots (Pure Neural S1 & Full VFG)
    for rk in ("magrobot", "limo", "scout"):
        ctrl, prof = rt.build_controller(rk, adapter_dir / f"{rk}_{seed}_adapter.pt", seed=42)
        field, aux, d_model, fp, nav_dense, dt_star = cached_obs[rk]
        s1_times, full_times = [], []
        obs_dict = {"field": field, "aux": aux}
        prev_u = aux[-2:].astype(float)
        # Warmup
        rt.policy.propose_chunk(field, aux, min_linear_command=prof.min_v_cmd)
        ctrl.act(
            obs_dict, d_model, fp, nav_dense,
            aspect=prof.aspect, min_linear_command=prof.min_v_cmd, prev_u=prev_u, dt_star=dt_star,
        )
        for _ in range(n_iters):
            t0 = perf_counter()
            rt.policy.propose_chunk(field, aux, min_linear_command=prof.min_v_cmd)
            s1_times.append((perf_counter() - t0) * 1000.0)
            t1 = perf_counter()
            ctrl.act(
                obs_dict, d_model, fp, nav_dense,
                aspect=prof.aspect, min_linear_command=prof.min_v_cmd, prev_u=prev_u, dt_star=dt_star,
            )
            full_times.append((perf_counter() - t1) * 1000.0)
        results["latency_ms"][rk] = {
            "s1_nn_p50": round(float(np.median(s1_times)), 3),
            "s1_nn_p95": round(float(np.percentile(s1_times, 95)), 3),
            "ctrl_full_p50": round(float(np.median(full_times)), 3),
            "ctrl_full_p95": round(float(np.percentile(full_times, 95)), 3),
        }

    return results


def main():
    ap = argparse.ArgumentParser(description="Export <1 MB 3-robot adapters and run deployment self-test.")
    ap.add_argument("--export-adapters", action="store_true", help="Export standalone <1 MB adapters into runs/adapters/.")
    ap.add_argument("--all-seeds", action="store_true", help="Export adapters for all 3 seeds (s31, s47, s83) instead of s31 only.")
    ap.add_argument("--self-test", action="store_true", help="Verify parity, 0% forgetting, and single-core CPU latency.")
    ap.add_argument("--seed", default="s31", choices=("s31", "s47", "s83"))
    args = ap.parse_args()

    adapter_dir = REPO_ROOT / "runs" / "adapters"
    if args.export_adapters:
        seeds = ("s31", "s47", "s83") if args.all_seeds else (args.seed,)
        manifest = []
        for sd in seeds:
            src = canonical_source_checkpoints(sd)
            for rk, note in [
                ("magrobot", "Safe-PPO All-9 60k (90.22% All-9 + VFG; 3-seed canonical)"),
                ("limo", "Safe-PPO Limo 30k (85.42% strict + VFG; 3-seed canonical)"),
                ("scout", "Safe-PPO Scout 30k (84.90% strict, 0% CR; 3-seed canonical)"),
            ]:
                meta = export_adapter(
                    src["base"], src[rk], adapter_dir / f"{rk}_{sd}_adapter.pt",
                    robot_key=rk, seed=sd, note=note,
                )
                manifest.append(meta)
                print(
                    f"[EXPORT] {meta['adapter_path']} | params={meta['adapter_params']:,} | "
                    f"size={meta['file_kb']:.1f} KB ({meta['file_mb']:.3f} MB) | "
                    f"frozen_ulp={meta['frozen_max_ema_ulp']:.2e}"
                )
        (adapter_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote adapter manifest -> {adapter_dir / 'manifest.json'}")

    if args.self_test:
        res = run_self_test(seed=args.seed)
        print("\n=== THREE-ROBOT MODULAR ADAPTER SELF-TEST (PASS) ===")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
