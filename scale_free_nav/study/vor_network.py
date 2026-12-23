"""Unified Scale-Free DCSVF Student + Temporal GRU Frontier & Value-of-Replanning (VoR) Policy.

Architecture:
  - Backbone: Compact Pi-FiLM DCSVF Action-Field encoder (192-d) + deterministic 8-step BC head.
    When `context_route == "field"`, caches the constant zero-input polar branch embedding to
    eliminate redundant Conv1d passes on CPU while matching exact forward output (< 1e-6).
  - Temporal Branch: Projects 192-d cond -> 32-d, concatenates 8-d strictly causal normalized
    execution/progress/latency history -> 64-unit GRUCell (or memoryless MLP ablation).
  - Frontier Selector Head: Scores up to K=4 ego-centric visibility-frontier candidates (72->32->1).
  - Value-of-Replanning (VoR) Head: Predicts [risk_logit, delta_prog, delta_cost] from
    [z_t (64), u_s1 (2), backup_clr (1)] via 67->32->3 MLP.

Hard Safety Invariant:
  The physics braking viability screen and fast dynamic multi-backup check ALWAYS retain veto
  authority. The learned VoR head can only *request* helpful replanning (e.g., to escape
  moving-target lag or anticipate dynamic pinches); it can NEVER override a safety veto.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

from ..dynamics import DimensionlessDrive
from ..flow_policy import DCSVFFlowPolicy
from ..geometry import PolygonFootprint
from ..representation import Observation
from ..scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig
from .field_policy import (
    _cert_kwargs,
    _grid_progress_candidates,
    accepts,
    accepts_certified,
    certify_final_candidate_tier2,
    field_action,
    makes_progress,
    verify_candidate_tier2,
)
from .guidance import LocalGeodesicGuidance


HIST_DIM = 8
CAND_DIM = 8
MAX_CANDS = 4


def _bilinear_backup(channels: np.ndarray, action: np.ndarray) -> float:
    """Evaluate the predicted braking clearance channel at a continuous action (v, w)."""
    backup = channels[2]
    n = len(backup)
    u = np.clip((np.asarray(action, dtype=float) + 1.0) * 0.5 * (n - 1), 0.0, n - 1)
    i, j = np.minimum(np.floor(u).astype(int), n - 2)
    a, b = u[0] - i, u[1] - j
    val = (
        (1.0 - a) * (1.0 - b) * backup[i, j]
        + a * (1.0 - b) * backup[i + 1, j]
        + (1.0 - a) * b * backup[i, j + 1]
        + a * b * backup[i + 1, j + 1]
    )
    return float(val)


class TemporalTracker:
    """Maintains the 8-D strictly causal dimensionless temporal history vector."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._prev_gdist: float | None = None
        self._prev_gbearing: float | None = None
        self._prev_s2: float = 0.0
        self._stall_ticks: int = 0
        self._prev_pred_vel: np.ndarray | None = None

    def step_features(
        self,
        nav: Observation,
        dt_star: float,
        *,
        obs_age_star: float = 0.0,
        est_delay_star: float = 0.0,
    ) -> np.ndarray:
        dt = max(float(dt_star), 1e-3)
        v = float(nav.velocity[0])
        disp_L = abs(v) * dt
        gdist = float(np.hypot(nav.goal[0], nav.goal[1]))
        gbearing = float(math.atan2(nav.goal[1], nav.goal[0]))

        if self._prev_gdist is None:
            d_gdist = 0.0
            d_gbearing = 0.0
        else:
            # Positive when closing on goal
            d_gdist = float(np.clip((self._prev_gdist - gdist) / dt, -2.5, 2.5))
            diff_ang = (gbearing - self._prev_gbearing + math.pi) % (2.0 * math.pi) - math.pi
            d_gbearing = float(np.clip(diff_ang / dt, -4.0, 4.0))

        # Low progress detection whenever outside goal tolerance
        # Do not misclassify fast forward motion toward a sliding-carrot subgoal as a stall
        v_toward = v * math.cos(gbearing)
        if gdist > 0.25 and d_gdist < 0.12 and v_toward < 0.35:
            self._stall_ticks = min(self._stall_ticks + 1, 25)
        elif v_toward >= 0.35:
            self._stall_ticks = 0
        else:
            self._stall_ticks = max(0, self._stall_ticks - 2)

        if self._prev_pred_vel is not None:
            vel_res = float(np.clip(np.linalg.norm(nav.velocity - self._prev_pred_vel), 0.0, 2.0))
        else:
            vel_res = 0.0

        self._prev_gdist = gdist
        self._prev_gbearing = gbearing

        return np.array(
            [
                np.clip(disp_L, 0.0, 1.5),
                d_gdist / 2.0,
                d_gbearing / 3.0,
                self._prev_s2,
                self._stall_ticks / 10.0,
                np.clip(float(obs_age_star), 0.0, 2.0),
                np.clip(float(est_delay_star), 0.0, 2.0),
                vel_res,
            ],
            dtype=np.float32,
        )

    def record_execution(self, used_s2: bool, pred_next_vel: np.ndarray | None = None) -> None:
        self._prev_s2 = 1.0 if used_s2 else 0.0
        self._prev_pred_vel = None if pred_next_vel is None else np.asarray(pred_next_vel, dtype=float).copy()


class TemporalVoRHead(nn.Module):
    """Lightweight temporal memory (GRU or memoryless MLP) + Frontier Selector + VoR Gate."""

    def __init__(
        self,
        cond_dim: int = 192,
        proj_dim: int = 32,
        hidden_dim: int = 64,
        memory_mode: str = "gru",
    ):
        super().__init__()
        if memory_mode not in ("gru", "mlp"):
            raise ValueError(f"Unsupported memory_mode: {memory_mode}")
        self.cond_dim = int(cond_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.memory_mode = memory_mode

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
        )
        in_dim = proj_dim + HIST_DIM
        if memory_mode == "gru":
            self.rnn = nn.GRUCell(in_dim, hidden_dim)
        else:
            self.mlp_mem = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )

        self.frontier_head = nn.Sequential(
            nn.Linear(hidden_dim + CAND_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.vor_head = nn.Sequential(
            nn.Linear(hidden_dim + 3, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def step_memory(
        self,
        cond: torch.Tensor,
        hist: torch.Tensor,
        h_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = torch.cat([self.cond_proj(cond), hist], dim=-1)
        if self.memory_mode == "gru":
            if h_prev is None:
                h_prev = torch.zeros((x.shape[0], self.hidden_dim), dtype=x.dtype, device=x.device)
            return self.rnn(x, h_prev)
        return self.mlp_mem(x)

    def score_frontiers(
        self,
        z: torch.Tensor,
        cand_feats: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return masked logits (B, K) for local frontier candidates."""
        B, K, _ = cand_feats.shape
        z_exp = z[:, None, :].expand(B, K, self.hidden_dim)
        logits = self.frontier_head(torch.cat([z_exp, cand_feats], dim=-1)).squeeze(-1)
        return logits.masked_fill(~valid_mask, -1e9)

    def predict_vor(
        self,
        z: torch.Tensor,
        u_s1: torch.Tensor,
        backup_clr: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, 3): [risk_logit, delta_prog, delta_cost]."""
        if backup_clr.ndim == 1:
            backup_clr = backup_clr[:, None]
        return self.vor_head(torch.cat([z, u_s1, backup_clr], dim=-1))


class UnifiedDCSVFPolicy(nn.Module):
    """Self-contained frozen checkpoint combining DCSVF Action-Field Student + TemporalVoRHead."""

    def __init__(
        self,
        backbone: DCSVFFlowPolicy,
        vor_head: TemporalVoRHead | None = None,
        *,
        vor_weights: tuple[float, float, float] = (1.2, 0.9, 0.25),
        vor_threshold: float = 0.42,
    ):
        super().__init__()
        self.backbone = backbone
        self.vor_head = vor_head
        self.vor_weights = tuple(float(x) for x in vor_weights)
        self.vor_threshold = float(vor_threshold)
        self._cached_zero_polar: torch.Tensor | None = None

    def invalidate_cache(self) -> None:
        self._cached_zero_polar = None

    @torch.no_grad()
    def fast_encode(
        self,
        obs_spatial: torch.Tensor,
        aux: torch.Tensor,
        obs_polar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast inference encoder with cached zero-polar branch when context_route=='field'."""
        bb = self.backbone
        aux_n = (aux - bb.aux_mean) / bb.aux_std
        if bb.context_route == "field" and bb.encoder.use_far_polar:
            enc = bb.encoder
            sp = enc.spatial(obs_spatial)
            aux_h = enc.aux_net(aux_n)
            if self._cached_zero_polar is None or self._cached_zero_polar.device != sp.device or self._cached_zero_polar.dtype != sp.dtype:
                z_in = torch.zeros((1, 4, enc.polar_bins), dtype=sp.dtype, device=sp.device)
                self._cached_zero_polar = enc.polar_net(z_in)
            pol_h = self._cached_zero_polar.expand(sp.shape[0], -1)
            geo = torch.cat([sp, pol_h], dim=-1)
            if enc.use_film:
                gamma, beta = enc.geo_film(aux_h).chunk(2, dim=-1)
                geo = enc.geo_norm(geo) * (1.0 + gamma) + beta
            return enc.fuse(torch.cat([geo, aux_h], dim=-1))
        return bb.encode(obs_spatial, aux, obs_polar)

    @torch.no_grad()
    def propose_chunk(
        self,
        obs_spatial: np.ndarray,
        aux: np.ndarray,
        obs_polar: np.ndarray | None = None,
        *,
        min_linear_command: float = -1.0,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Return ((H, 2) action chunk, (1, cond_dim) embedding) in a single forward pass."""
        device = self.backbone.aux_mean.device
        sp_t = torch.as_tensor(obs_spatial, dtype=torch.float32, device=device)
        if sp_t.ndim == 3:
            sp_t = sp_t.unsqueeze(0)
        aux_t = torch.as_tensor(aux, dtype=torch.float32, device=device)
        if aux_t.ndim == 1:
            aux_t = aux_t.unsqueeze(0)
        pol_t = None
        if self.backbone.use_far_polar and self.backbone.context_route != "field" and obs_polar is not None:
            pol_t = torch.as_tensor(obs_polar, dtype=torch.float32, device=device)
            if pol_t.ndim == 2:
                pol_t = pol_t.unsqueeze(0)
        cond = self.fast_encode(sp_t, aux_t, pol_t)
        if self.backbone.policy_type == "unimodal_bc":
            u = self.backbone.bc_head(cond).reshape(self.backbone.horizon, 2).cpu().numpy()
        else:
            # Deterministic zero-latent rectified flow fallback if wrapping a flow backbone
            u = self.backbone.sample_chunks(
                obs_spatial, aux, obs_polar=obs_polar,
                n_samples=1, n_ode_steps=4, min_linear_command=min_linear_command, deterministic=True,
            )[0]
        u[:, 0] = np.clip(u[:, 0], float(min_linear_command), 1.0)
        u[:, 1] = np.clip(u[:, 1], -1.0, 1.0)
        return u.astype(float), cond

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bb = self.backbone
        bb_kwargs = {
            "encoding": bb.encoding,
            "horizon": bb.horizon,
            "cond_dim": bb.cond_dim,
            "hidden_dim": bb.hidden_dim,
            "n_blocks": bb.n_blocks,
            "policy_type": bb.policy_type,
            "scan_size": bb.scan_size,
            "use_far_polar": bb.use_far_polar,
            "polar_bins": bb.polar_bins,
            "polar_max_range": bb.polar_max_range,
            "use_film": bb.use_film,
            "context_route": bb.context_route,
        }
        payload = {
            "format": "unified_dcsvf_vor_v1",
            "backbone_kwargs": bb_kwargs,
            "backbone_state": bb.state_dict(),
            "vor_weights": self.vor_weights,
            "vor_threshold": self.vor_threshold,
        }
        if self.vor_head is not None:
            payload["vor_kwargs"] = {
                "cond_dim": self.vor_head.cond_dim,
                "proj_dim": self.vor_head.proj_dim,
                "hidden_dim": self.vor_head.hidden_dim,
                "memory_mode": self.vor_head.memory_mode,
            }
            payload["vor_state"] = self.vor_head.state_dict()
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "UnifiedDCSVFPolicy":
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        if ckpt.get("format") == "unified_dcsvf_vor_v1":
            bb = DCSVFFlowPolicy(**ckpt["backbone_kwargs"]).to(device)
            bb.load_state_dict(ckpt["backbone_state"])
            bb.eval()
            vor = None
            if "vor_kwargs" in ckpt:
                vor = TemporalVoRHead(**ckpt["vor_kwargs"]).to(device)
                vor.load_state_dict(ckpt["vor_state"])
                vor.eval()
            model = cls(
                bb,
                vor,
                vor_weights=tuple(ckpt.get("vor_weights", (1.2, 0.9, 0.25))),
                vor_threshold=float(ckpt.get("vor_threshold", 0.42)),
            )
            model.eval()
            return model
        # Backward-compatible load of plain DCSVFFlowPolicy checkpoint
        bb = DCSVFFlowPolicy(**ckpt["kwargs"]).to(device)
        bb.load_state_dict(ckpt["state_dict"])
        bb.eval()
        return cls(bb, None)


class UnifiedScaleFreeController:
    """One unified scale-free controller for IR-SIM, MagRobot, DynaBARN, and hardware transfer."""

    def __init__(
        self,
        policy: UnifiedDCSVFPolicy | None,
        *,
        mppi_config: ScaleFreeMPPIConfig | None = None,
        seed: int = 7,
        margin: float = 0.055,
        use_guidance: bool = True,
        use_warm_start: bool = True,
        use_dyn_screen: bool = True,
        use_vor_gate: bool = True,
        use_learned_frontier: bool = True,
        enable_goal_lead: bool = True,
        vor_threshold: float | None = None,
        gate_mode: str = "magic",
        field_kwargs: dict | None = None,
        use_s15_projection: bool = False,
        s15_cbf_rate: float | str = "hocbf",
        s15_dt_hold: float | None = None,
        s15_hocbf_scale: float = 0.85,
        s15_cbf_margin: float = 0.025,
        s15_weights: tuple[float, float] = (1.0, 0.35),
        s15_verify_mode: str = "tier2_brake",
        s15_progress_check: bool = True,
        use_occlusion_guard: bool = False,
        occ_v_peek: float = 0.28,
        occ_peek_buffer_L: float = 0.45,
        occ_hocbf_scale: float = 0.85,
    ):
        if gate_mode not in ("magic", "tier1", "tier1_tier2"):
            raise ValueError(f"Unknown gate_mode: {gate_mode}")
        if s15_verify_mode not in ("none", "brake", "tier2_brake", "full"):
            raise ValueError(f"Unknown s15_verify_mode: {s15_verify_mode}")
        self.policy = policy
        self.margin = float(margin)
        self.gate_mode = gate_mode
        self.field_kwargs = dict(field_kwargs or {})
        self.use_s15_projection = bool(use_s15_projection)
        self.s15_cbf_rate = s15_cbf_rate
        self.s15_dt_hold = s15_dt_hold
        self.s15_hocbf_scale = float(s15_hocbf_scale)
        self.s15_cbf_margin = float(s15_cbf_margin)
        self.s15_weights = tuple(float(x) for x in s15_weights)
        self.s15_verify_mode = s15_verify_mode
        self.s15_progress_check = bool(s15_progress_check)
        self.use_occlusion_guard = bool(use_occlusion_guard)
        self.occ_v_peek = float(occ_v_peek)
        self.occ_peek_buffer_L = float(occ_peek_buffer_L)
        self.occ_hocbf_scale = float(occ_hocbf_scale)
        self.use_guidance = bool(use_guidance)
        self.use_warm_start = bool(use_warm_start)
        self.use_dyn_screen = bool(use_dyn_screen)
        self.use_vor_gate = bool(use_vor_gate)
        self.use_learned_frontier = bool(use_learned_frontier)
        self.vor_threshold = vor_threshold
        self.mppi = ScaleFreeModalMPPI(
            mppi_config or ScaleFreeMPPIConfig(horizon=8, n_samples=64, n_iters=2),
            seed=seed,
        )
        self.guidance = LocalGeodesicGuidance(enable_goal_lead=enable_goal_lead)
        self.tracker = TemporalTracker()
        self.reset()

    def reset(self) -> None:
        self.prev_seq: np.ndarray | None = None
        self.h_mem: torch.Tensor | None = None
        self.total_steps = 0
        self.s2_triggers = 0
        self.vor_extra_triggers = 0
        self.physics_triggers = 0
        self.s15_attempts = 0
        self.s15_saves = 0
        self.s15_rej_nomod = 0
        self.s15_rej_prog = 0
        self.s15_rej_ode = 0
        self.occ_triggers = 0
        self._last_occ_modified = False
        self.s2_recovery_steps = 0
        self.s2_veto_interventions = 0
        self.uncertified_steps = 0
        self.last_trace: dict | None = None
        self.guidance.reset()
        self.tracker.reset()

    @torch.no_grad()
    def act(
        self,
        obs_dict: dict[str, np.ndarray],
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        nav_dense: Observation,
        *,
        aspect: float,
        min_linear_command: float,
        prev_u: np.ndarray,
        dt_star: float,
        obs_age_star: float = 0.0,
        est_delay_star: float = 0.0,
        force_s2: bool = False,
    ) -> tuple[np.ndarray, bool]:
        self.total_steps += 1
        channels = obs_dict["field"]

        # 1. Cheap O(M) static ring & causal goal-velocity update (~0.04 ms)
        eff_goal = (
            self.guidance.observe(nav_dense, turn_rate=drive.turn, aspect=aspect, dt_star=dt_star)
            if self.use_guidance
            else nav_dense.goal
        )
        hist = self.tracker.step_features(
            nav_dense, dt_star, obs_age_star=obs_age_star, est_delay_star=est_delay_star
        )

        # 2. Fast System-1 proposal (~1.5 ms)
        cond_t = None
        if self.policy is None:
            u_s1 = field_action(channels, drive.turn, nav_dense, prev_u, min_linear_command)
            chunk = None
        else:
            chunk, cond_t = self.policy.propose_chunk(
                obs_dict["field"],
                obs_dict["aux"],
                obs_polar=obs_dict.get("polar"),
                min_linear_command=min_linear_command,
            )
            u_s1 = chunk[0]

        u_s1_raw = np.asarray(u_s1, dtype=float).copy()
        cert_kw = _cert_kwargs(self.field_kwargs)
        cert_kw["obs_packet_age"] = float(obs_age_star)
        tier2_kw = {
            k: v for k, v in cert_kw.items()
            if k not in ("clearance_scale", "use_exact_offset", "stall_check")
        }

        # 3. Update temporal memory z_t (lightweight 64-unit GRU / MLP, < 0.05 ms)
        z_t = None
        if self.policy is not None and self.policy.vor_head is not None and cond_t is not None:
            hist_t = torch.as_tensor(hist, dtype=torch.float32, device=cond_t.device).unsqueeze(0)
            z_t = self.policy.vor_head.step_memory(cond_t, hist_t, self.h_mem)
            self.h_mem = z_t.detach()

        # 4. Physics Layer 1: Coarse field braking screen + anti-creep / progress-viability check
        #    (ALWAYS retains hard safety & progress veto authority).
        s1_cert_reason = "force_s2"
        if force_s2:
            physics_ok = False
        elif self.gate_mode == "magic":
            physics_ok = accepts(channels, u_s1, nav_dense, margin=self.margin)
            s1_cert_reason = "magic_pass" if physics_ok else "magic_reject"
        else:
            physics_ok, s1_cert_reason = accepts_certified(
                channels,
                u_s1,
                nav_dense,
                drive,
                fp,
                backup_raw=obs_dict.get("backup_raw"),
                backup_zero_raw=obs_dict.get("backup_zero_raw"),
                grid_obs_matched=bool(obs_dict.get("grid_obs_matched", False)),
                min_linear_command=min_linear_command,
                tier2=(self.gate_mode == "tier1_tier2"),
                **cert_kw,
            )
        s1_cert_ok = bool(physics_ok)
        if physics_ok:
            gdist_now = float(np.hypot(nav_dense.goal[0], nav_dense.goal[1]))
            if gdist_now > 0.15 and max(abs(float(u_s1[0])), abs(float(nav_dense.velocity[0]))) < 0.14:
                physics_ok = False
            else:
                backup_ch, prog_ch = channels[2], channels[3]
                axis = np.linspace(-1.0, 1.0, len(backup_ch))
                elig = (axis[:, None] >= min_linear_command - 1e-9) & (
                    backup_ch > math.tanh(self.margin / 0.15)
                )
                best_prog = float(np.max(prog_ch, where=elig, initial=0.0))
                if best_prog > 0.15:
                    uc = np.clip((u_s1 + 1.0) * 0.5, 0.0, 1.0) * (len(axis) - 1)
                    ci, cj = np.minimum(np.floor(uc).astype(int), len(axis) - 2)
                    ca, cb = float(uc[0] - ci), float(uc[1] - cj)
                    cand_prog = float(
                        (1.0 - ca) * (1.0 - cb) * prog_ch[ci, cj]
                        + ca * (1.0 - cb) * prog_ch[ci + 1, cj]
                        + (1.0 - ca) * cb * prog_ch[ci, cj + 1]
                        + ca * cb * prog_ch[ci + 1, cj + 1]
                    )
                    if cand_prog < 0.35 * best_prog:
                        physics_ok = False

        # 5. Physics Layer 2: Dynamic-only & dense-scan anti-aliasing verification + static-stall escape.
        #    When sensor resolution exceeds the 32-ray DCSVF discretization (M > 48), guard moving rays
        #    with (a) a dimensionless TTC*-CPA oncoming corridor screen (catching fast oncoming movers
        #    before braking distance is violated) and (b) a dynamic-only multi-backup cushion so fast
        #    movers cannot alias between subsampled beams.
        ttc_bypass_s15 = False
        if physics_ok and self.use_dyn_screen and len(nav_dense.points) > 0:
            obs_spd = (
                np.linalg.norm(nav_dense.obstacle_velocity, axis=-1)
                if len(nav_dense.obstacle_velocity)
                else np.zeros(0)
            )
            pts_d = np.linalg.norm(nav_dense.points, axis=-1)
            dense_scan = len(nav_dense.points) > 48
            if dense_scan and len(obs_spd) > 0 and obs_age_star <= 1e-6:
                fast_m = obs_spd >= max(self.mppi.cfg.dyn_speed_thresh, 0.35)
                if np.any(fast_m):
                    pf = nav_dense.points[fast_m]
                    vf = nav_dense.obstacle_velocity[fast_m]
                    v_rel = vf - np.array([float(nav_dense.velocity[0]), 0.0])[None, :]
                    df = pts_d[fast_m]
                    dot_pv = pf[:, 0] * v_rel[:, 0] + pf[:, 1] * v_rel[:, 1]
                    v_close = -dot_pv / np.maximum(df, 1e-6)
                    vr2 = np.sum(v_rel * v_rel, axis=-1)
                    t_cpa = np.clip(-dot_pv / np.maximum(vr2, 1e-6), 0.0, 4.5)
                    d_cpa = np.linalg.norm(pf + v_rel * t_cpa[:, None], axis=-1)
                    if np.any((v_close > 0.65) & (df / np.maximum(v_close, 1e-4) < 3.6) & (d_cpa < 1.15) & (df < 8.5)):
                        physics_ok = False
                        ttc_bypass_s15 = True
            dyn_mask = (
                (obs_spd >= self.mppi.cfg.dyn_speed_thresh) & (pts_d <= (3.4 if dense_scan else 2.6))
                if len(obs_spd) > 0
                else np.zeros(len(pts_d), dtype=bool)
            )
            near_dyn = bool(np.any(dyn_mask))
            if physics_ok and (not near_dyn) and self.tracker._stall_ticks >= 4:
                physics_ok = False
            dense_close = bool(dense_scan and float(np.min(pts_d)) <= 1.6)
            if physics_ok and (near_dyn or dense_close):
                seq_chk = chunk if chunk is not None else u_s1
                safe_seq, _ = self.mppi.certify_sequence(
                    drive,
                    fp,
                    nav_dense,
                    seq_chk,
                    prev_u=prev_u,
                    min_linear_command=min_linear_command,
                    dt_sim_star=dt_star,
                )
                if not safe_seq:
                    physics_ok = False
                elif near_dyn:
                    nav_dyn = replace(
                        nav_dense,
                        points=nav_dense.points[dyn_mask],
                        obstacle_velocity=nav_dense.obstacle_velocity[dyn_mask],
                        obstacle_accel=(
                            None
                            if nav_dense.obstacle_accel is None
                            else nav_dense.obstacle_accel[dyn_mask]
                        ),
                        obstacle_tube=(
                            None
                            if nav_dense.obstacle_tube is None
                            else nav_dense.obstacle_tube[dyn_mask]
                        ),
                    )
                    if dense_scan:
                        safe_d, min_clr_d = self.mppi.certify_sequence(
                            drive,
                            fp,
                            nav_dyn,
                            seq_chk,
                            prev_u=prev_u,
                            min_linear_command=min_linear_command,
                            dt_sim_star=dt_star,
                        )
                        if (not safe_d) or (min_clr_d < 0.44):
                            physics_ok = False
                        else:
                            _, interv, mb_clr = self.mppi.certify_action_with_brake(
                                drive,
                                fp,
                                nav_dyn,
                                u_s1,
                                dt_sim_star=dt_star,
                                min_linear_command=min_linear_command,
                            )
                            if interv or mb_clr < 0.28:
                                physics_ok = False
                    else:
                        _, interv, mb_clr = self.mppi.certify_action_with_brake(
                            drive,
                            fp,
                            nav_dyn,
                            u_s1,
                            dt_sim_star=dt_star,
                            min_linear_command=min_linear_command,
                        )
                        if interv or mb_clr < 0.02:
                            physics_ok = False

        # 5.5 System-1.5: Fast closed-form dimensionless CBF projection + Iron Rule #2 ODE check
        u_s15_cand = None
        s15_used = False
        s15_cert_ok = False
        if (not physics_ok) and (not force_s2) and (not ttc_bypass_s15) and self.use_s15_projection:
            from ..representation import project_command_cbf

            self.s15_attempts += 1
            stalled_far = (
                float(np.hypot(nav_dense.goal[0], nav_dense.goal[1])) > 0.65
                and max(abs(float(u_s1[0])), abs(float(nav_dense.velocity[0]))) < 0.16
                and self.tracker._stall_ticks >= 2
            )
            if not stalled_far:
                dt_h = (
                    float(self.s15_dt_hold)
                    if self.s15_dt_hold is not None
                    else (0.8 if self.s15_verify_mode == "full" else float(dt_star))
                )
                proj_kw = {
                    k: v
                    for k, v in self.field_kwargs.items()
                    if k
                    in (
                        "dyn_speed_thresh",
                        "dyn_const_buffer",
                        "dyn_conformal_q",
                        "dt_ref_star",
                        "dyn_conformal_t_cap",
                        "dyn_conformal_cap",
                        "vel_gain",
                    )
                }
                u_proj, modified, _ = project_command_cbf(
                    drive,
                    fp,
                    nav_dense,
                    u_s1,
                    cbf_rate=self.s15_cbf_rate,
                    dt_hold=dt_h,
                    hocbf_scale=self.s15_hocbf_scale,
                    cbf_margin=self.s15_cbf_margin,
                    weights=self.s15_weights,
                    min_linear_command=min_linear_command,
                    obs_packet_age=obs_age_star,
                    **proj_kw,
                )
                if not modified:
                    self.s15_rej_nomod += 1
                else:
                    u_s15_cand = np.asarray(u_proj, dtype=float).copy()
                    gdist_now = float(np.hypot(nav_dense.goal[0], nav_dense.goal[1]))
                    anti_creep = not (
                        gdist_now > 0.45
                        and max(abs(float(u_proj[0])), abs(float(nav_dense.velocity[0]))) < 0.14
                    )
                    prog_ok = anti_creep and (
                        (not self.s15_progress_check)
                        or makes_progress(channels, u_proj, margin=0.02, min_v=min_linear_command)
                    )
                    if not prog_ok:
                        self.s15_rej_prog += 1
                    else:
                        ode_ok = False
                        if self.s15_verify_mode == "none":
                            # Negative control P1-bad: trust 1st-order CBF projection without ODE check!
                            ode_ok = True
                        elif self.s15_verify_mode == "brake":
                            _, interv, mb_clr = self.mppi.certify_action_with_brake(
                                drive,
                                fp,
                                nav_dense,
                                u_proj,
                                dt_sim_star=dt_star,
                                min_linear_command=min_linear_command,
                            )
                            ode_ok = (not interv) and (mb_clr > 0.025)
                        elif self.s15_verify_mode == "tier2_brake":
                            t2_ok, _, _ = verify_candidate_tier2(
                                u_proj,
                                nav_dense,
                                drive,
                                fp,
                                min_linear_command=min_linear_command,
                                **tier2_kw,
                            )
                            if t2_ok:
                                _, interv, mb_clr = self.mppi.certify_action_with_brake(
                                    drive,
                                    fp,
                                    nav_dense,
                                    u_proj,
                                    dt_sim_star=dt_star,
                                    min_linear_command=min_linear_command,
                                )
                                ode_ok = (not interv) and (mb_clr > 0.02)
                        elif self.s15_verify_mode == "full":
                            t2_ok = True
                            if self.gate_mode != "magic":
                                t2_ok, _, _ = verify_candidate_tier2(
                                    u_proj,
                                    nav_dense,
                                    drive,
                                    fp,
                                    min_linear_command=min_linear_command,
                                    **tier2_kw,
                                )
                            if t2_ok:
                                safe_seq, min_clr = self.mppi.certify_sequence(
                                    drive,
                                    fp,
                                    nav_dense,
                                    u_proj,
                                    prev_u=prev_u,
                                    min_linear_command=min_linear_command,
                                    dt_sim_star=dt_star,
                                )
                                if safe_seq and min_clr > 0.03:
                                    _, interv, mb_clr = self.mppi.certify_action_with_brake(
                                        drive,
                                        fp,
                                        nav_dense,
                                        u_proj,
                                        dt_sim_star=dt_star,
                                        min_linear_command=min_linear_command,
                                    )
                                    ode_ok = (not interv) and (mb_clr > 0.03)
                        if ode_ok:
                            u_s1 = u_proj
                            physics_ok = True
                            s15_used = True
                            s15_cert_ok = (
                                self.gate_mode != "magic"
                                and self.s15_verify_mode in ("full", "tier2_brake")
                            )
                            self.s15_saves += 1
                        else:
                            self.s15_rej_ode += 1
            else:
                self.s15_rej_prog += 1

        # 6. Learned Value-of-Replanning (VoR) Gate (can ONLY request helpful extra S2, never veto safety!)
        vor_trigger = False
        if physics_ok and self.use_vor_gate and z_t is not None:
            b_clr = _bilinear_backup(channels, u_s1)
            u_t = torch.as_tensor(u_s1, dtype=torch.float32, device=z_t.device).unsqueeze(0)
            b_t = torch.tensor([[b_clr]], dtype=torch.float32, device=z_t.device)
            pred = self.policy.vor_head.predict_vor(z_t, u_t, b_t)[0]
            p_risk = float(torch.sigmoid(pred[0]).item())
            d_prog = float(pred[1].item())
            d_cost = float(torch.sigmoid(pred[2]).item())
            wr, wp, wc = self.policy.vor_weights
            utility = wr * p_risk + wp * max(0.0, d_prog) - wc * d_cost
            thresh = self.policy.vor_threshold if self.vor_threshold is None else float(self.vor_threshold)
            if utility > thresh:
                vor_trigger = True

        if physics_ok and not vor_trigger:
            occ_mod = False
            u_pre_occ = np.asarray(u_s1, dtype=float).copy()
            if self.use_occlusion_guard:
                u_s1 = self._apply_occlusion_guard(
                    u_s1,
                    drive,
                    fp,
                    nav_dense,
                    dt_star=dt_star,
                    min_linear_command=min_linear_command,
                    tier2_kw=None if self.gate_mode == "magic" else tier2_kw,
                )
                occ_mod = bool(self._last_occ_modified)
            src = ("s15_occ" if s15_used else "s1_occ") if occ_mod else ("s15" if s15_used else "s1")
            if self.gate_mode == "magic":
                s1_final_ok = False
                s1_final_reason = "magic_heuristic"
            elif s15_used and not s15_cert_ok and not occ_mod:
                s1_final_ok = False
                s1_final_reason = f"s15_{self.s15_verify_mode}_unverified"
            else:
                s1_final_ok = True
                s1_final_reason = "tier2" if (s15_used or occ_mod) else s1_cert_reason
            if self.gate_mode != "magic" and not s1_final_ok:
                self.uncertified_steps += 1
            self.last_trace = {
                "u_s1_raw": u_s1_raw,
                "s1_cert_ok": s1_cert_ok,
                "s1_cert_reason": s1_cert_reason,
                "u_s15": u_s15_cand,
                "s15_used": s15_used,
                "s15_cert_ok": s15_cert_ok,
                "u_s2": None,
                "s2_used": False,
                "s2_clear": None,
                "s2_recovery": False,
                "u_pre_occ": u_pre_occ,
                "occ_modified": occ_mod,
                "u_final": np.asarray(u_s1, dtype=float).copy(),
                "final_cert_ok": s1_final_ok,
                "final_cert_reason": s1_final_reason,
                "final_source": src,
                "veto_applied": False,
                "uncertified_event": bool(self.gate_mode != "magic" and not s1_final_ok),
            }
            next_st = drive.step(np.r_[0.0, 0.0, 0.0, nav_dense.velocity], u_s1, dt_star)
            self.tracker.record_execution(False, next_st[3:])
            self.prev_seq = None if chunk is None else np.vstack([chunk[1:], chunk[-1:]])
            return u_s1, False

        # 7. System 2: Guided Neural-Warm-Started Modal-MPPI (SAME 64x2 budget!)
        self.s2_triggers += 1
        if not physics_ok:
            self.physics_triggers += 1
        else:
            self.vor_extra_triggers += 1

        g_goal = None
        if self.use_guidance:
            gres = self.guidance.query()
            if gres.occluded:
                if self.use_learned_frontier and z_t is not None and int(np.sum(gres.valid_mask)) >= 2:
                    cf_t = torch.as_tensor(gres.features, dtype=torch.float32, device=z_t.device).unsqueeze(0)
                    vm_t = torch.as_tensor(gres.valid_mask, dtype=torch.bool, device=z_t.device).unsqueeze(0)
                    logits = self.policy.vor_head.score_frontiers(z_t, cf_t, vm_t)[0]
                    probs = torch.softmax(logits, dim=-1)
                    best_k = int(torch.argmax(probs).item())
                    # Residual physics prior: keep shortest geodesic path (cand 0) unless GRU is confident in alt frontier
                    if best_k != 0 and float(probs[best_k].item()) < 0.70:
                        best_k = 0
                    g_goal = gres.candidates[best_k]
                else:
                    g_goal = gres.guide_goal
            elif not np.allclose(eff_goal, nav_dense.goal):
                g_goal = eff_goal

        props = chunk[None, :, :] if (self.use_warm_start and chunk is not None) else None
        plan = self.mppi.solve(
            drive,
            fp,
            nav_dense,
            min_linear_command=min_linear_command,
            prev_u=prev_u,
            warm_start=self.prev_seq,
            proposals=props,
            dt_sim_star=dt_star,
            guide_goal=g_goal,
        )
        self.prev_seq = np.vstack([plan["sequence"][1:], plan["sequence"][-1:]])
        cands = plan.get("candidate_actions")
        if chunk is not None and cands is not None and len(cands) > 0:
            extra = np.vstack([chunk[0:1], cands])
        elif chunk is not None:
            extra = chunk[0:1]
        else:
            extra = cands
        u, _, mb_clr = self.mppi.certify_action_with_brake(
            drive,
            fp,
            nav_dense,
            plan["action"],
            dt_sim_star=dt_star,
            min_linear_command=min_linear_command,
            extra_candidates=extra,
        )
        u_s2 = np.asarray(u, dtype=float).copy()
        occ_mod = False
        if self.use_occlusion_guard:
            u = self._apply_occlusion_guard(
                u,
                drive,
                fp,
                nav_dense,
                dt_star=dt_star,
                min_linear_command=min_linear_command,
                tier2_kw=None if self.gate_mode == "magic" else tier2_kw,
            )
            occ_mod = bool(self._last_occ_modified)
        s2_clear = bool(plan.get("clear", False))
        s2_recovery = (not s2_clear) or (float(mb_clr) <= 0.0)
        veto_audit: dict = {
            "veto_applied": False,
            "uncertified_event": False,
        }
        if self.gate_mode != "magic":
            primary_src = "s2_occ" if occ_mod else "s2_certified"
            cand_pool: list[tuple[str, np.ndarray]] = [(primary_src, u)]
            if occ_mod:
                cand_pool.append(("s2_pre_occ", u_s2))
            for scale in (0.75, 0.50, 0.25):
                cand_pool.append(
                    (f"damp_{int(scale * 100)}", np.array([scale * float(u_s2[0]), float(u_s2[1])], dtype=float))
                )
            if extra is not None and len(extra) > 0:
                arr = np.asarray(extra, dtype=float).reshape(-1, 2)
                order = np.argsort(np.linalg.norm(arr - u_s2[None, :], axis=-1))
                for idx_k in order[:6]:
                    cand_pool.append((f"mppi_{int(idx_k)}", arr[idx_k]))
            cand_pool.extend(
                _grid_progress_candidates(channels, min_linear_command=min_linear_command, top_k=6)
            )
            cand_pool.append(("zero_steer", np.array([0.0, float(u_s2[1])], dtype=float)))
            cand_pool.append(("zero_brake", np.array([0.0, 0.0], dtype=float)))
            cand_pool.append(("zero_turn_l", np.array([0.0, 1.0], dtype=float)))
            cand_pool.append(("zero_turn_r", np.array([0.0, -1.0], dtype=float)))
            if min_linear_command < -1e-6:
                cand_pool.append(("rev_brake", np.array([float(min_linear_command), 0.0], dtype=float)))
            u, final_cert_ok, final_cert_reason, final_source, veto_audit = certify_final_candidate_tier2(
                cand_pool,
                nav_dense,
                drive,
                fp,
                min_linear_command=min_linear_command,
                **tier2_kw,
            )
            if veto_audit["veto_applied"]:
                self.s2_veto_interventions += 1
            if not final_cert_ok:
                self.uncertified_steps += 1
                s2_recovery = True
        else:
            final_cert_ok = False
            final_cert_reason = "magic_heuristic"
            final_source = "s2_recovery_magic" if s2_recovery else ("s2_occ_magic" if occ_mod else "s2_magic")
        if s2_recovery:
            self.s2_recovery_steps += 1
        self.last_trace = {
            "u_s1_raw": u_s1_raw,
            "s1_cert_ok": s1_cert_ok,
            "s1_cert_reason": s1_cert_reason,
            "u_s15": u_s15_cand,
            "s15_used": False,
            "s15_cert_ok": False,
            "u_s2": u_s2,
            "s2_used": True,
            "s2_clear": s2_clear,
            "s2_recovery": s2_recovery,
            "u_pre_occ": u_s2,
            "occ_modified": occ_mod,
            "u_final": np.asarray(u, dtype=float).copy(),
            "final_cert_ok": final_cert_ok,
            "final_cert_reason": final_cert_reason,
            "final_source": final_source,
            **veto_audit,
        }
        next_st = drive.step(np.r_[0.0, 0.0, 0.0, nav_dense.velocity], u, dt_star)
        self.tracker.record_execution(True, next_st[3:])
        return u, True

    def _apply_occlusion_guard(
        self,
        u: np.ndarray,
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        nav_dense: Observation,
        *,
        dt_star: float,
        min_linear_command: float,
        tier2_kw: dict | None = None,
    ) -> np.ndarray:
        """Apply dimensionless blind-corner HOCBF peeking guard while keeping visible safety strictly top-priority."""
        from ..occlusion import apply_occlusion_peeking_guard, detect_occlusion_frontiers

        self._last_occ_modified = False
        occ = detect_occlusion_frontiers(
            drive,
            fp,
            nav_dense,
            dt_hold=dt_star,
            v_peek=self.occ_v_peek,
            peek_buffer_L=self.occ_peek_buffer_L,
            hocbf_scale=self.occ_hocbf_scale,
        )
        u_occ, modified = apply_occlusion_peeking_guard(
            u, occ, v_cur=float(nav_dense.velocity[0]), min_linear_command=min_linear_command
        )
        if not modified:
            return u
        # Iron Rule #2: visible collision avoidance strictly overrides blind-corner caution!
        if tier2_kw is not None:
            t2_ok, _, _ = verify_candidate_tier2(
                u_occ,
                nav_dense,
                drive,
                fp,
                min_linear_command=min_linear_command,
                **tier2_kw,
            )
            if not t2_ok:
                return u
        _, interv, mb_clr = self.mppi.certify_action_with_brake(
            drive,
            fp,
            nav_dense,
            u_occ,
            dt_sim_star=dt_star,
            min_linear_command=min_linear_command,
        )
        if (not interv) and mb_clr > 0.02:
            self.occ_triggers += 1
            self._last_occ_modified = True
            return u_occ
        return u
