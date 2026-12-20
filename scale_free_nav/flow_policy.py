"""Lightweight Dimensionless Conditional Rectified Flow Matching Policy (DCSVF-FlowPolicy)
and Adaptive Dual-System Controller (FlowMPPIController).

Amortizes ScaleFreeModalMPPI into a fast (~2-4 ms) multimodal action-chunk generator
conditioned strictly on scale-free DCSVF observations (field + aux), with optional
unimodal regression (BC) and raw LiDAR+vp controls for clean scientific ablations.
"""

from pathlib import Path
import math

import numpy as np
import torch
from torch import nn

from .dynamics import DimensionlessDrive
from .geometry import PolygonFootprint
from .representation import Observation, far_polar_map
from .scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = t[:, None] * freqs[None, :] * 10.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _FiLMResBlock(nn.Module):
    def __init__(self, hidden: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.film = nn.Linear(cond_dim, 2 * hidden)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale) + shift
        h = self.fc1(self.act(h))
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


class DCSVFCondEncoder(nn.Module):
    """Encodes near-field V2 viability field (C, N, N) [or LiDAR scan (32, 4)],
    optional far-field dual-scale polar map (4, 64), and 15-D dimensionless aux with optional Pi-FiLM."""

    def __init__(
        self,
        encoding: str = "v2",
        cond_dim: int = 128,
        scan_size: int = 32,
        *,
        field_channels: int = 4,
        grid_size: int = 11,
        adaptive_pool: bool | None = None,
        use_far_polar: bool = False,
        polar_bins: int = 64,
        use_film: bool = False,
    ):
        super().__init__()
        self.encoding = encoding
        self.field_channels = int(field_channels)
        self.grid_size = int(grid_size)
        self.adaptive_pool = (
            (self.field_channels != 4 or self.grid_size != 11)
            if adaptive_pool is None
            else bool(adaptive_pool)
        )
        self.use_far_polar = bool(use_far_polar)
        self.polar_bins = int(polar_bins)
        self.use_film = bool(use_film)
        aux_hidden = 96 if self.use_film else 64
        self.aux_net = nn.Sequential(
            nn.Linear(15, aux_hidden),
            nn.SiLU(),
            nn.Linear(aux_hidden, aux_hidden),
            nn.SiLU(),
        )
        if encoding == "v2":
            if not self.adaptive_pool:
                self.spatial = nn.Sequential(
                    nn.Conv2d(4, 16, kernel_size=3, padding=0),  # -> (16, 9, 9)
                    nn.SiLU(),
                    nn.Conv2d(16, 32, kernel_size=3, padding=0),  # -> (32, 7, 7)
                    nn.SiLU(),
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 128),
                    nn.SiLU(),
                )
            else:
                self.spatial = nn.Sequential(
                    nn.Conv2d(self.field_channels, 16, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.AdaptiveAvgPool2d((7, 7)),
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 128),
                    nn.SiLU(),
                )
        elif encoding == "lidar_vel":
            self.spatial = nn.Sequential(
                nn.Conv1d(4, 32, kernel_size=3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(64 * scan_size, 128),
                nn.SiLU(),
            )
        elif encoding == "v1_points":
            # Gridless continuous PointNet over 9-D V1 point_features + validity mask (col 9).
            # Parameter-matched (~190K vs ~206K for v2 spatial CNN).
            self.point_mlp = nn.Sequential(
                nn.Linear(9, 128),
                nn.SiLU(),
                nn.Linear(128, 320),
                nn.SiLU(),
                nn.Linear(320, 256),
                nn.SiLU(),
            )
            self.spatial = nn.Sequential(
                nn.Linear(512, 128),
                nn.SiLU(),
            )
        else:
            raise ValueError(f"Unsupported encoding: {encoding}")

        geo_dim = 128
        if self.use_far_polar:
            if self.polar_bins % 8 != 0:
                raise ValueError(f"polar_bins must be divisible by 8, got {self.polar_bins}")
            self.polar_net = nn.Sequential(
                nn.Conv1d(4, 24, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(24, 48, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(64 * (self.polar_bins // 8), 128),
                nn.SiLU(),
            )
            geo_dim += 128

        if self.use_film:
            self.geo_norm = nn.LayerNorm(geo_dim)
            self.geo_film = nn.Linear(aux_hidden, 2 * geo_dim)
            nn.init.zeros_(self.geo_film.bias)

        self.fuse = nn.Sequential(
            nn.Linear(geo_dim + aux_hidden, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        obs_spatial: torch.Tensor,
        aux: torch.Tensor,
        obs_polar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.encoding == "lidar_vel":
            # Input (B, L, 4) -> Conv1d expects (B, 4, L)
            sp = self.spatial(obs_spatial.transpose(1, 2))
        elif self.encoding == "v1_points":
            # Input (B, K, 10): [9 point features, 1 validity mask]
            feats = obs_spatial[..., :9].clamp(-10.0, 10.0)
            mask = (obs_spatial[..., 9:10] > 0.5).to(feats.dtype)
            h = self.point_mlp(feats) * mask
            denom = mask.sum(dim=1).clamp_min(1.0)
            mean_pool = h.sum(dim=1) / denom
            neg_inf = torch.full_like(h, -1e4)
            max_pool = torch.where(mask > 0.5, h, neg_inf).max(dim=1).values
            has_any = (mask.sum(dim=1) > 0.5).to(feats.dtype)
            sp = self.spatial(torch.cat([max_pool * has_any, mean_pool], dim=-1))
        else:
            sp = self.spatial(obs_spatial)
        aux_h = self.aux_net(aux)
        if self.use_far_polar:
            if obs_polar is None:
                obs_polar = torch.zeros(
                    (sp.shape[0], 4, self.polar_bins), dtype=sp.dtype, device=sp.device
                )
            pol_h = self.polar_net(obs_polar)
            geo = torch.cat([sp, pol_h], dim=-1)
        else:
            geo = sp
        if self.use_film:
            gamma, beta = self.geo_film(aux_h).chunk(2, dim=-1)
            geo = self.geo_norm(geo) * (1.0 + gamma) + beta
        return self.fuse(torch.cat([geo, aux_h], dim=-1))


class DCSVFFlowPolicy(nn.Module):
    """Conditional Rectified Flow Matching (or Unimodal BC) policy generating (H, 2) dimensionless chunks."""

    def __init__(
        self,
        *,
        encoding: str = "v2",
        horizon: int = 8,
        cond_dim: int = 128,
        hidden_dim: int = 192,
        n_blocks: int = 3,
        policy_type: str = "flow",
        scan_size: int = 32,
        field_channels: int = 4,
        grid_size: int = 11,
        adaptive_pool: bool | None = None,
        use_far_polar: bool = False,
        polar_bins: int = 64,
        polar_max_range: float = 12.0,
        use_film: bool = False,
        context_route: str = "joint",
    ):
        super().__init__()
        if context_route not in ("joint", "field", "local", "polar", "steering"):
            raise ValueError("Unknown observation routing")
        if context_route != "joint" and (policy_type != "unimodal_bc" or encoding != "v2" or not use_far_polar):
            raise ValueError("Observation routing requires BC with action grid and polar channels")
        self.context_route = context_route
        if policy_type not in ("flow", "unimodal_bc", "direct"):
            raise ValueError(f"Unknown policy_type: {policy_type}")
        self.encoding = encoding
        self.horizon = int(horizon)
        self.act_dim = 2 * self.horizon
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.policy_type = policy_type
        self.scan_size = int(scan_size)
        self.field_channels = int(field_channels)
        self.grid_size = int(grid_size)
        self.adaptive_pool = (
            (self.field_channels != 4 or self.grid_size != 11)
            if adaptive_pool is None
            else bool(adaptive_pool)
        )
        self.use_far_polar = bool(use_far_polar)
        self.polar_bins = int(polar_bins)
        self.polar_max_range = float(polar_max_range)
        self.use_film = bool(use_film)

        self.encoder = DCSVFCondEncoder(
            encoding=encoding,
            cond_dim=cond_dim,
            scan_size=scan_size,
            field_channels=self.field_channels,
            grid_size=self.grid_size,
            adaptive_pool=self.adaptive_pool,
            use_far_polar=self.use_far_polar,
            polar_bins=self.polar_bins,
            use_film=self.use_film,
        )
        if policy_type in ("flow", "direct"):
            self.time_emb = nn.Sequential(
                _SinusoidalTimeEmb(32),
                nn.Linear(32, 64),
                nn.SiLU(),
            )
            self.in_proj = nn.Linear(self.act_dim, hidden_dim)
            self.blocks = nn.ModuleList([_FiLMResBlock(hidden_dim, cond_dim + 64) for _ in range(n_blocks)])
            self.out_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.act_dim))
        else:
            self.bc_head = nn.Sequential(
                nn.Linear(cond_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.act_dim),
                nn.Tanh(),
            )

        # Running aux normalization buffers (set from training data)
        self.register_buffer("aux_mean", torch.zeros(15, dtype=torch.float32))
        self.register_buffer("aux_std", torch.ones(15, dtype=torch.float32))

    def set_aux_stats(self, mean: np.ndarray, std: np.ndarray):
        self.aux_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.aux_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def encode(
        self,
        obs_spatial: torch.Tensor,
        aux: torch.Tensor,
        obs_polar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        aux_n = (aux - self.aux_mean) / self.aux_std
        return self.encoder(obs_spatial, aux_n, obs_polar=obs_polar)

    def velocity(self, u_t: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_feat = self.time_emb(tau)
        c_full = torch.cat([cond, t_feat], dim=-1)
        h = self.in_proj(u_t)
        for blk in self.blocks:
            h = blk(h, c_full)
        return self.out_head(h)

    def predict_bc(self, spatial, aux, polar=None):
        """Keep polar context off the speed output when routing it only to yaw.

        At fixed grid and auxiliary inputs the longitudinal prediction is
        independent of the polar tensor. This applies to the current decision,
        not the next observation of the closed-loop trajectory.
        """
        route = self.context_route
        if route == "polar":
            spatial = torch.zeros_like(spatial)
        if route == "local":
            spatial = spatial.clone()
            spatial[:, 2] = 0
        if route in ("field", "local"):
            polar = None
        if route != "steering" or polar is None:
            return self.bc_head(self.encode(spatial, aux, polar))
        cond = self.encode(torch.cat((spatial, spatial)), torch.cat((aux, aux)),
                           torch.cat((torch.zeros_like(polar), polar)))
        speed, yaw = self.bc_head(cond).chunk(2, dim=0)
        return torch.stack((speed[:, ::2], yaw[:, 1::2]), dim=-1).flatten(1)

    def direct(self, cond: torch.Tensor) -> torch.Tensor:
        """Deterministic MSE ablation with the flow architecture at fixed (z,t)=(0,0).

        This matches parameter layout and initial weights. Input-projection
        weights have no effect with a zero input, so effective capacity differs.
        """
        batch = cond.shape[0]
        return self.velocity(
            cond.new_zeros((batch, self.act_dim)), cond.new_zeros(batch), cond
        )

    def flow_loss(
        self,
        obs_spatial: torch.Tensor,
        aux: torch.Tensor,
        target_seq: torch.Tensor,
        obs_polar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional Rectified Flow Matching loss (or MSE loss for unimodal_bc ablation)."""
        u1 = target_seq.reshape(-1, self.act_dim)
        if self.policy_type == "unimodal_bc":
            pred = self.predict_bc(obs_spatial, aux, obs_polar)
            return torch.mean((pred - u1) ** 2)
        cond = self.encode(obs_spatial, aux, obs_polar=obs_polar)
        if self.policy_type == "direct":
            return torch.mean((self.direct(cond) - u1) ** 2)
        u0 = torch.randn_like(u1)
        tau = torch.rand(u1.shape[0], device=u1.device, dtype=u1.dtype)
        u_tau = (1.0 - tau[:, None]) * u0 + tau[:, None] * u1
        v_pred = self.velocity(u_tau, tau, cond)
        return torch.mean((v_pred - (u1 - u0)) ** 2)

    @torch.no_grad()
    def sample_chunks(
        self,
        obs_spatial: np.ndarray,
        aux: np.ndarray,
        *,
        obs_polar: np.ndarray | None = None,
        n_samples: int = 1,
        n_ode_steps: int = 4,
        min_linear_command: float = -1.0,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """Generate (K, H, 2) dimensionless action chunks in ~1.5-3.5 ms on 1 CPU thread."""
        device = self.aux_mean.device
        sp_t = torch.as_tensor(obs_spatial, dtype=torch.float32, device=device).unsqueeze(0)
        aux_t = torch.as_tensor(aux, dtype=torch.float32, device=device).unsqueeze(0)
        pol_t = (
            torch.as_tensor(obs_polar, dtype=torch.float32, device=device).unsqueeze(0)
            if obs_polar is not None else None
        )
        if self.policy_type != "unimodal_bc":
            cond = self.encode(sp_t, aux_t, obs_polar=pol_t)

        if self.policy_type in ("unimodal_bc", "direct"):
            pred = self.predict_bc(sp_t, aux_t, pol_t) if self.policy_type == "unimodal_bc" else self.direct(cond)
            u = pred.reshape(1, self.horizon, 2).cpu().numpy()
            if n_samples > 1:
                u = np.repeat(u, n_samples, axis=0)
        else:
            cond_k = cond.expand(n_samples, -1)
            if deterministic and n_samples == 1:
                u = torch.zeros((1, self.act_dim), dtype=torch.float32, device=device)
            else:
                u = torch.randn((n_samples, self.act_dim), dtype=torch.float32, device=device, generator=generator)
                if deterministic:
                    u[0].zero_()
            dt = 1.0 / max(1, int(n_ode_steps))
            # Midpoint / Heun 2nd-order ODE integration for crisp straight-line rectified flow
            for k in range(int(n_ode_steps)):
                t0 = torch.full((n_samples,), k * dt, dtype=torch.float32, device=device)
                v0 = self.velocity(u, t0, cond_k)
                u_mid = u + 0.5 * dt * v0
                t_mid = torch.full((n_samples,), (k + 0.5) * dt, dtype=torch.float32, device=device)
                v_mid = self.velocity(u_mid, t_mid, cond_k)
                u = u + dt * v_mid
            u = u.reshape(n_samples, self.horizon, 2).cpu().numpy()

        u[..., 0] = np.clip(u[..., 0], float(min_linear_command), 1.0)
        u[..., 1] = np.clip(u[..., 1], -1.0, 1.0)
        return u.astype(float)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {
            "encoding": self.encoding,
            "horizon": self.horizon,
            "cond_dim": self.cond_dim,
            "hidden_dim": self.hidden_dim,
            "n_blocks": self.n_blocks,
            "policy_type": self.policy_type,
            "scan_size": self.scan_size,
        }
        if self.context_route != "joint":
            kwargs["context_route"] = self.context_route
        if self.field_channels != 4 or self.grid_size != 11 or self.adaptive_pool:
            kwargs.update({
                "field_channels": self.field_channels,
                "grid_size": self.grid_size,
                "adaptive_pool": self.adaptive_pool,
            })
        if self.use_far_polar or self.use_film:
            kwargs.update({
                "use_far_polar": self.use_far_polar,
                "polar_bins": self.polar_bins,
                "polar_max_range": self.polar_max_range,
                "use_film": self.use_film,
            })
        torch.save({"kwargs": kwargs, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DCSVFFlowPolicy":
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        model = cls(**ckpt["kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


class FlowMPPIController:
    """Unified Adaptive Dual-System Controller:
      - System 1 (Fast Path, ~2-4 ms): 4-step Rectified Flow Matching action chunk.
      - System 2 (OOD Refiner, ~12-20 ms): K=16 multimodal Flow proposals warm-starting
        homotopy-modal RC-PropESS ScaleFreeModalMPPI with exact known-shape SDF.
    """

    def __init__(
        self,
        policy: DCSVFFlowPolicy,
        *,
        mppi_config: ScaleFreeMPPIConfig | None = None,
        use_system2: bool = True,
        k_proposals: int = 16,
        n_ode_steps: int = 4,
        stall_speed_thresh: float = 0.16,
        dyn_s1_clr_thresh: float = 0.48,
        dyn_s1_mb_thresh: float = 0.32,
        seed: int = 7,
    ):
        self.policy = policy
        self.use_system2 = bool(use_system2)
        self.k_proposals = int(k_proposals)
        self.n_ode_steps = int(n_ode_steps)
        self.stall_speed_thresh = float(stall_speed_thresh)
        self.dyn_s1_clr_thresh = float(dyn_s1_clr_thresh)
        self.dyn_s1_mb_thresh = float(dyn_s1_mb_thresh)
        self.mppi = ScaleFreeModalMPPI(mppi_config or ScaleFreeMPPIConfig(n_samples=64, n_iters=2), seed=seed)
        self._gen = torch.Generator(device=policy.aux_mean.device)
        self._gen.manual_seed(seed)
        self.prev_seq: np.ndarray | None = None
        self.s2_triggers = 0
        self.total_steps = 0

    def reset(self):
        self.prev_seq = None

    def reset_stats(self):
        self.s2_triggers = 0
        self.total_steps = 0

    def act(
        self,
        obs_dict: dict[str, np.ndarray],
        drive: DimensionlessDrive,
        fp: PolygonFootprint,
        nav_dense: Observation,
        *,
        min_linear_command: float = -1.0,
        prev_u: np.ndarray | None = None,
        dt_star: float | None = None,
        force_s2: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Return (action_u, used_system2)."""
        self.total_steps += 1
        sp_key = "field" if self.policy.encoding == "v2" else "scan"
        obs_sp = obs_dict[sp_key]
        aux = obs_dict["aux"]
        obs_polar = obs_dict.get("polar")
        if obs_polar is None and self.policy.use_far_polar:
            obs_polar = far_polar_map(
                nav_dense,
                n_bins=self.policy.polar_bins,
                max_range=self.policy.polar_max_range,
            )
        p_u = np.zeros(2, dtype=float) if prev_u is None else np.asarray(prev_u, dtype=float)
        dt_sim = float(self.mppi.cfg.dt_star / self.mppi.cfg.substeps if dt_star is None else dt_star)

        # System 1: Fast 4-step Rectified Flow Matching chunk (sample from true Gaussian prior N(0,I))
        chunk0 = self.policy.sample_chunks(
            obs_sp, aux, obs_polar=obs_polar, n_samples=1, n_ode_steps=self.n_ode_steps,
            min_linear_command=min_linear_command, deterministic=False, generator=self._gen,
        )[0]
        if not self.use_system2:
            self.prev_seq = np.vstack([chunk0[1:], chunk0[-1:]])
            return chunk0[0].copy(), False

        # Exact known-self-model certification check on full H=8 fast-path chunk + trust margin
        safe, min_clr = self.mppi.certify_sequence(
            drive, fp, nav_dense, chunk0, prev_u=p_u, min_linear_command=min_linear_command, dt_sim_star=dt_sim,
        )
        g_dist = float(np.linalg.norm(nav_dense.goal))
        stalling = (
            g_dist > 0.65
            and abs(float(chunk0[0, 0])) < self.stall_speed_thresh
            and abs(float(nav_dense.velocity[0])) < self.stall_speed_thresh
        )
        if (not force_s2) and safe and (min_clr >= 0.06) and (not stalling):
            # In dynamic scenes or long ZOH holds (dt_sim > dt_star), verify 1-step + multi-backup screen
            obs_spd = np.linalg.norm(nav_dense.obstacle_velocity, axis=-1) if len(nav_dense.obstacle_velocity) else np.zeros(0)
            need_mb = bool(
                dt_sim > self.mppi.cfg.dt_star + 1e-6
                or (len(obs_spd) > 0 and np.any(obs_spd >= self.mppi.cfg.dyn_speed_thresh))
                or (nav_dense.obstacle_accel is not None and np.any(nav_dense.obstacle_accel > 0.0))
            )
            if not need_mb:
                self.prev_seq = np.vstack([chunk0[1:], chunk0[-1:]])
                return chunk0[0].copy(), False
            if min_clr >= self.dyn_s1_clr_thresh:
                _, intervened, mb_clr = self.mppi.certify_action_with_brake(
                    drive, fp, nav_dense, chunk0[0], dt_sim_star=dt_sim, min_linear_command=min_linear_command,
                )
                if (not intervened) and mb_clr >= self.dyn_s1_mb_thresh:
                    self.prev_seq = np.vstack([chunk0[1:], chunk0[-1:]])
                    return chunk0[0].copy(), False

        # System 2: Batch K multimodal Flow proposals -> warm-start Modal RC-PropESS MPPI
        self.s2_triggers += 1
        proposals = self.policy.sample_chunks(
            obs_sp, aux, obs_polar=obs_polar, n_samples=self.k_proposals, n_ode_steps=self.n_ode_steps,
            min_linear_command=min_linear_command, deterministic=False, generator=self._gen,
        )
        out = self.mppi.solve(
            drive, fp, nav_dense,
            min_linear_command=min_linear_command,
            prev_u=p_u,
            warm_start=self.prev_seq,
            proposals=proposals,
            dt_sim_star=dt_sim,
        )
        seq = out["sequence"]
        self.prev_seq = np.vstack([seq[1:], seq[-1:]])
        # Exact 1-step (dt_sim) + BR-V8.6 dimensionless multi-backup escape safety screen
        extra_c = out.get("candidate_actions")
        if extra_c is not None and len(extra_c) > 0:
            extra_all = np.vstack([proposals[:, 0, :], extra_c])
        else:
            extra_all = proposals[:, 0, :]
        u_cert, _, _ = self.mppi.certify_action_with_brake(
            drive, fp, nav_dense, out["action"],
            dt_sim_star=dt_sim, min_linear_command=min_linear_command,
            extra_candidates=extra_all,
        )
        return u_cert.copy(), True
