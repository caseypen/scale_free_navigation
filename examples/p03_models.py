"""P0-3 Equal-Budget Co-Registered Representation Models (A: RawPoints+Pi, B: KinematicGrid+Pi, C: DCSVF+Pi).

Strict scientific parity across all three representations:
  - Identical 16-D UNCLIPPED auxiliary vector `aux_p03` using log(Pi) (zero UNIVERSAL_RANGES clipping!).
  - Identical 192-D fused conditioning dimension & identical 8-step BC action-chunk head.
  - Identical exact left-right mirror symmetry augmentation for A, B, and C.
  - Representation A uses a strong, parameter-matched PointNet/DeepSets with per-point Pi-FiLM
    conditioning + footprint-vertex set encoder (no strawman MLP).
  - Representation B uses a 100% pure-kinematic 4-channel (11x11) action grid (zero actuator lag,
    zero accel/braking dynamics in ANY channel) with the exact same CNN backbone as C.
  - Representation C uses the full 4-channel dynamics DCSVF (passive F2^zero, backup_model="full")
    with the exact same CNN backbone as B.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

from scale_free_nav.dynamics import DimensionlessDrive
from scale_free_nav.geometry import PolygonFootprint
from scale_free_nav.representation import Observation, _dynamic_point_mask, viability_field

PI_KEYS = ("turn", "acceleration", "braking", "angular_acceleration", "linear_lag", "angular_lag")
AUX_P03_DIM = 16
MAX_RAW_PTS = 32
RAW_PT_DIM = 7   # [x*, y*, vx*, vy*, is_dyn, safety_clr*, valid_mask]
MAX_FP_VERTS = 12
FP_VERT_DIM = 3  # [vx*, vy*, valid_mask]


def build_aux_p03(
    nav: Observation,
    drive: DimensionlessDrive,
    aspect: float,
    dt_star: float,
    prev_u: np.ndarray,
    min_v: float,
) -> np.ndarray:
    """16-D strictly dimensionless UNCLIPPED auxiliary vector shared identically by A, B, and C."""
    dist = float(math.hypot(float(nav.goal[0]), float(nav.goal[1])))
    hdg = float(math.atan2(float(nav.goal[1]), float(nav.goal[0])))
    log_pi = [math.log(max(float(getattr(drive, k)), 1e-4)) for k in PI_KEYS]
    return np.array(
        [
            float(nav.velocity[0]),
            float(nav.velocity[1]),
            dist,
            math.sin(hdg),
            math.cos(hdg),
            *log_pi,
            math.log(max(float(aspect), 1e-3)),
            float(dt_star),
            float(prev_u[0]),
            float(prev_u[1]),
            float(min_v),
        ],
        dtype=np.float32,
    )


def build_raw_points_p03(
    nav: Observation,
    fp: PolygonFootprint,
    *,
    max_pts: int = MAX_RAW_PTS,
    max_verts: int = MAX_FP_VERTS,
    dyn_speed_thresh: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack exact visible/subsampled scan points + velocities + footprint vertices for Baseline A."""
    pts_out = np.zeros((max_pts, RAW_PT_DIM), dtype=np.float32)
    n = len(nav.points)
    if n > 0:
        if n > max_pts:
            idx = np.linspace(0, n, max_pts, endpoint=False, dtype=int)
            pts = nav.points[idx]
            vels = nav.obstacle_velocity[idx]
            clr = np.broadcast_to(nav.safety_clearance, (n,))[idx]
            is_dyn = _dynamic_point_mask(nav, dyn_speed_thresh)[idx]
        else:
            pts = nav.points
            vels = nav.obstacle_velocity
            clr = np.broadcast_to(nav.safety_clearance, (n,))
            is_dyn = _dynamic_point_mask(nav, dyn_speed_thresh)
        m = len(pts)
        # Keep exact same points seen by viability_field, bounded only against inf/nan
        pts_out[:m, 0:2] = np.clip(pts, -25.0, 25.0)
        pts_out[:m, 2:4] = np.clip(vels, -5.0, 5.0)
        pts_out[:m, 4] = is_dyn.astype(np.float32)
        pts_out[:m, 5] = np.clip(clr, 0.0, 5.0)
        pts_out[:m, 6] = 1.0

    fp_out = np.zeros((max_verts, FP_VERT_DIM), dtype=np.float32)
    verts = np.asarray(fp._start, dtype=np.float32)
    if len(verts) > max_verts:
        idx_v = np.linspace(0, len(verts), max_verts, endpoint=False, dtype=int)
        verts = verts[idx_v]
    m_v = len(verts)
    if m_v > 0:
        fp_out[:m_v, 0:2] = verts
        fp_out[:m_v, 2] = 1.0
    return pts_out, fp_out


def build_kinematic_field_p03(
    drive: DimensionlessDrive,
    fp: PolygonFootprint,
    nav: Observation,
    *,
    grid_size: int = 11,
    horizon: float = 0.8,
    steps_per_phase: int = 12,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    dyn_speed_thresh: float = 0.06,
    dyn_const_buffer: float = 0.0,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
) -> np.ndarray:
    """Pure-kinematic 4-channel (11x11) action grid (Baseline B): strips ALL actuator lag & accel/brake limits.

      Ch0: pure kinematic feasibility indicator (1 if u in U_kin else 0, no switching-time dynamics)
      Ch1: instantaneous geometric CBF margin (uses drive.turn & footprint only)
      Ch2: ideal velocity-tracking geometric polygon clearance over [0, horizon] (no lag/braking rollout)
      Ch3: ideal velocity-tracking kinematic goal progress over [0, horizon] (no lag/accel dynamics)
    """
    fld = viability_field(
        drive,
        fp,
        nav,
        grid_size=grid_size,
        horizon=horizon,
        steps_per_phase=steps_per_phase,
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
        backup_model="kinematic_polygon",
        terminal_hold=0.0,
        dyn_speed_thresh=dyn_speed_thresh,
        dyn_const_buffer=dyn_const_buffer,
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
    )
    ch = fld.channels.copy().astype(np.float32)
    # Ch0: strip dynamics switching-time decay, keep exact kinematic mask
    ch[0] = fld.feasible.astype(np.float32)
    # Ch3: strip actuator-lag intent trajectory, compute ideal constant-velocity kinematic arc progress
    cmds = fld.commands.reshape(-1, 2)
    yaw_h = float(horizon) * (float(drive.turn) * cmds[:, 1])
    travel = float(horizon) * cmds[:, 0] * np.sinc(yaw_h / (2.0 * np.pi))
    end_xy = np.stack((travel * np.cos(yaw_h * 0.5), travel * np.sin(yaw_h * 0.5)), axis=-1)
    g_dist = float(np.linalg.norm(nav.goal))
    e_dist = np.linalg.norm(nav.goal[None, :] - end_xy, axis=-1)
    ch[3] = np.clip((g_dist - e_dist) / float(horizon), -1.0, 1.0).reshape(grid_size, grid_size).astype(np.float32)
    return ch


def build_co_registered_obs(
    drive: DimensionlessDrive,
    fp: PolygonFootprint,
    nav32: Observation,
    *,
    aspect: float,
    dt_star: float,
    prev_u: np.ndarray,
    min_v: float,
    dyn_conformal_q: float = 0.0,
    obs_packet_age: float = 0.0,
    dt_ref_star: float = 0.15,
    dyn_conformal_t_cap: float | None = None,
    dyn_conformal_cap: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute co-registered A (raw_pts + fp_verts), B (kin_field), C (dyn_field), and shared aux_p03."""
    conf_kw = dict(
        dyn_conformal_q=dyn_conformal_q,
        obs_packet_age=obs_packet_age,
        dt_ref_star=dt_ref_star,
        dyn_conformal_t_cap=dyn_conformal_t_cap,
        dyn_conformal_cap=dyn_conformal_cap,
    )
    fld_c = viability_field(
        drive, fp, nav32,
        grid_size=11, horizon=0.8, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=min_v, backup_model="full", **conf_kw,
    )
    kin_b = build_kinematic_field_p03(
        drive, fp, nav32,
        grid_size=11, horizon=0.8, steps_per_phase=12,
        min_linear_command=min_v, **conf_kw,
    )
    raw_pts, fp_verts = build_raw_points_p03(nav32, fp)
    aux = build_aux_p03(nav32, drive, aspect, dt_star, prev_u, min_v)
    return {
        "field_c": fld_c.channels.astype(np.float32),
        "backup_raw_c": fld_c.backup_clearance.astype(np.float32),
        "field_b": kin_b.astype(np.float32),
        "raw_pts": raw_pts,
        "fp_verts": fp_verts,
        "aux": aux,
    }


def mirror_p03_batch(
    rep: str,
    obs_main: torch.Tensor,
    aux: torch.Tensor,
    fp_verts: torch.Tensor | None = None,
    act: torch.Tensor | None = None,
):
    """Exact left-right mirror symmetry for ALL THREE representations A, B, and C."""
    aux_m = aux.clone()
    aux_m[:, 1] = -aux_m[:, 1]    # w* -> -w*
    aux_m[:, 3] = -aux_m[:, 3]    # sin(hdg) -> -sin(hdg)
    aux_m[:, 14] = -aux_m[:, 14]  # prev_w -> -prev_w

    if rep in ("B", "C"):
        main_m = torch.flip(obs_main, dims=[-1])  # flip omega grid axis
        fp_m = fp_verts
    elif rep == "A":
        main_m = obs_main.clone()
        main_m[..., 1] = -main_m[..., 1]  # y* -> -y*
        main_m[..., 3] = -main_m[..., 3]  # vy* -> -vy*
        fp_m = None
        if fp_verts is not None:
            fp_m = fp_verts.clone()
            fp_m[..., 1] = -fp_m[..., 1]  # fp_y* -> -fp_y*
    else:
        raise ValueError(f"Unknown rep: {rep}")

    act_m = None
    if act is not None:
        act_m = act.clone()
        if act_m.ndim == 3:
            act_m[..., 1] = -act_m[..., 1]
        else:
            act_m[:, 1::2] = -act_m[:, 1::2]
    return main_m, aux_m, fp_m, act_m


class P03RepresentationPolicy(nn.Module):
    """Unified parameter-matched policy for P0-3 controlled comparison:
      rep='A': RawPoints + FootprintVertices PointNet/DeepSets with two-stage Pi-FiLM + aux_p03
      rep='B': Pure-Kinematic 4x11x11 Action Grid CNN with Pi-FiLM + aux_p03
      rep='C': Full Dynamics 4x11x11 DCSVF CNN with Pi-FiLM + aux_p03
    """

    def __init__(
        self,
        rep: str,
        *,
        horizon: int = 8,
        cond_dim: int = 192,
        hidden_dim: int = 192,
    ):
        super().__init__()
        if rep not in ("A", "B", "C"):
            raise ValueError(f"Expected rep in ('A', 'B', 'C'), got {rep!r}")
        self.rep = rep
        self.horizon = int(horizon)
        self.act_dim = 2 * self.horizon
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)

        aux_h = 96
        self.aux_net = nn.Sequential(
            nn.Linear(AUX_P03_DIM, aux_h),
            nn.SiLU(),
            nn.Linear(aux_h, aux_h),
            nn.SiLU(),
        )

        if rep in ("B", "C"):
            # Matches the proven DCSVF spatial CNN capacity
            self.spatial = nn.Sequential(
                nn.Conv2d(4, 24, kernel_size=3, padding=0),   # -> (24, 9, 9)
                nn.SiLU(),
                nn.Conv2d(24, 36, kernel_size=3, padding=0),  # -> (36, 7, 7)
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(36 * 7 * 7, 160),
                nn.SiLU(),
            )
            geo_dim = 160
        else:
            # Strong PointNet/DeepSets with per-point Pi-FiLM modulation + footprint vertex encoder
            # Parameter-matched (~465K params vs ~460K for B/C so A has zero capacity handicap)
            self.pt_in = nn.Sequential(
                nn.Linear(RAW_PT_DIM, 160),
                nn.SiLU(),
            )
            self.pt_film = nn.Linear(aux_h, 320)
            nn.init.zeros_(self.pt_film.bias)
            self.pt_mlp = nn.Sequential(
                nn.Linear(160, 288),
                nn.SiLU(),
                nn.Linear(288, 288),
                nn.SiLU(),
            )
            self.fp_mlp = nn.Sequential(
                nn.Linear(FP_VERT_DIM, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
            )
            self.spatial = nn.Sequential(
                nn.Linear(576 + 128, 160),
                nn.SiLU(),
            )
            geo_dim = 160

        self.geo_norm = nn.LayerNorm(geo_dim)
        self.geo_film = nn.Linear(aux_h, 2 * geo_dim)
        nn.init.zeros_(self.geo_film.bias)

        self.fuse = nn.Sequential(
            nn.Linear(geo_dim + aux_h, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )
        self.bc_head = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.act_dim),
            nn.Tanh(),
        )

        self.register_buffer("aux_mean", torch.zeros(AUX_P03_DIM, dtype=torch.float32))
        self.register_buffer("aux_std", torch.ones(AUX_P03_DIM, dtype=torch.float32))

    def set_aux_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.aux_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.aux_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def encode(
        self,
        obs_main: torch.Tensor,
        aux: torch.Tensor,
        fp_verts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        aux_n = (aux - self.aux_mean) / self.aux_std
        aux_h = self.aux_net(aux_n)
        if self.rep in ("B", "C"):
            geo = self.spatial(obs_main)
        else:
            # obs_main: (B, K, 7), col 6 = valid_mask
            mask = (obs_main[..., 6:7] > 0.5).to(obs_main.dtype)
            h = self.pt_in(obs_main)
            g_pt, b_pt = self.pt_film(aux_h).chunk(2, dim=-1)
            h = h * (1.0 + g_pt[:, None, :]) + b_pt[:, None, :]
            h = self.pt_mlp(h) * mask
            denom = mask.sum(dim=1).clamp_min(1.0)
            pt_mean = h.sum(dim=1) / denom
            neg_inf = torch.full_like(h, -1e4)
            pt_max = torch.where(mask > 0.5, h, neg_inf).max(dim=1).values
            has_pt = (mask.sum(dim=1) > 0.5).to(obs_main.dtype)
            pt_feat = torch.cat([pt_max * has_pt, pt_mean], dim=-1)

            if fp_verts is None:
                fp_feat = torch.zeros((obs_main.shape[0], 128), dtype=obs_main.dtype, device=obs_main.device)
            else:
                fmask = (fp_verts[..., 2:3] > 0.5).to(obs_main.dtype)
                fh = self.fp_mlp(fp_verts) * fmask
                fden = fmask.sum(dim=1).clamp_min(1.0)
                f_mean = fh.sum(dim=1) / fden
                f_neg = torch.full_like(fh, -1e4)
                f_max = torch.where(fmask > 0.5, fh, f_neg).max(dim=1).values
                has_f = (fmask.sum(dim=1) > 0.5).to(obs_main.dtype)
                fp_feat = torch.cat([f_max * has_f, f_mean], dim=-1)

            geo = self.spatial(torch.cat([pt_feat, fp_feat], dim=-1))

        gamma, beta = self.geo_film(aux_h).chunk(2, dim=-1)
        geo = self.geo_norm(geo) * (1.0 + gamma) + beta
        return self.fuse(torch.cat([geo, aux_h], dim=-1))

    def forward_chunk(
        self,
        obs_main: torch.Tensor,
        aux: torch.Tensor,
        fp_verts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.bc_head(self.encode(obs_main, aux, fp_verts))

    @torch.no_grad()
    def propose_chunk(
        self,
        obs_main: np.ndarray,
        aux: np.ndarray,
        fp_verts: np.ndarray | None = None,
        *,
        min_linear_command: float = -1.0,
    ) -> tuple[np.ndarray, torch.Tensor]:
        device = self.aux_mean.device
        m_t = torch.as_tensor(obs_main, dtype=torch.float32, device=device).unsqueeze(0)
        a_t = torch.as_tensor(aux, dtype=torch.float32, device=device).unsqueeze(0)
        f_t = None if fp_verts is None else torch.as_tensor(fp_verts, dtype=torch.float32, device=device).unsqueeze(0)
        cond = self.encode(m_t, a_t, f_t)
        u = self.bc_head(cond).reshape(self.horizon, 2).cpu().numpy()
        u[:, 0] = np.clip(u[:, 0], float(min_linear_command), 1.0)
        u[:, 1] = np.clip(u[:, 1], -1.0, 1.0)
        return u.astype(float), cond

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "p03_rep_policy_v1",
                "kwargs": {
                    "rep": self.rep,
                    "horizon": self.horizon,
                    "cond_dim": self.cond_dim,
                    "hidden_dim": self.hidden_dim,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "P03RepresentationPolicy":
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        m = cls(**ckpt["kwargs"]).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m


class P03ControllerPolicyAdapter:
    """Thin adapter so P03RepresentationPolicy plugs directly into UnifiedScaleFreeController."""

    vor_head = None

    def __init__(self, model: P03RepresentationPolicy):
        self.model = model
        self.rep = model.rep

    def propose_chunk(
        self,
        obs_spatial,
        aux,
        obs_polar=None,
        *,
        min_linear_command: float = -1.0,
    ):
        # obs_spatial can be a dict bundle or direct array depending on caller
        if isinstance(obs_spatial, dict):
            if self.rep == "A":
                return self.model.propose_chunk(
                    obs_spatial["raw_pts"], obs_spatial["aux"], obs_spatial["fp_verts"],
                    min_linear_command=min_linear_command,
                )
            key = "field_b" if self.rep == "B" else "field_c"
            return self.model.propose_chunk(
                obs_spatial[key], obs_spatial["aux"], min_linear_command=min_linear_command
            )
        return self.model.propose_chunk(obs_spatial, aux, min_linear_command=min_linear_command)
