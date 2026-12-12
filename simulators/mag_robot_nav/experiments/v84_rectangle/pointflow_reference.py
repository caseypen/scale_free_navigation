"""Standalone point-flow safety reward; requires only PyTorch (Python >= 3.10).

Copy this ONE file to another baseline. No Isaac Lab or project imports.
The critic matches tasks/mdp/pointflow.py::action_critics. No action shield.

Integration (call BEFORE physics using the current state and proposed action)::

    cfg = PointFlowRewardConfig()
    result = pointflow_reward(
        points_b, obstacle_velocity_b, obstacle_radii, valid,
        half_extents, centers, nominal_command, dt=0.04, config=cfg,
    )
    # After physics, add to that same transition's baseline reward:
    total_reward = baseline_reward + result["reward"]

Inputs (all floating tensors share device/dtype, dimensions in metres/seconds):
    points_b: (B,N,2), obstacle points/centers in initial robot body axes.
    obstacle_velocity_b: (B,N,2), PHYSICAL obstacle velocity rotated into
        initial body axes; do NOT subtract robot velocity or yaw flow.
        Static LiDAR hit points have zero velocity and zero radius.
    obstacle_radii: (B,N), >= 0. Dynamic cylinders: radius; square boxes:
        half diagonal (width * sqrt(2) / 2).
    valid: (B,N) bool. Mark finite static hits within sensor range and active
        dynamic obstacles. Do not use padded/missing hits as real obstacles.
    half_extents: (B,K,2), positive footprint rectangle half dimensions.
    centers: (B,K,2), rectangle centers in robot body axes. K=1 for a box;
        K>1 for a union (e.g. T shape); EVERY obstacle constrains EVERY part.
    nominal_command: (B,2), physical [forward m/s, yaw rad/s], +yaw is left.
        Pass the proposal AFTER your baseline's action limits and BEFORE any
        shield; this function does not clip or modify actions. Model assumes
        differential drive: forward translation, no lateral command.
    dt: positive control period, NOT physics substep.
    state_valid: optional (B,) bool for external state/input validity checks.

Limo 1x geometry: half_extents=[[[0.181, 0.130]]], centers=[[[0., 0.]]].
For scale s: half=(0.161*s+0.02, 0.110*s+0.02); margin is not scaled.
Convert world positions with R(-yaw)*(obstacle_xy-root_xy), world velocities
with R(-yaw)*velocity_xy. Include the sensor extrinsic when deriving hit points.

Output (each value is shape (B,)):
    penalty: nonnegative P, max over per-constraint (2.5*CT + 1.0*IS).
    reward: -weight*dt*P by default. If your framework ALREADY multiplies
        reward terms by dt, use apply_dt=False (and manager weight +1), OR
        register penalty directly with manager weight -weight. Never scale twice.
    mu_ct / mu_is: minimum continuous margin / sampled barrier; +inf when
        no valid constraints. NaN for invalid states.
    state_valid: combined caller/tensor/computation validity flag.

Safe constraints add zero reward; empty valid sets give zero. Invalid valid-
constraint data/state produces invalid_penalty=10; normal losses are NOT capped.
Missing (valid=False) padded points are ignored. psi(x)=x^2 for x<=1, else 2x-1.
IS samples t=0 plus M substeps of a constant-command differential-drive model,
with constant obstacle velocity and frozen footprint. It is a training signal,
not a continuous-time collision guarantee. @no_grad matches project runtime.

The standalone adapter checks the tensors supplied here. Simulator-specific
checks (root/quaternion/sensor validity, etc.) belong in caller state_valid.
Baseline/shield groups omit this term; reward/reward_shield add it unchanged.
"""

from dataclasses import dataclass, fields
import math

import torch


@dataclass
class PointFlowRewardConfig:
    clearance: float = 0.05
    gamma: float = 3.0
    velocity_reference: float = 1.0
    distance_reference: float = 0.10
    length_epsilon: float = 1.0e-4
    continuous_weight: float = 2.5
    intersample_weight: float = 1.0
    prediction_substeps: int = 4
    invalid_penalty: float = 10.0

    def validate(self):
        positive = {"clearance", "gamma", "velocity_reference",
                    "distance_reference", "length_epsilon", "invalid_penalty"}
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(float(value)) or value < 0 or (field.name in positive and value == 0):
                raise ValueError(f"Invalid {field.name}: {value!r}")
        if isinstance(self.prediction_substeps, bool) or not isinstance(self.prediction_substeps, int) or self.prediction_substeps < 1:
            raise ValueError("prediction_substeps must be a positive integer")


def rectangle_geometry(points, half_extents, offset, required_distance):
    closest = offset + (points - offset).clamp(min=-half_extents, max=half_extents)
    error = points - closest
    distance = error.norm(dim=-1)
    barrier = 0.5 * (distance.square() - required_distance.square())
    angular = -error[..., 0] * points[..., 1] + error[..., 1] * points[..., 0]
    rows = torch.stack((error[..., 0], angular), dim=-1)
    return error, distance, barrier, rows


def penalty_shape(x):
    return torch.where(x <= 1.0, x.square(), 2.0 * x - 1.0)


def masked_min(values, valid):
    if values.shape[1] == 0:
        return values.new_full((values.shape[0],), float("inf"))
    return values.masked_fill(~valid, float("inf")).amin(dim=1)


def action_critics(points, flow, radii, valid, half_extents, offset, nominal, dt, cfg):
    """Eq. (13), (67): raw-action continuous and counterfactual ZOH critics.

    points/flow: (B,N,2), radii/valid: (B,N), rectangle: (B,1,2).
    Uses physical obstacle velocity in the initial fixed body axes.
    """
    required = radii + cfg.clearance
    error, distance, barrier, rows = rectangle_geometry(points, half_extents, offset, required)
    mu_ct = (error * flow).sum(-1) - (rows * nominal[:, None]).sum(-1) + cfg.gamma * barrier
    minimum_barrier = barrier.clone()
    # Stable exact constant-command inverse transform. torch.sinc uses pi*x.
    for step in range(1, cfg.prediction_substeps + 1):
        tau = float(dt) * step / cfg.prediction_substeps
        angle = nominal[:, 1] * tau
        travel = nominal[:, 0] * tau
        translation = torch.stack((travel * torch.sinc(angle / math.pi),
                                   travel * angle * 0.5 * torch.sinc(angle / (2 * math.pi)).square()), -1)
        world = points + flow * tau - translation[:, None]
        cosine, sine = angle.cos()[:, None], angle.sin()[:, None]
        predicted = torch.stack((cosine * world[..., 0] + sine * world[..., 1],
                                 -sine * world[..., 0] + cosine * world[..., 1]), -1)
        next_barrier = rectangle_geometry(predicted, half_extents, offset, required)[2]
        minimum_barrier = torch.minimum(minimum_barrier, next_barrier)
    length = ((distance + required) * 0.5).clamp_min(cfg.length_epsilon)
    ct = penalty_shape(torch.relu(-mu_ct) / (length * cfg.velocity_reference))
    intersample = penalty_shape(torch.relu(-minimum_barrier) / (length * cfg.distance_reference))
    ct_component = (cfg.continuous_weight * ct).masked_fill(~valid, 0.0)
    is_component = (cfg.intersample_weight * intersample).masked_fill(~valid, 0.0)
    joint = ct_component + is_component
    loss = joint.amax(dim=1) if joint.shape[1] else nominal.new_zeros(nominal.shape[0])
    ct_loss = ct_component.amax(dim=1) if ct_component.shape[1] else nominal.new_zeros(nominal.shape[0])
    is_loss = is_component.amax(dim=1) if is_component.shape[1] else nominal.new_zeros(nominal.shape[0])
    return {"loss": loss, "ct_loss": ct_loss, "is_loss": is_loss,
            "mu_ct": masked_min(mu_ct, valid),
            "mu_is": masked_min(minimum_barrier, valid)}


@torch.no_grad()
def pointflow_reward(
    points_b, obstacle_velocity_b, obstacle_radii, valid,
    half_extents, centers, nominal_command, dt,
    config=None, *, weight=1.0, apply_dt=True, state_valid=None,
):
    """Return reward, unweighted penalty, margins and validity; see module docs."""
    cfg = PointFlowRewardConfig() if config is None else config
    cfg.validate()
    if not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not math.isfinite(float(weight)) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if points_b.ndim != 3 or points_b.shape[-1] != 2:
        raise ValueError("points_b must have shape (B,N,2)")
    batch, count, _ = points_b.shape
    if half_extents.ndim != 3 or half_extents.shape[0] != batch or half_extents.shape[2] != 2 or half_extents.shape[1] < 1:
        raise ValueError("half_extents must have shape (B,K,2), K>=1")
    expected = ((obstacle_velocity_b, points_b.shape),
                (obstacle_radii, (batch, count)), (valid, (batch, count)),
                (centers, half_extents.shape), (nominal_command, (batch, 2)))
    if any(tuple(t.shape) != tuple(shape) for t, shape in expected):
        raise ValueError("Input shapes do not match module documentation")
    if valid.dtype != torch.bool:
        raise ValueError("valid must be bool")
    floats = (points_b, obstacle_velocity_b, obstacle_radii, half_extents, centers, nominal_command)
    if not points_b.is_floating_point() or any(t.dtype != points_b.dtype or t.device != points_b.device for t in floats):
        raise ValueError("Floating tensors must share floating dtype and device")
    if valid.device != points_b.device:
        raise ValueError("valid must share input device")
    ok = torch.ones(batch, dtype=torch.bool, device=points_b.device)
    if state_valid is not None:
        if state_valid.shape != (batch,) or state_valid.dtype != torch.bool or state_valid.device != points_b.device:
            raise ValueError("state_valid must be (B,) bool on input device")
        ok &= state_valid
    finite_constraint = (torch.isfinite(points_b).all(-1)
                         & torch.isfinite(obstacle_velocity_b).all(-1)
                         & torch.isfinite(obstacle_radii) & (obstacle_radii >= 0))
    ok &= (finite_constraint | ~valid).all(-1)
    ok &= (torch.isfinite(half_extents).all((1, 2)) & (half_extents > 0).all((1, 2))
           & torch.isfinite(centers).all((1, 2)) & torch.isfinite(nominal_command).all(-1))
    # Replace invalid numbers only for safe arithmetic; retain failure flag.
    def clean(t):
        return torch.nan_to_num(t, nan=0., posinf=0., neginf=0.)
    points = torch.where(valid[..., None], clean(points_b), 0.)
    flow = torch.where(valid[..., None], clean(obstacle_velocity_b), 0.)
    radii = torch.where(valid, clean(obstacle_radii).clamp_min(0.), 0.)
    half = clean(half_extents).clamp_min(1e-6)
    offset = clean(centers)
    command = clean(nominal_command)
    parts = half.shape[1]
    # Same point-major/component-minor order as expand_component_constraints.
    if parts > 1:
        points = points.repeat_interleave(parts, dim=1)
        flow = flow.repeat_interleave(parts, dim=1)
        radii = radii.repeat_interleave(parts, dim=1)
        valid = valid.repeat_interleave(parts, dim=1)
        half = half[:, None].expand(batch, count, parts, 2).reshape(batch, count*parts, 2)
        offset = offset[:, None].expand(batch, count, parts, 2).reshape(batch, count*parts, 2)
    critics = action_critics(points, flow, radii, valid, half, offset, command, float(dt), cfg)
    ok &= torch.isfinite(critics["loss"])
    penalty = torch.where(ok, critics["loss"], command.new_full((batch,), cfg.invalid_penalty))
    ct_penalty = torch.where(ok, critics["ct_loss"], command.new_full((batch,), cfg.invalid_penalty))
    is_penalty = torch.where(ok, critics["is_loss"], command.new_full((batch,), cfg.invalid_penalty))
    factor = float(weight) * (float(dt) if apply_dt else 1.0)
    return {"penalty": penalty, "reward": -factor * penalty,
            "ct_penalty_max": ct_penalty, "is_penalty_max": is_penalty,
            "mu_ct": critics["mu_ct"].masked_fill(~ok, float("nan")),
            "mu_is": critics["mu_is"].masked_fill(~ok, float("nan")),
            "state_valid": ok}


if __name__ == "__main__":
    # Safe, approaching-too-fast, overlapping: one static point per environment.
    points = torch.tensor([[[2., 0.]], [[.281, 0.]], [[.19, 0.]]])
    result = pointflow_reward(
        points, torch.zeros_like(points), torch.zeros(3, 1),
        torch.ones(3, 1, dtype=torch.bool),
        torch.tensor([[[.181, .130]]]).expand(3, -1, -1),
        torch.zeros(3, 1, 2), torch.tensor([[1., 0.]]).expand(3, -1), dt=.04,
    )
    print("penalty:", result["penalty"].tolist())
    print("added reward:", result["reward"].tolist())
