"""Actuator-aware point-flow adapter and V8.4 with a braking backup check.

Lengths are metres, velocities m/s and rad/s. The backup check certifies the
simulator's linear-position/linear-yaw interpolation, not hardware motion.
All obstacle disks cover static geometry. Original V8.4/reference code is reused
unchanged. A backup certificate is reported separately from a V8.4 certificate.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch

from mag_robot_nav.experiments.v84_rectangle.pointflow_reference import (
    PointFlowRewardConfig, pointflow_reward,
)
from mag_robot_nav.experiments.v84_rectangle.safety import filter_command


def held_velocity(current, command, dt):
    return (1. - dt) * np.asarray(current, float) + dt * np.asarray(command, float)


def actuator_reward(points, radii, half, current, nominal, dt, settings):
    """Score nominal proposal through the actuator, before shield/physics.

    Pad covering radii by the Euler-vs-arc translation bound for this proposal.
    CT and IS diagnostics are separate maxima; they need not add to the joint
    worst-pair penalty returned by the unmodified reference.
    """
    q = held_velocity(current, nominal, dt)
    padding = .5 * abs(q[0] * q[1]) * dt ** 2
    cfg = PointFlowRewardConfig(**settings['parameters'])
    tensor = torch.as_tensor(points, dtype=torch.float64).unsqueeze(0)
    args = (tensor, torch.zeros_like(tensor),
            torch.as_tensor(np.asarray(radii) + padding, dtype=torch.float64).unsqueeze(0),
            torch.ones(tensor.shape[:2], dtype=torch.bool),
            torch.as_tensor(half, dtype=torch.float64).reshape(1, 1, 2),
            torch.zeros(1, 1, 2, dtype=torch.float64),
            torch.as_tensor(q, dtype=torch.float64).reshape(1, 2), dt)
    result = pointflow_reward(*args, config=cfg, weight=settings['weight'], apply_dt=True)
    ct = pointflow_reward(*args, config=replace(cfg, intersample_weight=0.),
                          weight=settings['weight'], apply_dt=True)
    intersample = pointflow_reward(*args, config=replace(cfg, continuous_weight=0.),
                                   weight=settings['weight'], apply_dt=True)
    return {'reward': result['reward'].item(), 'penalty': result['penalty'].item(),
            'state_valid': result['state_valid'].item(),
            'ct_penalty_max': ct['penalty'].item(), 'is_penalty_max': intersample['penalty'].item(),
            'predicted_velocity': q, 'padding': padding}


def disk_clearances(points, radii, half):
    return np.linalg.norm(points - np.clip(points, -half, half), axis=-1) - radii


@dataclass
class BackupCheck:
    safe: bool
    lower_clearance: float
    used_fast_bound: bool


def braking_backup(points, radii, half, current, command, dt, *, clearance,
                   steps=16, substeps=4, reserve=1e-8):
    """Candidate for one step, then zero targets forever; conservative clearance.

    Each finite interval uses midpoint samples with a Lipschitz allowance for
    ALL times between samples. After the last finite interval, bound the entire
    remaining translation and rotation by a geometric series. A positive result
    covers an infinite zero-command suffix under the static deterministic model.
    It does not require every physically safe path to pass this sufficient test.
    """
    if not 0 < dt <= 1 or steps < 1 or substeps < 1:
        raise ValueError('Invalid backup horizon')
    points, radii, half = np.asarray(points), np.asarray(radii), np.asarray(half)
    if not len(points):
        return BackupCheck(True, float('inf'), True)
    alpha = 1. - dt
    q = held_velocity(current, command, dt)
    radius = np.linalg.norm(half)
    initial = float(np.min(disk_clearances(points, radii, half)))
    # dt/(1-alpha)=1 in this simulator. This covers the first step + all braking.
    whole_motion = dt / (1. - alpha) * (abs(q[0]) + radius * abs(q[1]))
    lower = initial - whole_motion
    if lower >= clearance + reserve:
        return BackupCheck(True, lower, True)
    velocities = q[None, :] * alpha ** np.arange(steps + 1)[:, None]
    yaw_changes = dt * velocities[:, 1]
    start_yaws = np.concatenate(([0.], np.cumsum(yaw_changes)[:-1]))
    deltas = dt * velocities[:, :1] * np.column_stack((np.cos(start_yaws), np.sin(start_yaws)))
    start_positions = np.vstack((np.zeros(2), np.cumsum(deltas, axis=0)[:-1]))
    fractions = (np.arange(substeps) + .5) / substeps
    positions = (start_positions[:, None, :] + fractions[None, :, None] * deltas[:, None, :]).reshape(-1, 2)
    yaws = (start_yaws[:, None] + fractions[None, :] * yaw_changes[:, None]).ravel()
    delta = points[None, :, :] - positions[:, None, :]
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    body = np.stack((c * delta[..., 0] + s * delta[..., 1],
                     -s * delta[..., 0] + c * delta[..., 1]), axis=-1)
    sample_clearance = disk_clearances(body, radii, half).min(axis=1)
    interval_allowance = dt / (2 * substeps) * (np.abs(velocities[:, 0]) + radius * np.abs(velocities[:, 1]))
    finite_lower = float(np.min(sample_clearance - np.repeat(interval_allowance, substeps)))
    end_position = deltas.sum(axis=0)
    end_yaw = yaw_changes.sum()
    end_body = (points - end_position) @ np.array([[np.cos(end_yaw), -np.sin(end_yaw)],
                                                [np.sin(end_yaw), np.cos(end_yaw)]])
    tail_motion = dt * alpha / (1. - alpha) * (abs(velocities[-1, 0]) + radius * abs(velocities[-1, 1]))
    tail_lower = float(disk_clearances(end_body, radii, half).min() - tail_motion)
    lower = min(initial, finite_lower, tail_lower)
    return BackupCheck(lower >= clearance + reserve, lower, False)


@dataclass
class GuardResult:
    command: np.ndarray
    certified: bool
    v84_certified: bool
    backup_certified: bool
    status: str
    correction: float
    backup_lower_clearance: float
    candidates_checked: int


def filter_with_backup(certificate, nominal, points, radii, half, current, dt, settings):
    """V8.4 candidate search plus a conservative braking-suffix requirement.

    A zero command certified by the complete backup check may be executed even
    if the more conservative V8.4 interval family rejects it. This path is named
    backup_only and never represented as passing V8.4. Failure stays explicit.
    """
    c = certificate
    nominal = np.asarray(nominal, float)
    options = dict(clearance=settings['clearance_m'], steps=settings['steps'],
                   substeps=settings['substeps'], reserve=settings['reserve_m'])
    checked = 0

    def check(command):
        nonlocal checked
        checked += 1
        return braking_backup(points, radii, half, current, command, dt, **options)

    def result(command, v84, backup, status):
        return GuardResult(command, bool(backup.safe), bool(v84), bool(backup.safe), status,
                           float(np.linalg.norm((command - nominal) / c.scales)),
                           backup.lower_clearance, checked)

    if c.accepts(nominal):
        backup = check(nominal)
        if backup.safe:
            return result(nominal.copy(), True, backup, 'nominal')
    projected = filter_command(c, nominal)
    brake = np.clip(np.zeros(2), c.lower, c.upper)
    candidates = [projected.command]
    # Deterministic bounded search, from least correction to greatest. No blend
    # is accepted without recertifying both interval and braking conditions.
    for factor in (.75, .5, .25, 0.):
        candidates.extend((factor * nominal,
                           np.array([factor * nominal[0], nominal[1]]),
                           factor * projected.command))
    candidates.append(brake)
    candidates = sorted({tuple(np.clip(u, c.lower, c.upper)) for u in candidates},
                        key=lambda u: np.sum(((np.asarray(u) - nominal) / c.scales) ** 2))
    for candidate in candidates:
        command = np.asarray(candidate)
        if c.accepts(command):
            backup = check(command)
            if backup.safe:
                return result(command, True, backup, 'backup_guard')
    backup = check(brake)
    if backup.safe:
        return result(brake, c.accepts(brake), backup, 'backup_only')
    return result(brake, c.accepts(brake), backup, 'uncertified_brake')
