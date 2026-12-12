"""Original STTRL transitions and terminal flags, with opt-in additions only.

The original _get_reward runs exactly once, including its state/statistic updates.
The replacement arms return only its goal term plus the pre-physics point-flow
reward. Exact geometry monitoring is observational and never terminates a step.
"""
from copy import deepcopy
import hashlib
import time

import numpy as np

from mag_robot_nav.envs.config import (MIN_VELOCITY, MAX_VELOCITY,
    MIN_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY, ObstacleShape)
from mag_robot_nav.envs.geometry import pi_2_pi
from mag_robot_nav.envs.mag_robot_nav_env import MagRobotNavigationSimEnv
from mag_robot_nav.experiments.v84_rectangle.geometry import (
    body_obstacles, covering_wall_disks, rectangle_clearance_mm)
from mag_robot_nav.experiments.v84_rectangle.safety import build_certificate
from .mechanisms import actuator_reward, filter_with_backup, braking_backup


VARIANTS = {'original_sttrl': (False, False), 'reward': (True, False),
            'shield': (False, True), 'reward_shield': (True, True)}


class OriginalComparisonEnv(MagRobotNavigationSimEnv):
    def __init__(self, config, *, disable_shield=False, **kwargs):
        settings = config['v84_original']
        if settings['schema_version'] != 3:
            raise ValueError('This environment requires original-design schema 3')
        self.variant = settings['variant']
        self.reward_enabled, self.shield_enabled = VARIANTS[self.variant]
        self.shield_enabled &= not disable_shield
        if config['env']['domain_rand'] or config['env']['delay'] != 0:
            raise ValueError('Schema 3 requires deterministic zero-delay dynamics')
        if any(not stage[0] or stage[3] for stage in config['curriculum_learning']['stage_property']):
            raise ValueError('Schema 3 requires static obstacles and fixed goals')
        if kwargs.get('obstacle_shape', ObstacleShape.circle) != ObstacleShape.circle:
            raise ValueError('Only circular obstacles are supported')
        self.last_raw_guidance = 0.
        super().__init__(config=deepcopy(config), **kwargs)
        if self.dt != settings['control_dt_s'] or not 0 < self.dt <= 1:
            raise ValueError('Configured control period does not match original simulator')
        self.settings = settings
        self.half_extents_m = np.array([self.robot_length, self.robot_width]) * .0005
        self.lower_m = np.array([MIN_VELOCITY * .001, MIN_ANGULAR_VELOCITY])
        self.upper_m = np.array([MAX_VELOCITY * .001, MAX_ANGULAR_VELOCITY])
        self.wall_centers, self.wall_radii = covering_wall_disks(self.static_obstacles, settings['wall_spacing_m'])

    def _theta_reward(self, *args, **kwargs):
        self.last_raw_guidance = super()._theta_reward(*args, **kwargs)
        return self.last_raw_guidance

    def _tro_theta_reward(self, *args, **kwargs):
        self.last_raw_guidance = super()._tro_theta_reward(*args, **kwargs)
        return self.last_raw_guidance

    def _get_reward(self):
        # Calculate only the original goal scalar, using exactly the original
        # observation/previous distance. Delegate all side effects and flags.
        distance = np.hypot(self.observed_robot.x - self.goal.x,
                            self.observed_robot.y - self.goal.y)
        goal = .001 * np.sign(self.last_dist_to_goal - distance)
        if distance < self.arrival_threshold:
            goal = 1.
        old_collision_count = self.failed_collision_count
        legacy, terminated, truncated = super()._get_reward()
        self.last_original_reward = legacy
        self.last_goal_reward = goal * self.config['reward_coefficiency']['co_tracking_reward']
        self.last_guidance_reward = self.last_raw_guidance * self.config['reward_coefficiency']['co_guidance_reward']
        self.last_collision_reward = legacy - self.last_goal_reward - self.last_guidance_reward
        self.last_collision = self.failed_collision_count > old_collision_count
        self.last_legacy_collision_flag = bool(truncated)
        if self.reward_enabled:
            self.last_collision_reward = self.last_guidance_reward = 0.
            return self.last_goal_reward, terminated, truncated
        return legacy, terminated, truncated

    def _check_contract(self):
        r = self.robot
        if (not np.isfinite([r.x, r.y, r.yaw, r.vx, r.vy, r.vw]).all()
                or r.delay != 0 or r.vy != 0 or self.domain_rand or not self.is_static or self.dynamic_goal):
            raise ValueError('State violates static deterministic actuator contract')
        if (max(abs(MIN_VELOCITY-r.vx), abs(MAX_VELOCITY-r.vx)) > r.max_accel + 1e-12
                or max(abs(MIN_ANGULAR_VELOCITY-r.vw), abs(MAX_ANGULAR_VELOCITY-r.vw)) > r.max_angular_accel + 1e-12):
            raise ValueError('Acceleration clipping invalidates affine actuator model')

    def reset(self, *args, **kwargs):
        observation, info = super().reset(*args, **kwargs)
        self._check_contract()
        self.initial_clearance = rectangle_clearance_mm(self, self.robot.x, self.robot.y, self.robot.yaw)
        scene = [self.robot.x, self.robot.y, self.robot.yaw, self.robot.vx, self.robot.vw,
                 self.goal.x, self.goal.y,
                 *[v for o in self.obstacles for v in (o.x, o.y, o.radius)]]
        self.initial_scene = scene
        self.scene_hash = hashlib.sha256(np.asarray(scene, dtype=np.float64).tobytes()).hexdigest()
        return observation, {**info, 'initial_clearance_mm': self.initial_clearance,
                             'initial_clearance_valid': self.initial_clearance >= self.safe_dist,
                             'scene_sha256': self.scene_hash, 'initial_scene': scene}

    def step(self, normalized_action):
        self._check_contract()
        action = np.asarray(normalized_action)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Action must be a finite 2-vector')
        # Match the original scalar de-normalization, including input dtype.
        nominal = np.array([self._min_max_denormalize(action[0], MIN_VELOCITY, MAX_VELOCITY) * .001,
                            self._min_max_denormalize(action[1], MIN_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)])
        pre_pose = np.array([self.robot.x, self.robot.y, self.robot.yaw])
        current = np.array([self.robot.vx * .001, self.robot.vw])
        points, radii = body_obstacles(self, self.wall_centers, self.wall_radii)
        cert = build_certificate(points, radii, self.half_extents_m, current, self.dt,
                                 self.lower_m, self.upper_m, clearance=self.safe_dist * .001,
                                 **self.settings['certificate'])
        nominal_certified = cert.accepts(nominal)
        extra = {'reward': 0., 'penalty': 0., 'state_valid': True,
                 'ct_penalty_max': 0., 'is_penalty_max': 0.}
        if self.reward_enabled:
            extra = actuator_reward(points, radii, self.half_extents_m, current,
                                    nominal, self.dt, self.settings['reward'])
        applied = normalized_action  # No action roundtrip when additions are off.
        executed = nominal.copy()
        certified, v84_certified, backup_certified = nominal_certified, nominal_certified, False
        correction, filter_ms, candidates = 0., 0., 0
        status = 'disabled'
        if self.shield_enabled:
            started = time.perf_counter()
            guarded = filter_with_backup(cert, nominal, points, radii, self.half_extents_m,
                                         current, self.dt, self.settings['backup'])
            filter_ms = (time.perf_counter() - started) * 1000
            executed = guarded.command
            certified, v84_certified, backup_certified = guarded.certified, guarded.v84_certified, guarded.backup_certified
            correction, status, candidates = guarded.correction, guarded.status, guarded.candidates_checked
            if correction > 0:
                applied = 2 * (executed - self.lower_m) / (self.upper_m - self.lower_m) - 1
        observation, task_reward, terminated, truncated, info = super().step(applied)
        end = np.array([self.robot.x, self.robot.y, self.robot.yaw])
        delta = end - pre_pose
        delta[2] = pi_2_pi(delta[2])
        clearances = [rectangle_clearance_mm(self, *(pre_pose + fraction * delta))
                      for fraction in np.linspace(0, 1, self.settings['observer_substeps'] + 1)]
        minimum = float(min(clearances))
        reward = task_reward + extra['reward'] if self.reward_enabled else task_reward
        info.update(variant=self.variant, collision=bool(self.last_collision),
                    legacy_collision_flag=self.last_legacy_collision_flag,
                    task_reward=float(task_reward), original_reward=float(self.last_original_reward),
                    goal_reward=float(self.last_goal_reward), collision_reward=float(self.last_collision_reward),
                    guidance_reward=float(self.last_guidance_reward), safety_reward=float(extra['reward']),
                    environment_reward=float(reward), safety_penalty=float(extra['penalty']),
                    ct_penalty_max=float(extra['ct_penalty_max']), is_penalty_max=float(extra['is_penalty_max']),
                    reward_state_valid=bool(extra['state_valid']),
                    shield_enabled=self.shield_enabled, shield_status=status,
                    certified=bool(certified), v84_certified=bool(v84_certified),
                    backup_certified=bool(backup_certified), nominal_certified=bool(nominal_certified),
                    shield_intervened=bool(correction > 1e-9), shield_correction=correction,
                    filter_ms=filter_ms, filter_candidates=candidates,
                    nominal_command=nominal.tolist(), executed_command=executed.tolist(),
                    pre_velocity=current.tolist(), realized_velocity=[self.robot.vx * .001, self.robot.vw],
                    min_clearance_mm=minimum, exact_clearance_breach=minimum < self.safe_dist,
                    contact_or_overlap=minimum <= 0., initial_clearance_mm=self.initial_clearance,
                    initial_clearance_valid=self.initial_clearance >= self.safe_dist,
                    scene_sha256=self.scene_hash, action_clipped=bool(np.any(np.abs(action) > 1)))
        return observation, reward, terminated, truncated, info
