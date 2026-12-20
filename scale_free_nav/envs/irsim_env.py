"""Gymnasium observations and dimensionless rewards for one IR-SIM robot."""

from collections import deque
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import gymnasium as gym
from matplotlib import pyplot as plt
import numpy as np
from shapely.affinity import rotate, scale, translate
import yaml

from .._paths import ensure_simulators_on_path
from ..capabilities import Capability, HOLDOUTS, sample_capability, sample_universal_capability
from ..dwa import FixedScalePhysicalMPPI, PhysicalDWA
from ..dynamics import DriveParameters
from ..flow_policy import DCSVFFlowPolicy, FlowMPPIController
from ..geometry import PolygonFootprint
from ..representation import (
    BACKUP_MODELS, Observation, POINT_FEATURES, lidar_chord_samples,
    point_features, point_features_orig, viability_field,
)
from ..rl import NavigationReward, continuous_discount
from ..scale_free_mppi import ScaleFreeModalMPPI, ScaleFreeMPPIConfig
from .irsim_courses import TURN_CASES, CUT_IN_CASES, DYNABARN_COURSES, MOTION_COURSES, STRESS_COURSES, make_course

ensure_simulators_on_path()
import irsim  # noqa: E402

ENCODINGS = ("v1", "v1_orig", "v2", "raw_lidar", "geometric_lidar", "lidar_vel")
PHASE1_FACTORS = ("lidar", *BACKUP_MODELS)


def _world_to_body(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class _LaggedDifferentialDrive:
    """IR-SIM kinematics hook backed by the same dynamics as the DCSVF rollout."""

    name = "diff"
    noise = False

    def __init__(self, parameters):
        self.parameters = parameters
        self.model = parameters.dimensionless()
        self.command_units = np.array([parameters.v_max, parameters.omega_max])
        self.pose_units = np.array([parameters.length, parameters.length, 1.0])
        self.velocity = np.zeros(2)

    def step(self, state, velocity, step_time):
        normalized = np.r_[state[:, 0] / self.pose_units, self.velocity]
        integrated = self.model.step(
            normalized, velocity[:, 0] / self.command_units, step_time / self.parameters.time_scale
        )
        self.velocity = integrated[3:]
        pose = integrated[:3] * self.pose_units
        pose[2] = (pose[2] + np.pi) % (2 * np.pi) - np.pi
        return pose[:, None]


class DCSVFEnv(gym.Env):
    """Single-robot IR-SIM environment with a V1 or V2 observation.

    The YAML robot must have differential kinematics, one 2D lidar, a goal,
    and velocity limits covering the drive's symmetric command box.
    IR-SIM's own acceleration clipping must be disabled for the ego robot.
    """

    def __init__(
        self,
        simulator,
        drive: DriveParameters,
        *,
        encoding="v2",
        reward=NavigationReward(),
        beta=0.1,
        episode_time=12.0,
        goal_radius=0.42,
        safety_clearance=0.025,
        backup_steps=12,
        backup_lidar="points",
        backup_model="full",
        field_horizon=0.8,
        clearance_scale=0.15,
        terminal_hold=0.0,
        phase1_factor=None,
        yaw_jitter=0.0,
        lateral_jitter=0.0,
        initial_velocity=(0.0, 0.0),
        min_linear_command=-1.0,
        command_delay_steps=0,
        obs_vel_noise_std=0.0,
        obs_vel_dropout=0.0,
        grid_size=11,
        split_static_dynamic=False,
        dyn_const_buffer=0.0,
        dyn_conformal_q=0.0,
        obs_packet_age=0.0,
        dt_ref_star=0.15,
        dyn_conformal_t_cap=None,
        dyn_conformal_cap=None,
    ):
        super().__init__()
        if encoding not in ENCODINGS:
            raise ValueError("Choose V1, V2, raw lidar, geometry-scaled lidar or lidar_vel")
        if backup_model not in BACKUP_MODELS:
            raise ValueError(f"Unknown backup model {backup_model!r}")
        if phase1_factor is not None and (
            phase1_factor not in PHASE1_FACTORS or encoding != "v2" or backup_lidar != "points"
        ):
            raise ValueError("Phase 1 factors require the common V2 observation and point lidar")
        if backup_lidar not in ("points", "interpolated", "covered") or (
            encoding != "v2" and backup_lidar != "points"
        ):
            raise ValueError("Lidar chord sampling requires the V2 field")
        if len(simulator.robot_list) != 1:
            raise ValueError("DCSVFEnv requires one IR-SIM robot")
        self.simulator = simulator
        self.robot = simulator.robot_list[0]
        if (
            self.robot.kinematics != "diff" or self.robot.goal is None
            or getattr(self.robot, "lidar", None) is None
            or self.robot.state.size != 3
        ):
            raise ValueError("Expected differential kinematics, a goal, and a 2D lidar")
        self.drive = _LaggedDifferentialDrive(drive)
        units = self.drive.command_units
        if (
            np.any(self.robot.vel_max.ravel() < units)
            or np.any(self.robot.vel_min.ravel() > -units)
            or not np.all(np.isposinf(self.robot.info.acce))
            or self.robot.kf.noise
        ):
            raise ValueError("Configure the full command box, with no IR-SIM acceleration limit or noise")
        limits = [episode_time, goal_radius, safety_clearance, yaw_jitter, lateral_jitter]
        if (not np.all(np.isfinite(limits)) or min(limits) < 0
                or episode_time == 0 or goal_radius == 0 or backup_steps < 1):
            raise ValueError("Invalid episode or observation limits")
        self.initial_velocity = np.asarray(initial_velocity, dtype=float).copy()
        if self.initial_velocity.shape != (2,) or not np.all(np.abs(self.initial_velocity) <= 1):
            raise ValueError("Initial normalized velocity must be within the unit box")

        self.robot.kf = self.drive
        self.perceived_model = self.drive.model
        self.dt = simulator.step_time / drive.time_scale
        self.discount = float(continuous_discount(beta, self.dt))
        self.max_steps = int(np.ceil(episode_time / self.dt))
        self.reward_model = reward
        self.goal_radius = goal_radius
        self.safety_clearance = safety_clearance
        self.backup_steps = backup_steps
        self.backup_lidar = backup_lidar
        self.backup_model = backup_model
        self.field_horizon = field_horizon
        self.clearance_scale = clearance_scale
        self.terminal_hold = terminal_hold
        self.phase1_factor = phase1_factor
        self.yaw_jitter, self.lateral_jitter = yaw_jitter, lateral_jitter
        self.min_linear_command = float(min_linear_command)
        self.command_delay_steps = int(command_delay_steps)
        if not -1.0 <= self.min_linear_command <= 0.0 or self.command_delay_steps < 0:
            raise ValueError("Expected min_linear_command in [-1, 0] and nonnegative delay steps")
        self.obs_vel_noise_std = float(obs_vel_noise_std)
        self.obs_vel_dropout = float(obs_vel_dropout)
        self.grid_size = int(grid_size)
        self.split_static_dynamic = bool(split_static_dynamic)
        self.field_channels = 5 if self.split_static_dynamic else 4
        self.dyn_const_buffer = float(dyn_const_buffer)
        self.dyn_conformal_q = float(dyn_conformal_q)
        self.obs_packet_age = float(obs_packet_age)
        self.dt_ref_star = float(dt_ref_star)
        self.dyn_conformal_t_cap = dyn_conformal_t_cap
        self.dyn_conformal_cap = dyn_conformal_cap
        self._command_queue = deque()
        self.obstacle_commands = None
        self._drop_obs_vel = False
        self.encoding = encoding
        x, y, yaw = self.robot.state.ravel()
        body = rotate(translate(self.robot.geometry, -x, -y), -yaw,
                      origin=(0, 0), use_radians=True)
        normalized = scale(body, xfact=1 / drive.length, yfact=1 / drive.length, origin=(0, 0))
        self.footprint = PolygonFootprint(normalized)
        bounds = np.asarray(normalized.bounds).reshape(2, 2)
        self.footprint_width = bounds[1, 1] - bounds[0, 1]

        self.scan_size = len(self.robot.get_lidar_scan()["ranges"])
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        spaces = {"aux": gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)}
        if encoding == "v2":
            spaces["field"] = gym.spaces.Box(
                -1, 1, shape=(self.field_channels, self.grid_size, self.grid_size), dtype=np.float32
            )
            if phase1_factor is not None:
                spaces["scan"] = gym.spaces.Box(
                    -np.inf, np.inf, shape=(self.scan_size, 4), dtype=np.float32
                )
        elif encoding in ("v1", "v1_orig"):
            spaces["points"] = gym.spaces.Box(
                -np.inf, np.inf, shape=(self.scan_size, len(POINT_FEATURES)), dtype=np.float32
            )
            spaces["point_mask"] = gym.spaces.MultiBinary(self.scan_size)
        elif encoding == "lidar_vel":
            spaces["scan"] = gym.spaces.Box(
                -np.inf, np.inf, shape=(self.scan_size, 4), dtype=np.float32
            )
        else:
            spaces["ranges"] = gym.spaces.Box(0, np.inf, shape=(self.scan_size,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)
        self._done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.drive.velocity.fill(0)
        self.simulator.reset()
        pose = self.robot.state.ravel().copy()
        pose[1] += self.np_random.uniform(-self.lateral_jitter, self.lateral_jitter) * self.drive.parameters.length
        pose[2] += self.np_random.uniform(-self.yaw_jitter, self.yaw_jitter)
        self.robot.set_state(pose)
        self.drive.velocity[:] = self.initial_velocity
        self.robot.set_velocity(self.drive.velocity * self.drive.command_units)
        self.simulator.build_tree()
        self.robot.sensor_step()
        self.previous = np.zeros(2)
        self._command_queue = deque(
            [np.zeros(2, dtype=float) for _ in range(self.command_delay_steps)]
        )
        self._drop_obs_vel = bool(
            self.obs_vel_dropout > 0.0 and self.np_random.random() < self.obs_vel_dropout
        )
        self._steps = 0
        self._done = False
        observation, self.goal_distance, _ = self._observe()
        return observation, {"discount": self.discount}

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset the environment after an episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.all(np.isfinite(action) & (np.abs(action) <= 1)):
            raise ValueError("Expected a normalized command within the unit box")

        executed = np.array(
            [np.clip(action[0], self.min_linear_command, 1.0), np.clip(action[1], -1.0, 1.0)],
            dtype=float,
        )
        if self.command_delay_steps > 0:
            self._command_queue.append(executed)
            applied = self._command_queue.popleft()
        else:
            applied = executed
        command = (applied * self.drive.command_units)[:, None]
        if self.obstacle_commands is None:
            self.simulator.step(command)
        else:
            # An optional exogenous script is indexed by the elapsed hold count.
            # Its next velocity is only applied after the ego decision is final.
            self.simulator.step([command, *self.obstacle_commands(self._steps)])
        self.robot.set_velocity(self.drive.velocity * self.drive.command_units)
        previous = self.previous
        self.previous = executed.copy()
        self._steps += 1
        observation, distance, clearance = self._observe()
        collided = bool(self.robot.collision)
        reached = bool(distance <= self.goal_radius and not collided)
        reward = self.reward_model.evaluate(
            dt=self.dt, progress=self.goal_distance - distance, clearance=clearance,
            reached=reached, collided=collided, command=executed, previous_command=previous,
        )
        self.goal_distance = distance
        terminated = collided or reached
        truncated = self._steps >= self.max_steps and not terminated
        self._done = terminated or truncated
        return observation, reward, terminated, truncated, {
            "is_success": reached, "collision": collided, "discount": self.discount,
            "clearance": clearance, "goal_distance": distance,
        }

    def close(self):
        self.robot.set_velocity([0, 0])
        if self.simulator.disable_all_plot:
            # IR-SIM creates the figure during construction even when end() skips plotting.
            plt.close(self.simulator._env_plot.fig)
        else:
            self.simulator.end(ending_time=0)

    def set_perceived_model(self, model):
        """Override the dynamics model used for observations without changing true physics."""
        self.perceived_model = model

    def navigation_observation(self):
        """Return the current dimensionless lidar, goal, and actuator state."""
        observation, _ = self._scan_observation()
        return observation

    def _scan_observation(self):
        pose = self.robot.state.ravel()
        goal = (self.robot.goal.ravel()[:2] - pose[:2]) @ _world_to_body(pose[2])
        scan = self.robot.get_lidar_scan()
        ranges = np.asarray(scan["ranges"])
        angles = np.linspace(scan["angle_min"], scan["angle_max"], len(ranges))
        hit = np.isfinite(ranges) & (ranges < scan["range_max"]) & (ranges >= scan["range_min"])
        offsets = np.asarray(self.robot.get_lidar_offset())
        directions = angles[hit] + offsets[2]
        points = ranges[hit, None] * np.column_stack((np.cos(directions), np.sin(directions)))
        points += offsets[:2]
        velocity = np.asarray(scan["velocity"]).T[hit] @ _world_to_body(pose[2])
        if self._drop_obs_vel:
            velocity = np.zeros_like(velocity)
        elif self.obs_vel_noise_std > 0.0 and len(velocity) > 0:
            moving = np.linalg.norm(velocity, axis=-1) > 1e-6
            if np.any(moving):
                noise = self.np_random.normal(
                    0.0, self.obs_vel_noise_std * self.drive.parameters.v_max,
                    size=velocity[moving].shape,
                )
                velocity = velocity.copy()
                velocity[moving] += noise
        physical = self.drive.parameters
        observation = Observation.from_physical(
            physical, points, self.drive.velocity * self.drive.command_units, goal,
            obstacle_velocity=velocity, safety_clearance=self.safety_clearance * physical.length,
        )
        return observation, hit

    def _observe(self):
        data, hit = self._scan_observation()
        heading = np.arctan2(data.goal[1], data.goal[0])
        distance = np.linalg.norm(data.goal)
        model = self.perceived_model
        aux = np.r_[
            data.velocity, distance, np.sin(heading), np.cos(heading), model.turn,
            model.acceleration, model.braking, model.angular_acceleration, model.linear_lag,
            model.angular_lag, self.footprint_width, self.dt, self.previous,
        ].astype(np.float32)
        clearance = float(np.min(
            self.footprint.signed_distance(data.points) - data.safety_clearance, initial=np.inf
        ))
        if self.encoding == "v2":
            result = {"aux": aux}
            if self.phase1_factor is not None:
                scan = self.robot.get_lidar_scan()
                ranges = np.where(hit, scan["ranges"], scan["range_max"])
                common = np.zeros((self.scan_size, 4), dtype=np.float32)
                common[:, 0] = ranges / self.drive.parameters.length
                common[hit, 1:3] = data.obstacle_velocity
                common[:, 3] = hit
                result["scan"] = common
                if self.phase1_factor == "lidar":
                    result["field"] = np.zeros(
                        (self.field_channels, self.grid_size, self.grid_size), dtype=np.float32
                    )
                    return result, distance, clearance
            backup = None
            if self.backup_lidar != "points":
                backup = lidar_chord_samples(data, hit, cover_chord=self.backup_lidar == "covered")
            field = viability_field(
                model, self.footprint, data, grid_size=self.grid_size, horizon=self.field_horizon,
                steps_per_phase=self.backup_steps, clearance_scale=self.clearance_scale,
                backup_observation=backup, backup_model=self.phase1_factor or self.backup_model,
                terminal_hold=self.terminal_hold,
                min_linear_command=self.min_linear_command,
                dyn_const_buffer=self.dyn_const_buffer,
                dyn_conformal_q=self.dyn_conformal_q,
                obs_packet_age=self.obs_packet_age,
                dt_ref_star=self.dt_ref_star,
                dyn_conformal_t_cap=self.dyn_conformal_t_cap,
                dyn_conformal_cap=self.dyn_conformal_cap,
                split_static_dynamic=self.split_static_dynamic,
            )
            result["field"] = field.channels.astype(np.float32)
            return result, distance, clearance
        if self.encoding == "lidar_vel":
            scan = self.robot.get_lidar_scan()
            ranges = np.where(hit, scan["ranges"], scan["range_max"])
            common = np.zeros((self.scan_size, 4), dtype=np.float32)
            common[:, 0] = ranges / scan["range_max"]
            common[hit, 1:3] = data.obstacle_velocity
            common[:, 3] = hit
            return {"aux": aux, "scan": common}, distance, clearance
        if self.encoding not in ("v1", "v1_orig"):
            scan = self.robot.get_lidar_scan()
            raw = np.asarray(scan["ranges"])
            ranges = np.where(hit, raw, scan["range_max"])
            if self.encoding == "geometric_lidar":
                ranges = ranges / self.drive.parameters.length
                aux[5:13] = 0
            else:
                aux[2] = distance * self.drive.parameters.length
            return {"aux": aux, "ranges": ranges.astype(np.float32)}, distance, clearance

        features = np.zeros((self.scan_size, len(POINT_FEATURES)), dtype=np.float32)
        if self.encoding == "v1_orig":
            features[hit] = point_features_orig(model, self.footprint, data, self.dt)
        else:
            features[hit] = point_features(model, self.footprint, data)
        return {"aux": aux, "points": features, "point_mask": hit.astype(np.int8)}, distance, clearance


_TEMPLATE = Path(__file__).with_name("baseline_world.yaml")
_REFERENCE_LENGTH = 0.6
_FIELD_ABLATIONS = {"reachability": 0, "cbf": 1, "backup": 2}

ALL_8_COURSES = (
    "right_angle", "braking_turn", "crossing", "fast_cut_in", "diagonal_pass",
    "barn_static", "dyna_barn", "dyna_barn_mixed",
)
CLASSIC_5 = ("right_angle", "braking_turn", "crossing", "fast_cut_in", "diagonal_pass")
RANDOM_3 = ("barn_static", "dyna_barn", "dyna_barn_mixed")


class CapabilityEnv(gym.Env):
    """Recreate a headless IR-SIM world at each reset for a sampled dimensionless capability."""

    def __init__(
        self,
        encoding: str = "v2",
        seed: int = 4,
        course: str = "open",
        ablation: str | None = None,
        lidar_beams: int | None = None,
        backup_lidar: str = "points",
        backup_model: str = "full",
        field_horizon: float = 0.8,
        clearance_scale: float = 0.15,
        terminal_hold: float = 0.5,
        phase1_factor: str | None = None,
        universal_dr: bool = False,
        scale_goal_thresholds: bool = False,
        forward_only_prob: float = 0.0,
        delay_prob: float = 0.0,
        obs_vel_noise_std: float = 0.0,
        obs_vel_dropout: float = 0.0,
    ):
        super().__init__()
        self.encoding = encoding
        self.training_course = course
        if ablation is not None and (encoding != "v2" or ablation not in (*_FIELD_ABLATIONS, "pi")):
            raise ValueError("The requested ablation requires a supported V2 feature")
        self.ablation = ablation
        self.lidar_beams = lidar_beams
        self.backup_lidar = backup_lidar
        self.backup_model = backup_model
        self.field_horizon = field_horizon
        self.clearance_scale = clearance_scale
        self.terminal_hold = terminal_hold
        self.phase1_factor = phase1_factor
        self.universal_dr = bool(universal_dr)
        self.scale_goal_thresholds = bool(scale_goal_thresholds)
        self.forward_only_prob = float(forward_only_prob)
        self.delay_prob = float(delay_prob)
        self.obs_vel_noise_std = float(obs_vel_noise_std)
        self.obs_vel_dropout = float(obs_vel_dropout)
        self._temporary = TemporaryDirectory(prefix="dcsvf-world-")
        self._world = Path(self._temporary.name) / "world.yaml"
        self._template = yaml.safe_load(_TEMPLATE.read_text())
        self._episode = None
        self._build_episode(np.random.default_rng(seed), "train", None)
        self.observation_space = self._episode.observation_space
        self.action_space = self._episode.action_space

    def _build_episode(
        self,
        rng,
        split,
        course,
        half_width_range=(0.39, 0.46),
        min_linear_command=None,
        capability=None,
    ):
        if self._episode is not None:
            self._episode.close()
        if capability is not None:
            pass
        elif self.universal_dr and split == "train":
            capability = sample_universal_capability(rng)
        else:
            capability = sample_capability(rng, split)
        parameters = capability.drive_parameters()
        scene = deepcopy(self._template)
        factor = parameters.length / _REFERENCE_LENGTH
        if course is None:
            course = self.training_course
            if course == "stress":
                course = str(rng.choice(("open", *STRESS_COURSES), p=[0.15, 0.425, 0.425]))
            elif course == "dynamic_mix":
                course = str(rng.choice((*STRESS_COURSES, "crossing"), p=[0.25, 0.25, 0.50]))
            elif course == "dynamic_mix_60_40":
                course = str(rng.choice((*STRESS_COURSES, "crossing"), p=[0.30, 0.30, 0.40]))
            elif course == "universal_dynabarn":
                course = str(
                    rng.choice(
                        (*STRESS_COURSES, "crossing", *DYNABARN_COURSES),
                        p=[0.10, 0.10, 0.10, 0.25, 0.25, 0.20],
                    )
                )
        layout = make_course(course, rng, factor, parameters.v_max, half_width_range=half_width_range)
        self.course = course
        self.corner = layout.corner
        world = scene["world"]
        world["width"] *= factor
        world["height"] *= factor

        robot = scene["robot"][0]
        robot["state"] = (np.asarray(layout.start) * [factor, factor, 1]).tolist()
        robot["goal"] = (np.asarray(layout.goal) * [factor, factor, 1]).tolist()
        half_length = parameters.length / 2.0
        half_width = half_length * capability.aspect
        robot["shape"]["vertices"] = [
            [-half_length, -half_width],
            [half_length, -half_width],
            [half_length, half_width],
            [-half_length, half_width],
        ]
        robot["vel_min"] = [-parameters.v_max, -parameters.omega_max]
        robot["vel_max"] = [parameters.v_max, parameters.omega_max]
        for sensor in robot["sensors"]:
            for key in ("range_min", "range_max"):
                sensor[key] *= factor
            if self.lidar_beams is not None:
                sensor["number"] = self.lidar_beams

        scene["obstacle"] = layout.obstacles
        if self.scale_goal_thresholds:
            # IR-SIM's default arrival threshold is an absolute 0.1 m. Preserve
            # its ratio to body length when performing matched similarity tests.
            for entity in (robot, *scene["obstacle"]):
                if not entity.get("static", False):
                    entity["goal_threshold"] = float(.10 * factor)
        self._world.write_text(yaml.safe_dump(scene))
        simulator = irsim.make(
            str(self._world),
            display=False,
            disable_all_plot=True,
            log_level="ERROR",
            seed=int(rng.integers(0, 2**31)),
        )
        if min_linear_command is None:
            min_v = 0.0 if (self.forward_only_prob > 0.0 and rng.random() < self.forward_only_prob) else -1.0
        else:
            min_v = float(min_linear_command)
        delay_steps = 1 if (self.delay_prob > 0.0 and rng.random() < self.delay_prob) else 0
        self._episode = DCSVFEnv(
            simulator,
            parameters,
            encoding=self.encoding,
            yaw_jitter=layout.yaw_jitter,
            lateral_jitter=layout.lateral_jitter,
            episode_time=layout.episode_time,
            initial_velocity=(layout.initial_speed, 0),
            backup_lidar=self.backup_lidar,
            backup_model=self.backup_model,
            field_horizon=self.field_horizon,
            clearance_scale=self.clearance_scale,
            terminal_hold=self.terminal_hold,
            phase1_factor=self.phase1_factor,
            min_linear_command=min_v,
            command_delay_steps=delay_steps,
            obs_vel_noise_std=self.obs_vel_noise_std,
            obs_vel_dropout=self.obs_vel_dropout,
        )
        self.capability = capability

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        options = options or {}
        self._build_episode(
            self.np_random,
            options.get("split", "train"),
            options.get("course"),
            options.get("half_width_range", (0.39, 0.46)),
            options.get("min_linear_command"),
            options.get("capability"),
        )
        if "episode_step_limit" in options:
            self._episode.max_steps = options["episode_step_limit"]
        if "command_delay_steps" in options:
            delay = options["command_delay_steps"]
            if not isinstance(delay, (int, np.integer)) or delay < 0:
                raise ValueError("Expected a nonnegative command delay in holds")
            self._episode.command_delay_steps = int(delay)
        observation, info = self._episode.reset(seed=int(self.np_random.integers(0, 2**31)))
        return self._mask(observation), {**info, "capability": vars(self.capability).copy()}

    def step(self, action):
        observation, reward, terminated, truncated, info = self._episode.step(action)
        info = {
            **info,
            "is_static_course": self.course not in (*MOTION_COURSES, "dyna_barn", "dyna_barn_mixed", *CUT_IN_CASES[1:], *TURN_CASES),
        }
        return self._mask(observation), reward, terminated, truncated, info

    def _mask(self, observation):
        if self.ablation == "pi":
            observation["aux"][5:12].fill(0)
        elif self.ablation is not None:
            observation["field"][_FIELD_ABLATIONS[self.ablation]].fill(0)
        return observation

    def close(self):
        if self._episode is not None:
            self._episode.close()
            self._episode = None
        self._temporary.cleanup()


def make_irsim_controller(kind: str, ckpt_path: str | Path | None = None, *, mppi_samples: int = 64, use_system2: bool = True, seed: int = 7):
    """Instantiate an IR-SIM controller (`flow`, `cold_mppi`, `dwa_known`, `dwa_fixed`, `mppi_fixed`)."""
    if kind == "flow":
        pol = DCSVFFlowPolicy.load(ckpt_path, device="cpu")
        cfg = ScaleFreeMPPIConfig(horizon=pol.horizon, n_samples=mppi_samples, n_iters=2)
        return FlowMPPIController(
            pol, mppi_config=cfg, use_system2=use_system2, k_proposals=16, n_ode_steps=4, seed=seed
        )
    if kind == "cold_mppi":
        return ScaleFreeModalMPPI(ScaleFreeMPPIConfig(horizon=8, n_samples=mppi_samples, n_iters=2), seed=seed)
    if kind == "dwa_known":
        return PhysicalDWA(fixed_reference=False)
    if kind == "dwa_fixed":
        return PhysicalDWA(fixed_reference=True)
    if kind == "mppi_fixed":
        return FixedScalePhysicalMPPI(n_samples=mppi_samples, n_iters=2, seed=seed)
    raise ValueError(f"Unknown IR-SIM controller kind: {kind}")


def act_irsim(kind: str, ctrl, obs, inner: DCSVFEnv, cap_aspect: float, prev_seq_box: list):
    """Execute one control step in IR-SIM for any supported controller kind."""
    nav = inner.navigation_observation()
    if kind == "flow":
        u, _ = ctrl.act(
            obs,
            inner.perceived_model,
            inner.footprint,
            nav,
            min_linear_command=-1.0,
            prev_u=inner.previous,
            dt_star=inner.dt,
        )
        return u
    if kind == "cold_mppi":
        res = ctrl.solve(
            inner.perceived_model,
            inner.footprint,
            nav,
            min_linear_command=-1.0,
            prev_u=inner.previous,
            warm_start=prev_seq_box[0],
        )
        u, _, _ = ctrl.certify_action_with_brake(
            inner.perceived_model,
            inner.footprint,
            nav,
            res["action"],
            dt_sim_star=inner.dt,
            min_linear_command=-1.0,
        )
        prev_seq_box[0] = np.vstack([res["sequence"][1:], res["sequence"][-1:]])
        return u
    if kind in ("dwa_known", "dwa_fixed"):
        return ctrl.act(
            inner.drive.parameters, cap_aspect, nav, min_linear_command=-1.0, prev_u=inner.previous
        )
    if kind == "mppi_fixed":
        return ctrl.act(
            inner.drive.parameters,
            nav,
            min_linear_command=-1.0,
            prev_u=inner.previous,
            dt_physical=inner.simulator.step_time,
        )
    raise ValueError(kind)


def evaluate_irsim_course(policy_fn, env: CapabilityEnv, episodes: int, seed_start: int, course: str, splits=None):
    """Evaluate a policy callable over one IR-SIM course across train/holdout splits."""
    splits = splits if splits is not None else ("train", *HOLDOUTS)
    results = {}
    for split in splits:
        rows = []
        for seed in range(seed_start, seed_start + episodes):
            obs, info = env.reset(seed=seed, options={"split": split, "course": course})
            step_count = 0
            while True:
                action = policy_fn(obs)
                obs, _, terminated, truncated, info = env.step(action)
                step_count += 1
                if terminated or truncated:
                    outcome = "success" if info["is_success"] else "collision" if info["collision"] else "timeout"
                    rows.append({"episode": seed, "outcome": outcome, "steps": step_count})
                    break
        results[split] = {
            "episodes": len(rows),
            "successes": sum(r["outcome"] == "success" for r in rows),
            "collisions": sum(r["outcome"] == "collision" for r in rows),
            "timeouts": sum(r["outcome"] == "timeout" for r in rows),
        }
    return results


def eval_irsim_scale_aspect_cell(
    kind: str,
    ckpt_path: str | Path | None,
    *,
    length_m: float,
    aspect: float,
    use_system2: bool = True,
    mppi_samples: int = 64,
    episodes_per_course: int = 8,
    courses=("right_angle", "barn_static", "dyna_barn", "dyna_barn_mixed"),
):
    """Evaluate one (length_m, aspect) cell of the IR-SIM Scale x Aspect generalization matrix."""
    ctrl = make_irsim_controller(kind, ckpt_path, mppi_samples=mppi_samples, use_system2=use_system2)
    env = CapabilityEnv("v2", seed=4, course="open", backup_model="full", terminal_hold=0.5)
    diag_ref = 0.60 * float(np.hypot(1.0, aspect))
    hw_lo = max(0.41, 0.5 * diag_ref + 0.08)
    hw_hi = max(0.48, 0.5 * diag_ref + 0.14)
    v_nom = 0.80 * float(np.sqrt(length_m / 0.60))
    rng_cap = np.random.default_rng(7000 + int(round(length_m * 100)) * 31 + int(round(aspect * 100)))

    succ = coll = to = tot = 0
    step_ms = []
    try:
        for c_idx, course in enumerate(courses):
            for ep in range(episodes_per_course):
                cap = Capability(
                    length=float(length_m),
                    speed=float(v_nom * rng_cap.uniform(0.88, 1.15)),
                    turn=float(rng_cap.uniform(1.05, 1.85)),
                    acceleration=float(rng_cap.uniform(1.00, 1.80)),
                    braking=float(rng_cap.uniform(0.90, 1.80)),
                    angular_acceleration=float(rng_cap.uniform(1.80, 3.60)),
                    linear_lag=float(rng_cap.uniform(0.12, 0.34)),
                    angular_lag=float(rng_cap.uniform(0.08, 0.24)),
                    aspect=float(aspect),
                )
                obs, _ = env.reset(
                    seed=40000 + c_idx * 1000 + ep,
                    options={"course": course, "capability": cap, "half_width_range": (hw_lo, hw_hi)},
                )
                prev_seq = [None]
                if hasattr(ctrl, "reset"):
                    ctrl.reset()
                while True:
                    inner = env._episode
                    t0 = perf_counter()
                    u = act_irsim(kind, ctrl, obs, inner, aspect, prev_seq)
                    step_ms.append((perf_counter() - t0) * 1e3)
                    obs, _, term, trunc, info = env.step(u)
                    if term or trunc:
                        if info.get("is_success"):
                            succ += 1
                        elif info.get("collision"):
                            coll += 1
                        else:
                            to += 1
                        tot += 1
                        break
    finally:
        env.close()
    return {
        "length_m": float(length_m),
        "aspect": float(aspect),
        "episodes": tot,
        "success": succ,
        "collision": coll,
        "timeout": to,
        "sr": succ / max(1, tot),
        "cr": coll / max(1, tot),
        "median_ms": float(np.median(step_ms)) if step_ms else 0.0,
    }
