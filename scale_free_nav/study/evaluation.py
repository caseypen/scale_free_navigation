"""Paired IR-SIM experiments. No risk, identification or sensor changes by default."""

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np

from .. import (
    DCSVFFlowPolicy,
    FlowMPPIController,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
)
from ..dwa import PhysicalDWA
from ..envs.irsim_env import CapabilityEnv
from ..online_id import BayesianDriveID
from .ablation import inputs
from .actuation import Compensation, calibration
from .crossings import network_input
from .field_policy import accepts, field_action, makes_progress
from .guidance import LocalGeodesicGuidance
from .sensing import TrackSensor
from .traffic import GUARDS, Traffic, traffic_guard
from .vor_network import UnifiedDCSVFPolicy, UnifiedScaleFreeController

VFG_POLICIES = (
    "vfg_full",
    "vfg_analytic",
    "vfg_no_guide",
    "vfg_s1_only",
    "analytic_guided",
    "cold_guided",
)

POLICIES = (
    "cold",
    "cold_restart",
    "s1",
    "warm",
    "hybrid",
    "reflex",
    "brake",
    "field",
    "dwa",
    "mode",
    "mean16",
    "field_gate",
    "analytic_progress_gate",
    "s1_gate",
    "progress_gate",
    "reflex_gate",
    "random_gate",
    "mode_gate",
    "mean_gate",
    "step1_gate",
    "step2_gate",
    "coin_gate",
    *VFG_POLICIES,
)
LEARNED_SCREENS = (
    "s1_gate",
    "progress_gate",
    "mode_gate",
    "mean_gate",
    "step1_gate",
    "step2_gate",
    "coin_gate",
)
IDENTIFIERS = ("stale", "true", "mean", "quantile", "prior", "probe")


@dataclass(frozen=True)
class Trial:
    course: str
    split: str
    seed: int
    policy: str
    sensor: str
    samples: int = 64
    iterations: int = 2
    drift: str = "none"
    estimator: str = "stale"
    noise: float = 0.012
    guard: str = "none"
    delay: int = 0
    forward: bool = False
    mask: str = "none"
    planner_seed: int | None = None
    sweep: int | None = None
    padding: float | None = None


@lru_cache(maxsize=3)
def _load(path):
    return DCSVFFlowPolicy.load(path)


@lru_cache(maxsize=3)
def _load_unified(path):
    return UnifiedDCSVFPolicy.load(path)


def shifted_model(m, drift, t):
    if drift == "none" or (drift == "step" and t < 1.0):
        return m
    if drift in ("load", "step"):
        return replace(
            m,
            acceleration=0.8 * m.acceleration,
            braking=0.6 * m.braking,
            angular_acceleration=0.75 * m.angular_acceleration,
            linear_lag=1.45 * m.linear_lag,
            angular_lag=1.3 * m.angular_lag,
        )
    if drift == "light":
        return replace(
            m,
            braking=1.3 * m.braking,
            linear_lag=0.68 * m.linear_lag,
            angular_acceleration=1.25 * m.angular_acceleration,
        )
    raise ValueError(drift)


class Planner:
    """Compare pure flow, pure MPPI, forced learned proposals and adaptive routing."""

    def __init__(self, trial, ckpt):
        self.trial = trial
        self.prev_seq = None
        seed = trial.seed if trial.planner_seed is None else trial.planner_seed
        cfg = ScaleFreeMPPIConfig(
            horizon=8, n_samples=trial.samples, n_iters=trial.iterations
        )
        if trial.policy in (
            "s1",
            "warm",
            "hybrid",
            "mode",
            "mean16",
            *LEARNED_SCREENS,
        ):
            self.ctrl = FlowMPPIController(
                _load(ckpt),
                mppi_config=cfg,
                seed=seed,
                use_system2=trial.policy != "s1",
            )
        elif trial.policy == "dwa":
            self.ctrl = PhysicalDWA(fixed_reference=False)
        elif trial.policy in VFG_POLICIES:
            pol_u = (
                None
                if trial.policy in ("analytic_guided", "cold_guided")
                else _load_unified(ckpt)
            )
            self.vfg = UnifiedScaleFreeController(
                pol_u,
                mppi_config=cfg,
                seed=seed,
                use_guidance=trial.policy != "vfg_no_guide",
                use_warm_start=trial.policy not in ("analytic_guided", "cold_guided"),
                use_dyn_screen=True,
                use_vor_gate=trial.policy == "vfg_full",
                use_learned_frontier=trial.policy == "vfg_full",
                enable_goal_lead=True,
            )
            self.ctrl = None
        if trial.policy in ("random_gate", "coin_gate"):
            self.random_control = np.random.default_rng(seed + 9001)
        if trial.policy in ("cold", "cold_restart") or trial.policy.endswith("_gate"):
            self.fallback = ScaleFreeModalMPPI(cfg, seed=seed)

    def act(self, inner, nav, model):
        vmin = inner.min_linear_command
        if self.trial.policy == "reflex":
            # Geometric goal follower. A deliberately simple negative control for
            # straight crossings where the yield layer alone may solve the task.
            yaw = np.arctan2(nav.goal[1], nav.goal[0])
            return np.array(
                [max(0.0, np.cos(yaw)), np.clip(2 * yaw / model.turn, -1.0, 1.0)]
            ), False
        if self.trial.policy == "brake":
            # Counterfactual maximum braking, no steering. This is not a navigation policy.
            return np.array(
                [vmin if nav.velocity[0] > model.braking * inner.dt else 0.0, 0.0]
            ), False
        if self.trial.policy == "dwa":
            return self.ctrl.act(
                inner.drive.parameters,
                inner.footprint_width,
                nav,
                min_linear_command=vmin,
                prev_u=inner.previous,
            ), False
        if self.trial.policy in ("cold", "cold_restart"):
            if self.trial.policy == "cold_restart":
                self.prev_seq = None
            return self._plan(inner, nav, model)
        if self.trial.policy in VFG_POLICIES:
            obs = network_input(
                nav,
                model,
                inner.footprint,
                inner.footprint_width,
                inner.dt,
                inner.previous,
                vmin,
            )
            if self.trial.policy == "vfg_s1_only":
                chunk, _ = self.vfg.policy.propose_chunk(
                    obs["field"],
                    obs["aux"],
                    obs_polar=obs.get("polar"),
                    min_linear_command=vmin,
                )
                return chunk[0], False
            return self.vfg.act(
                obs,
                model,
                inner.footprint,
                nav,
                aspect=inner.footprint_width,
                min_linear_command=vmin,
                prev_u=inner.previous,
                dt_star=inner.dt,
                force_s2=self.trial.policy == "cold_guided",
            )
        obs = network_input(
            nav,
            model,
            inner.footprint,
            inner.footprint_width,
            inner.dt,
            inner.previous,
            vmin,
        )
        if self.trial.policy == "reflex_gate":
            yaw = np.arctan2(nav.goal[1], nav.goal[0])
            u = np.array(
                [max(0.0, np.cos(yaw)), np.clip(2 * yaw / model.turn, -1.0, 1.0)]
            )
            return self._screen(inner, nav, model, obs["field"], u)
        if self.trial.policy == "random_gate":
            u = self.random_control.uniform([0.0, -1.0], [1.0, 1.0])
            return self._screen(inner, nav, model, obs["field"], u)
        if self.trial.policy in ("field", "field_gate", "analytic_progress_gate"):
            u = field_action(obs["field"], model.turn, nav, inner.previous, vmin)
            return self._screen(inner, nav, model, obs["field"], u)
        # A representation ablation must not disable the independent screen.
        screen_field = obs["field"]
        obs = inputs(obs, self.trial.mask, self.ctrl.policy)
        if self.trial.policy in ("mode", "mean16", *LEARNED_SCREENS):
            # 'mode' is a zero-latent diagnostic, not a density maximizer.
            chunks = self.ctrl.policy.sample_chunks(
                obs.get("scan", obs["field"]),
                obs["aux"],
                obs_polar=obs["polar"],
                min_linear_command=vmin,
                n_ode_steps={"step1_gate": 1, "step2_gate": 2}.get(
                    self.trial.policy, 4
                ),
                deterministic=self.trial.policy in ("mode", "mode_gate"),
                n_samples=16 if self.trial.policy in ("mean16", "mean_gate") else 1,
                generator=self.ctrl._gen,
            )
            return self._screen(
                inner, nav, model, screen_field, chunks[:, 0].mean(axis=0)
            )
        return self.ctrl.act(
            obs,
            model,
            inner.footprint,
            nav,
            min_linear_command=vmin,
            prev_u=inner.previous,
            dt_star=inner.dt,
            force_s2=self.trial.policy == "warm",
        )

    def _screen(self, inner, nav, model, channels, u):
        if self.trial.policy.endswith("_gate"):
            need_planner = (
                self.random_control.random() < 0.45
                if self.trial.policy == "coin_gate"
                else not accepts(channels, u, nav)
            )
            if not need_planner and self.trial.policy.endswith("progress_gate"):
                need_planner = not makes_progress(
                    channels, u, min_v=inner.min_linear_command
                )
            if need_planner:
                return self._plan(inner, nav, model)
            self.prev_seq = None
        return u, False

    def _plan(self, inner, nav, model):
        vmin = inner.min_linear_command
        kwargs = dict(min_linear_command=vmin, dt_sim_star=inner.dt)
        plan = self.fallback.solve(
            model,
            inner.footprint,
            nav,
            prev_u=inner.previous,
            warm_start=self.prev_seq,
            **kwargs,
        )
        self.prev_seq = np.vstack((plan["sequence"][1:], plan["sequence"][-1]))
        u, _, _ = self.fallback.certify_action_with_brake(
            model,
            inner.footprint,
            nav,
            plan["action"],
            extra_candidates=plan["candidate_actions"],
            **kwargs,
        )
        return u, True


def excite(estimator, plant, dt, noise, seed):
    """Synthetic pre-run calibration on the current actuator in isolation.

    Only measured speed pairs and the command log reach the estimator.
    The 24 calibration holds are separate from the navigation episode.
    """
    rng = np.random.default_rng(seed)
    state = np.zeros(5)
    before = state[3:] + rng.normal(0.0, noise, 2)
    for cmd in (
        (1.0, 0.75),
        (0.2, -0.45),
        (0.8, 0.0),
        (0.0, 0.6),
        (0.65, -0.7),
        (0.42, 0.0),
    ):
        for _ in range(4):
            state = plant.step(state, cmd, dt)
            after = state[3:] + rng.normal(0.0, noise, 2)
            estimator.update(before, cmd, after, dt)
            before = after


def run_trial(
    env,
    trial,
    ckpt,
    *,
    capability=None,
    observer=None,
    supervision=None,
    step_times=None,
):
    input_delay = getattr(trial, "input_delay", None)
    delay_options = {} if input_delay is None else {"command_delay_steps": input_delay}
    _, meta = env.reset(
        seed=trial.seed,
        options={
            "course": trial.course,
            "capability": capability,
            "split": trial.split,
            "min_linear_command": 0.0 if trial.forward else -1.0,
            **delay_options,
        },
    )
    inner = env._episode
    layout = sha256(env._world.read_bytes())
    layout.update(np.asarray(inner.robot.state, dtype="<f8").tobytes())
    layout.update(np.asarray(inner.drive.velocity, dtype="<f8").tobytes())
    nominal = inner.drive.model
    compensation = None
    if input_delay is not None:
        if trial.guard != "none":
            raise ValueError("Do not combine projected observations and guards")
        compensation = Compensation(trial.estimator, nominal)
        if trial.estimator == "probe_delay":
            calibration(
                compensation.bank,
                shifted_model(nominal, trial.drift, 0.0),
                input_delay,
                inner.dt,
                trial.noise,
                trial.seed,
            )
    planner = Planner(trial, ckpt)
    estimator = BayesianDriveID(nominal, obs_sigma_v=0.023, obs_sigma_w=0.026)
    prior = estimator.estimate_safe()
    rng = np.random.default_rng(trial.seed + 5000000)
    speed = inner.drive.velocity + rng.normal(0.0, trial.noise, 2)
    latencies, errors, visible_at, first_u = [], [], None, None
    s2 = interventions = 0
    gap = float("inf")
    impact = None
    path_length = 0.0
    reverse_steps = 0
    action_change = 0.0
    sensor = TrackSensor(trial.sensor, trial.delay, trial.seed)
    sweep = None
    if trial.sweep:
        from .clearance import SweepLog

        sweep = SweepLog(inner, trial.sweep)
    no_packet = 0
    traffic = None
    if getattr(trial, "profile", None):
        traffic = Traffic(inner, trial.profile, trial.seed)
        inner.obstacle_commands = traffic
    if trial.estimator == "probe":
        excite(
            estimator,
            shifted_model(nominal, trial.drift, 0.0),
            inner.dt,
            trial.noise,
            trial.seed + 6_000_000,
        )
    while True:
        now = inner.dt * inner._steps
        true = shifted_model(nominal, trial.drift, now)
        inner.drive.model = true
        raw = inner.navigation_observation()
        if visible_at is None and np.any(
            np.linalg.norm(raw.obstacle_velocity, axis=1) > 0.05
        ):
            visible_at = now
        nav = sensor.observe(inner, raw)
        if trial.padding is not None:
            # Controller input only. Never change the true geometry or evaluator.
            nav = replace(nav, safety_clearance=nav.safety_clearance + trial.padding)
        if traffic is not None:
            no_packet += int(sensor.received is None)
        start = perf_counter()
        if compensation is not None:
            reference = {}
            if trial.estimator in ("known_delay", "oracle_delay"):
                reference["known_delay"] = input_delay
            if trial.estimator == "oracle_delay":
                reference["known_plant"] = true
            model, nav = compensation.decide(nav, inner.dt, **reference)
        elif trial.estimator == "true":
            model = true
        elif trial.estimator == "prior":
            model = prior
        elif trial.estimator in ("mean", "probe"):
            model = estimator.estimate_mean()
        elif trial.estimator == "quantile":
            model = estimator.estimate_safe()
        else:
            model = nominal
        action, used = planner.act(inner, nav, model)
        proposed = action
        if trial.guard in GUARDS:
            action, intervened = traffic_guard(
                trial.guard,
                action,
                nav,
                model,
                inner.footprint_width,
                inner.dt,
                inner.min_linear_command,
                sensor,
                trial.risk_q,
            )
            interventions += int(intervened)
        elif trial.guard == "startup_cap":
            # Diagnostic control for scripted crossings. Apply after planning,
            # using only the time since reset, never the mover's state.
            if now < 1.0 and action[0] > 0.30:
                action = action.copy()
                action[0] = 0.30
                interventions += 1
        elif trial.guard != "none":
            from .risk import guard_action

            action, intervened = guard_action(
                trial.guard,
                action,
                nav,
                model,
                inner.footprint_width,
                inner.dt,
                inner.min_linear_command,
            )
            interventions += int(intervened)
        elapsed = perf_counter() - start
        if supervision is not None:
            sample = network_input(
                nav,
                model,
                inner.footprint,
                inner.footprint_width,
                inner.dt,
                inner.previous,
                inner.min_linear_command,
            )
            supervision.append((sample, action.copy()))
        if observer is not None:
            observer(inner, sensor, proposed, action, used)
        if first_u is None:
            first_u = float(action[0])
        s2 += int(used)
        action_change += float(np.linalg.norm(action - inner.previous))
        errors.append(
            [
                abs(model.braking / true.braking - 1.0),
                abs(model.linear_lag / true.linear_lag - 1.0),
            ]
        )
        old_xy = inner.robot.state.ravel()[:2].copy()
        _, _, term, trunc, info = env.step(action)
        if sweep is not None:
            sweep.record(inner)
        if traffic is not None:
            traffic.verify(inner)
        path_length += (
            np.linalg.norm(inner.robot.state.ravel()[:2] - old_xy)
            / inner.drive.parameters.length
        )
        reverse_steps += int(inner.drive.velocity[0] < -0.02)
        # Evaluation geometry is never used in the controller.
        for obstacle in inner.simulator.obstacle_list:
            if info["collision"] and inner.robot.geometry.intersects(obstacle.geometry):
                impact = "static" if obstacle.static else "moving"
            gap = min(
                gap,
                inner.robot.geometry.distance(obstacle.geometry)
                / inner.drive.parameters.length,
            )
        if compensation is not None:
            next_speed = inner.drive.velocity + rng.normal(0.0, trial.noise, 2)
            start = perf_counter()
            compensation.update(speed, inner.previous, next_speed, inner.dt)
            elapsed += perf_counter() - start
            speed = next_speed
        elif trial.estimator in ("mean", "quantile", "probe"):
            next_speed = inner.drive.velocity + rng.normal(0.0, trial.noise, 2)
            start = perf_counter()
            estimator.update(speed, inner.previous, next_speed, inner.dt)
            elapsed += perf_counter() - start
            speed = next_speed
        latencies.append(elapsed * 1000)
        if step_times is not None:
            step_times.append((elapsed * 1000, int(used)))
        if term or trunc:
            break
    n = inner._steps
    err = np.asarray(errors)
    extra = {}
    if compensation is not None:
        extra.update(compensation.scores(input_delay))
    if sweep is not None:
        extra.update(sweep.finish(gap))
    if traffic is not None:
        extra.update(
            traffic_hash=traffic.digest,
            traffic_score=traffic.score,
            no_packet=no_packet,
        )
    return dict(
        **vars(trial),
        **extra,
        scene_hash=layout.hexdigest(),
        path_length_L=float(path_length),
        impact=impact,
        reverse_steps=reverse_steps,
        outcome="success"
        if info["is_success"]
        else ("collision" if info["collision"] else "timeout"),
        steps=n,
        time_star=n * inner.dt,
        dt=inner.dt,
        min_gap_L=gap,
        s2_steps=s2,
        interventions=interventions,
        first_visible=visible_at,
        first_u=first_u,
        mean_du=action_change / n,
        p50_ms=float(np.median(latencies)),
        p95_ms=float(np.percentile(latencies, 95)),
        total_ms=sum(latencies),
        brake_mape=float(err[:, 0].mean()),
        lag_mape=float(err[:, 1].mean()),
        final_brake_error=float(err[-1, 0]),
        final_lag_error=float(err[-1, 1]),
        capability=meta["capability"],
    )


@lru_cache(maxsize=1)
def _env():
    # Avoid charging field computation to purely analytical controllers.
    return CapabilityEnv("lidar_vel")


def worker(job):
    trial, ckpt = job
    return run_trial(_env(), trial, ckpt)
