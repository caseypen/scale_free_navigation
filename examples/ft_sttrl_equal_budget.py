"""Equal-budget fast fine-tuning baseline for Zhou's original STTRL-DVO (3M pretrained).

Fine-tunes Zhou's original covering-circle `STTRL-DVO` (`PPO_1` 3M-step dynamic+goal
checkpoint) on a target MagRobotNavGym stress regime for the EXACT same ultra-low
step budgets (e.g. 5k, 15k, 30k steps) used by our DCSVF Meta-Prior, recording exact
adaptation collisions, successes, and wall-clock time.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

import gymnasium as gym
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
ZHOU_REPO = Path.home() / "MagRobotNavGym"
for p in (str(REPO_ROOT), str(ZHOU_REPO)):
    if p not in sys.path:
        sys.path.append(p)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from scale_free_nav._paths import MAG_CONFIG_BASE, ensure_simulators_on_path
from scale_free_nav.envs.magrobot_env import make_magrobot_stress_env

ensure_simulators_on_path()

from mag_robot_nav.envs.utils import load_config  # noqa: E402
from scripts.train import CustomActorCriticPolicy, PassThroughExtractor  # noqa: E402


ZHOU_PPO1_CKPT = (
    ZHOU_REPO / "archive" / "experiments" / "checkpoint" / "STTRL_DVO" / "PPO_1" / "ppo_multi_3000000_steps.zip"
)
STTRL_BUDGET_STEPS = 3_014_656

REGIMES: dict[str, list[dict]] = {
    "large_dyn": [dict(is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False)],
    "scale_9.75mm": [dict(is_static=True, obstacle_num=10, robot_scale=1.625, delay=0.0, env_type="circle", dynamic_goal=False)],
    "delay02_dyn": [dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False)],
    "dynamic_goal": [dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True)],
    "vessel_maze": [
        dict(is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel", dynamic_goal=False),
        dict(is_static=True, obstacle_num=0, robot_scale=1.0, delay=0.0, env_type="maze", dynamic_goal=False),
    ],
    "dynamic_suite": [
        dict(is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False),
    ],
    "all_9_stress": [
        dict(is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="circle", dynamic_goal=True),
        dict(is_static=False, obstacle_num=10, robot_scale=1.0, delay=0.2, env_type="circle", dynamic_goal=False),
        dict(is_static=False, obstacle_num=10, robot_scale=1.5, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=True, obstacle_num=10, robot_scale=1.625, delay=0.0, env_type="circle", dynamic_goal=False),
        dict(is_static=True, obstacle_num=10, robot_scale=1.0, delay=0.0, env_type="square", dynamic_goal=False),
        dict(is_static=True, obstacle_num=6, robot_scale=1.0, delay=0.0, env_type="vessel", dynamic_goal=False),
        dict(is_static=True, obstacle_num=0, robot_scale=1.0, delay=0.0, env_type="maze", dynamic_goal=False),
    ],
}


class _SeededMagEnv(gym.Wrapper):
    def __init__(self, spec: dict, seed_start: int):
        env = make_magrobot_stress_env(**spec)
        super().__init__(env)
        self._spec = spec
        self._seed_cur = seed_start

    def reset(self, *, seed=None, options=None):
        s = self._seed_cur if seed is None else int(seed)
        self._seed_cur += 1
        np.random.seed(s)
        random.seed(s)
        return self.env.reset(
            seed=s,
            obstacle_num=self.env.obstacle_num,
            dynamic_goal=self.env.dynamic_goal,
        )


class _BudgetAuditCallback(BaseCallback):
    def __init__(self, milestones: list[int], out_dir: Path, t0: float):
        super().__init__()
        self.milestones = sorted(milestones)
        self.next_idx = 0
        self.out_dir = out_dir
        self.t0 = t0
        self.episodes = 0
        self.successes = 0
        self.collisions = 0
        self.timeouts = 0
        self.runs = {}

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None:
            for d, info in zip(dones, infos):
                if d:
                    self.episodes += 1
                    if info.get("is_success", False):
                        self.successes += 1
                    elif info.get("TimeLimit.truncated", False):
                        self.timeouts += 1
                    else:
                        self.collisions += 1
        while self.next_idx < len(self.milestones) and self.num_timesteps >= self.milestones[self.next_idx]:
            m = self.milestones[self.next_idx]
            self.next_idx += 1
            tag = f"{m // 1000}k"
            ck = self.out_dir / f"sttrl_ft_{tag}.zip"
            self.model.save(str(ck))
            wall = perf_counter() - self.t0
            self.runs[tag] = dict(
                ckpt=str(ck),
                env_steps=int(self.num_timesteps),
                env_episodes=int(self.episodes),
                pct_of_sttrl_3M=round(100.0 * self.num_timesteps / STTRL_BUDGET_STEPS, 4),
                adapt_successes=int(self.successes),
                adapt_collisions=int(self.collisions),
                adapt_timeouts=int(self.timeouts),
                total_wall_s=round(wall, 2),
            )
            print(
                f"[STTRL-FT {tag}] steps={self.num_timesteps:,} eps={self.episodes} "
                f"SR={self.successes}/{self.episodes} CR={self.collisions}/{self.episodes} wall={wall:.1f}s",
                flush=True,
            )
        return True


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    p = argparse.ArgumentParser(description="Equal-budget PPO fine-tuning of Zhou's STTRL-DVO")
    p.add_argument("--regime", choices=list(REGIMES.keys()), required=True)
    p.add_argument("--ckpt", type=Path, default=ZHOU_PPO1_CKPT)
    p.add_argument("--step-budgets", type=int, nargs="+", default=[5000, 15000, 30000])
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=512, help="Rollout steps per env per PPO update (8*512=4096)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--train-seed-start", type=int, default=55000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    specs = REGIMES[args.regime]
    vec_env = DummyVecEnv(
        [
            (lambda spec=specs[i % len(specs)], s0=args.train_seed_start + i * 1000: _SeededMagEnv(spec, s0))
            for i in range(args.n_envs)
        ]
    )
    base_cfg = load_config(str(MAG_CONFIG_BASE))
    t0 = perf_counter()
    model = PPO.load(
        str(args.ckpt),
        env=vec_env,
        device=args.device,
        custom_objects={
            "policy_class": CustomActorCriticPolicy,
            "features_extractor_class": PassThroughExtractor,
            "policy_kwargs": {"config": base_cfg},
            "learning_rate": args.lr,
            "n_steps": args.n_steps,
            "tensorboard_log": None,
        },
    )
    model.tensorboard_log = None
    cb = _BudgetAuditCallback(args.step_budgets, args.out, t0)
    model.learn(total_timesteps=max(args.step_budgets), callback=cb, reset_num_timesteps=True)
    vec_env.close()

    cost_log = dict(
        mode="sttrl_ft",
        regime=args.regime,
        init_ckpt=str(args.ckpt),
        lr=args.lr,
        n_envs=args.n_envs,
        runs=cb.runs,
    )
    (args.out / "cost_log.json").write_text(json.dumps(cost_log, indent=2) + "\n")
    print(f"Saved STTRL-FT cost log -> {args.out / 'cost_log.json'}", flush=True)


if __name__ == "__main__":
    main()
