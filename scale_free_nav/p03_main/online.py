"""Simulation-only PPO. No field or policy output is used by the reward function."""

import multiprocessing as mp

import numpy as np
from examples.train_s1_rl_ppo import _dynamic_ttc_and_cpa

from .core import barn, inputs, synthetic, train_cap, train_check

TERMS = ("progress", "arrival", "collision", "margin", "ttc", "smooth", "time")


def reward_parts(
    u, previous, dt, safety, gap, progress, arrived, collision, breach, ttc, cpa
):
    dyn = ttc < 5
    return (
        float(1.2 * np.clip(progress, -1.5 * dt, 1.5 * dt)),
        (7.0 if breach else 12.0) if arrived else 0.0,
        -20.0 if collision else (-2.0 * dt if gap < safety else 0.0),
        -1.5 * dt * max(0.0, safety + (0.14 if dyn else 0.11) - gap),
        -0.90 * dt * (1 / max(ttc, 0.45) - 0.2 + cpa * max(0.25, float(u[0]) + 0.25))
        if dyn
        else 0.0,
        -0.04 * float((u - previous) @ (u - previous)),
        -0.05 * dt,
    )


class Rollout:
    def __init__(self, arm, seed, index):
        self.arm = arm
        self.worker = index
        self.seed = seed
        self.envs = {m: barn(m) for m in ("barn", "dyna")}
        self.episode = -1
        self.resets = []

    def reset(self):
        self.episode += 1
        rng = np.random.default_rng([self.seed, self.worker, self.episode, 741])
        # Distinct from the IR layouts (different simulator and seed range).
        seed = int(rng.integers(100_000_000, 999_999_999))
        domain = rng.random()
        self.mode = "barn" if domain < 0.35 else "dyna" if domain < 0.75 else "synth"
        if self.mode == "synth":
            self.world, cap = synthetic(seed)
            w = self.world
            self.drive, self.fp, self.aspect, self.mv, self.dt, self.safety = (
                w.drive,
                w.fp,
                w.aspect,
                w.min_v,
                w.dt,
                w.safety,
            )
            self.dense = w.scan(96)
        else:
            cap = train_cap(seed)
            self.world = w = self.envs[self.mode]
            w.reset(seed=seed, options={"capability": cap})
            self.drive, self.fp, self.aspect, self.mv, self.dt, self.safety = (
                w._drive,
                w._fp,
                w._aspect,
                w._min_v,
                w._dt_star,
                w.safety_clearance,
            )
            self.dense = w._last_nav_dense
        train_check(cap)
        train_check(self.drive)
        assert cap.drive_parameters().dimensionless() == self.drive
        self.resets.append(
            {
                "worker": self.worker,
                "episode": self.episode,
                "seed": seed,
                "domain": self.mode,
                "course": getattr(w, "_mode", "synth"),
                "cap": vars(cap),
                "true": vars(self.drive),
                "dt": self.dt,
                "min_v": self.mv,
                "aspect": self.aspect,
                "vertices": self.fp._start.tolist(),
            }
        )
        self.previous = np.zeros(2)
        self.actions = []
        self.breach = False
        self.total = 0.0
        return self.observe()

    def observe(self):
        obs = self.world.scan(32) if self.mode == "synth" else self.dense
        return inputs(
            self.arm,
            self.drive,
            self.fp,
            obs,
            self.aspect,
            self.dt,
            self.previous,
            self.mv,
        )

    def step(self, action, restore=False):
        u = np.clip(action, [self.mv, -1.0], [1.0, 1.0])
        self.actions.append(u.tolist())
        ttc, cpa = _dynamic_ttc_and_cpa(self.dense)
        old = np.linalg.norm(self.dense.goal)
        w = self.world
        if self.mode == "synth":
            arr, col, gap = w.step(u)
            trunc = not arr and not col and w.steps >= w.max_steps
            self.dense = w.scan(96)
        else:
            _, _, _, trunc, info = w.step(u)
            arr, col, gap = info["is_success"], info["collision"], w.min_gap
            self.dense = w._last_nav_dense
        terms = reward_parts(
            u,
            self.previous,
            self.dt,
            self.safety,
            gap,
            old - np.linalg.norm(self.dense.goal),
            arr,
            col,
            self.breach,
            ttc,
            cpa,
        )
        self.previous = u
        self.breach |= gap < self.safety
        rew = sum(terms)
        self.total += rew
        if restore:
            assert not (arr or col or trunc)
            return
        final = self.observe() if trunc else None
        info = None
        if arr or col or trunc:
            info = (
                self.mode,
                int(arr),
                int(col),
                int(trunc),
                self.total,
                len(self.actions),
            )
            nxt = self.reset()
        else:
            nxt = self.observe()
        return nxt, rew, info, final, terms, u

    def snapshot(self):
        return (self.episode, self.actions)

    def restore(self, snap):
        episode, actions = snap
        self.episode = episode - 1
        self.reset()
        self.resets.clear()
        for u in actions:
            self.step(u, restore=True)
        return self.observe()


def worker(pipe, arm, seed, i):
    env = Rollout(arm, seed, i)
    while True:
        try:
            op, data = pipe.recv()
        except EOFError:
            return
        if op == "close":
            return
        if op == "start":
            pipe.send(env.reset() if data is None else env.restore(data))
        elif op == "step":
            pipe.send(env.step(data))
        elif op == "snapshot":
            pipe.send((env.snapshot(), env.resets))
            env.resets.clear()


def stack(rows):
    m, f, a = zip(*rows)
    return np.stack(m), None if f[0] is None else np.stack(f), np.stack(a)


class Workers:
    """Fork after native compile and before creating any CUDA context."""

    def __init__(self, arm, seed, n):
        ctx = mp.get_context("fork")
        self.pipes = []
        self.procs = []
        for i in range(n):
            main, other = ctx.Pipe()
            p = ctx.Process(target=worker, args=(other, arm, seed, i), daemon=True)
            p.start()
            other.close()
            self.pipes.append(main)
            self.procs.append(p)

    def call(self, kind, data=None):
        for i, c in enumerate(self.pipes):
            c.send((kind, None if data is None else data[i]))
        return [c.recv() for c in self.pipes]

    def close(self):
        for c in self.pipes:
            try:
                c.send(("close", None))
            except (BrokenPipeError, ConnectionResetError):
                pass
        for p in self.procs:
            p.join(5)
