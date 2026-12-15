"""Reproducible parameter identification, excitation and stopping-distance study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from scale_free_nav import DimensionlessDrive
from scale_free_nav.online_id import (
    BayesianDriveID,
    DelayAwareDriveID,
    stopping_distance,
)
from scale_free_nav.study.ledger import ordered_log


def test_profile(seed, profile, delay, noise):
    rng = np.random.default_rng(seed)
    dt = rng.uniform(0.08, 0.21)
    nominal = DimensionlessDrive(1.4, 1.55, 1.4, 3.0, 0.26, 0.18)

    def sample():
        return replace(
            nominal,
            acceleration=nominal.acceleration * rng.uniform(0.72, 1.29),
            braking=nominal.braking * rng.uniform(0.53, 1.32),
            angular_acceleration=nominal.angular_acceleration * rng.uniform(0.68, 1.31),
            linear_lag=nominal.linear_lag * rng.uniform(0.65, 1.6),
            angular_lag=nominal.angular_lag * rng.uniform(0.65, 1.6),
        )

    true = sample()
    sigma = max(0.012, noise * 1.5)
    blind = BayesianDriveID(nominal, obs_sigma_v=sigma, obs_sigma_w=sigma)
    bank = DelayAwareDriveID(nominal, obs_sigma_v=sigma, obs_sigma_w=sigma)
    state = np.array([0.0, 0.0, 0.0, 0.65, 0.0])
    measured = state[3:] + rng.normal(0, noise, 2)
    pending = [state[3:].copy() for _ in range(delay)]
    schedule = [
        (1.0, 0.75),
        (0.2, -0.45),
        (0.8, 0.0),
        (0.0, 0.6),
        (0.65, -0.7),
        (0.42, 0.0),
    ]
    estimates = {}
    for k in range(96):
        if k == 48 and profile == "change":
            true = replace(
                true,
                braking=nominal.braking * 0.56,
                linear_lag=nominal.linear_lag * 1.55,
            )
        command = np.array(
            (0.65, 0.0) if profile == "steady" else schedule[(k // 4) % len(schedule)]
        )
        pending.append(command)
        state = true.step(state, pending.pop(0), dt)
        after = state[3:] + rng.normal(0, noise, 2)
        blind.update(measured, command, after, dt)
        bank.update(measured, command, after, dt)
        measured = after
        if k not in (11, 47, 59, 95):
            continue
        d = stopping_distance(true, 0.85, delay * dt)
        predictions = {}
        for key, m, ticks in (
            ("nominal", nominal, 0),
            ("fixed_id", blind.estimate_mean(), 0),
            ("joint", bank.selected.estimate_mean(), bank.delay_steps),
            ("cautious", bank.selected.estimate_safe(), bank.delay_steps),
        ):
            pred = stopping_distance(m, 0.85, ticks * dt)
            predictions[key] = dict(
                brake_error=abs(m.braking / true.braking - 1.0),
                lag_error=abs(m.linear_lag / true.linear_lag - 1.0),
                distance_error=pred - d,
                distance_error_abs=abs(pred - d),
            )
        estimates[str(k + 1)] = dict(
            delay_est=bank.delay_steps,
            confidence=float(bank.probabilities.max()),
            true_distance=d,
            methods=predictions,
        )
    return dict(
        seed=seed, profile=profile, delay=delay, noise=noise, dt=dt, estimates=estimates
    )


def worker(case):
    return test_profile(**case)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--start", type=int, default=835000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    resume = vars(a).pop("resume")
    cases = [
        dict(seed=i, profile=p, delay=d, noise=n)
        for i, p, d, n in product(
            range(a.start, a.start + a.n),
            ("steady", "pulse", "change"),
            (0, 1, 2),
            (0.012, 0.035),
        )
    ]
    with ordered_log(a.out, dict(**vars(a), count=len(cases)), cases, resume) as (
        offset,
        append,
    ):
        with ProcessPoolExecutor(a.workers) as pool:
            for n, row in enumerate(pool.map(worker, cases[offset:]), offset + 1):
                append(row)
                if n % 256 == 0 or n == len(cases):
                    print(f"{n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
