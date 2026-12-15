"""Ablate future-derived hold bounds on v4 validation worlds, without changing scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from examples.run_case_barn import _check_barn_root, run_single_world
from scale_free_nav import DEFAULT_CHECKPOINT, native
from scale_free_nav._paths import resolve_barn_root
from scale_free_nav.envs.barn_env import _DYNA_VAL_WORLDS
from scale_free_nav.study.ledger import ordered_log


def worker(job):
    case, root, ckpt, transfer = job
    kind = {
        "s1_dense": "s1_dense",
        "progress_gate": "progress_gate",
        "analytic_progress_gate": "analytic_progress_gate",
        "field_dense": "field_dense",
        "cold": "cold_mppi",
        "s1_gate": "s1_gate",
        "field_gate": "field_gate",
        "vfg_full": "vfg_full",
        "vfg_analytic": "vfg_analytic",
        "vfg_no_guide": "vfg_no_guide",
        "vfg_s1_only": "vfg_s1_only",
        "analytic_guided": "analytic_guided",
        "cold_guided": "cold_guided",
    }.get(case["policy"], "flow")
    result = run_single_world(
        (
            "dynabarn",
            case["world"],
            kind,
            ckpt,
            64,
            case["policy"] != "s1",
            root,
            case["seed"],
            12,
        ),
        motion_input=case["sensor"],
        transfer=transfer,
    )
    return {**case, **result}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--barn-root", default=None)
    p.add_argument(
        "--worlds",
        nargs="+",
        type=int,
        choices=_DYNA_VAL_WORLDS,
        default=_DYNA_VAL_WORLDS,
    )
    p.add_argument(
        "--policies",
        nargs="+",
        choices=(
            "cold",
            "s1",
            "hybrid",
            "s1_gate",
            "field_gate",
            "s1_dense",
            "field_dense",
            "progress_gate",
            "analytic_progress_gate",
            "vfg_full",
            "vfg_analytic",
            "vfg_no_guide",
            "vfg_s1_only",
            "analytic_guided",
            "cold_guided",
        ),
        default=["hybrid"],
    )
    p.add_argument(
        "--sensors",
        nargs="+",
        choices=("positions", "velocity", "oracle"),
        default=["velocity"],
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--start", type=int, default=850000)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--backend",
        choices=native.BACKENDS,
        default=None,
        help="Optional geometry and rollout acceleration, default reference",
    )
    p.add_argument(
        "--transfer",
        action="store_true",
        help="Use a common 0.075L planning clearance floor",
    )
    a = p.parse_args()
    transfer = a.transfer
    if not transfer:
        vars(a).pop("transfer")
    native.configure(a.backend or "reference")
    resume = vars(a).pop("resume")
    if min(a.n, a.workers) < 1:
        p.error("Use positive counts")
    torch.set_num_threads(1)
    resolved = resolve_barn_root(a.barn_root)
    if resolved is None:
        p.error("Set --barn-root or BARN_ROOT to the official world files")
    root = _check_barn_root(resolved, "dynabarn")
    cases = [
        dict(world=w, seed=i, policy=k, sensor=s)
        for i, w, k, s in product(
            range(a.start, a.start + a.n), a.worlds, a.policies, a.sensors
        )
    ]
    meta = dict(
        **vars(a),
        count=len(cases),
        horizon=12,
        samples=64,
        sha256=sha256(a.ckpt.read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    with ordered_log(a.out, meta, cases, resume) as (offset, append):
        with ProcessPoolExecutor(
            a.workers,
            initializer=native.configure,
            initargs=(a.backend or "reference",),
        ) as pool:
            for n, r in enumerate(
                pool.map(
                    worker,
                    [(c, str(root), str(a.ckpt), transfer) for c in cases[offset:]],
                ),
                offset + 1,
            ):
                append(r)
                if n % 10 == 0 or n == len(cases):
                    print(f"{n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
