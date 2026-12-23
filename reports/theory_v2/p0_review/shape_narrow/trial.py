"""Locked paired narrow-passage dual-system & pure-S1 rollouts.

One immutable compressed JSON record per (seed, map_key), containing every unique
controller rollout (`T_dual`, `F_dual`, optional `L_dual`, `B_dual`, `R_dual`,
`T_s1`, `F_s1`, optional `L_s1`), full step-by-step Option-A Tier-2 audit counters,
and exact 256-substep Shapely swept clearance scores on each real body.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import warnings

import numpy as np
import shapely
import torch

from examples.collect_sr_data import _SyntheticMovingWorld
from examples.study_theory_v2_p3_unified import v2_mppi_cfg
from scale_free_nav import native, viability_field
from scale_free_nav.p03_main.core import ROOT, SEEDS, checksum, init, inputs
from scale_free_nav.p03_main.evaluate import model_file, policy
from scale_free_nav.study.clearance import minimum_distance, speed_bound
from scale_free_nav.study.field_policy import verify_candidate_tier2
from scale_free_nav.study.vor_network import UnifiedScaleFreeController

from design import (
    BEAMS_DENSE,
    BEAMS_NET,
    BODIES,
    CLEAR,
    DRIVE,
    DT,
    FOOT,
    GOAL_RADIUS,
    HALF_BOX,
    HOME,
    LIMIT,
    LOCK,
    OUT,
    PARAM,
    RANGE,
    SUB,
    WIDTH,
    canonical,
    digest,
    layouts,
    preflight,
    read_json,
    save_json,
)

FILES = ("design.py", "trial.py", "analyze.py", "PROTOCOL.md", "run.sh")


class _CAdapter:
    vor_head = None

    def __init__(self, net):
        self.net = net

    def propose_chunk(self, obs_spatial, aux, obs_polar=None, *, min_linear_command=-1.0):
        return self.net.propose_chunk(obs_spatial, aux, min_linear_command=min_linear_command)


class ExactBodyScorer:
    """Independent full-truth 256-substep Shapely swept clearance scorer."""

    def __init__(self, scene: dict, body_key: str):
        self.p = np.array(BODIES[body_key].exterior.coords[:-1], dtype=float)
        self.d = np.asarray(scene["disks"], dtype=float)
        vmax = float(np.linalg.norm(self.d[:, 3:], axis=1).max()) if len(self.d) else 0.0
        self.change = DT * speed_bound(DRIVE, DT, FOOT[body_key].circumradius, vmax)

    def distance(self, poses: np.ndarray, times: np.ndarray) -> np.ndarray:
        a = poses[:, 2:3]
        c, s = np.cos(a), np.sin(a)
        x, y = self.p.T
        corners = np.stack((x * c - y * s, x * s + y * c), axis=-1) + poses[:, None, :2]
        wall = HALF_BOX - np.abs(corners).max(axis=(1, 2))
        centers = self.d[:, :2] + times[:, None, None] * self.d[:, 3:]
        polys = shapely.polygons(corners)
        # Vectorized per-pose distance to moving disks
        out = np.empty(len(poses), dtype=float)
        for i in range(len(poses)):
            dist = shapely.distance(polys[i], shapely.points(centers[i]))
            out[i] = max(0.0, min(float(wall[i]), float((dist - self.d[:, 2]).min())))
        return out

    def contact(self, i: int, st: np.ndarray, u: np.ndarray, nxt: np.ndarray) -> bool:
        b = self.distance(np.array([st, nxt]), DT * np.array([i, i + 1]))
        if b.min() > 0.5 * self.change + 1e-8:
            return False
        f = np.arange(1, SUB + 1) / SUB
        return bool((self.distance(DRIVE.step(st, u, f * DT), (i + f) * DT) == 0.0).any())

    def sweep(self, states: list[np.ndarray], cmds: list[np.ndarray]) -> dict:
        st_arr = np.asarray(states, dtype=float)
        u_arr = np.asarray(cmds, dtype=float)
        end = self.distance(st_arr, np.arange(len(st_arr)) * DT)

        def evaluate(i: int, f: np.ndarray) -> np.ndarray:
            return self.distance(DRIVE.step(st_arr[i], u_arr[i], f * DT), (i + f) * DT)

        lo, hi, count = minimum_distance(end, self.change, evaluate, SUB)
        return dict(lower=float(lo), upper=float(hi), samples=int(count))


def _scan(scene: dict, st: np.ndarray, t_now: float, beams: int):
    d = np.asarray(scene["disks"], dtype=float)
    obs_p = d[:, :2] + t_now * d[:, 3:]
    world = SimpleNamespace(
        state=st,
        goal=np.asarray(scene["goal"], dtype=float),
        obs_p=obs_p,
        obs_r=d[:, 2],
        obs_v=d[:, 3:],
        half_box=HALF_BOX,
        safety=CLEAR,
    )
    return _SyntheticMovingWorld.scan(world, beams, RANGE)


def _classify(gap: dict, collision: bool, reached: bool) -> str:
    if collision:
        return "collision"
    if gap["lower"] <= 0.0:
        return "unresolved"
    if not reached:
        return "timeout"
    return "strict" if gap["lower"] >= CLEAR else "low_margin"


def provenance() -> dict:
    wl = read_json(ROOT / "weight_lock.json")
    assert checksum(ROOT / "freeze.json") == wl["freeze"]
    sources = read_json(ROOT / "freeze.json")["sources"]
    assert len(sources) == 217 and all(checksum(Path(k)) == v for k, v in sources.items())
    weights = {str(s): checksum(model_file("C", s, 86)) for s in SEEDS}
    assert all(weights[str(s)] == wl["weights"][f"C{s}_86"] for s in SEEDS)
    code = {k: checksum(HOME / k) for k in FILES}
    return dict(
        freeze=wl["freeze"],
        weight_lock=checksum(ROOT / "weight_lock.json"),
        weights=weights,
        code=code,
    )


def freeze() -> None:
    m = dict(preflight(), provenance=provenance(), version="shape_narrow_20261223_01")
    if not LOCK.exists():
        assert not list((OUT / "raw").glob("*.gz"))
        save_json(LOCK, m, pretty=True)
    assert read_json(LOCK) == m
    print("lock", digest(m), flush=True)


def locked() -> dict:
    m = read_json(LOCK)
    assert m["provenance"] == provenance()
    assert m["maps"] == layouts()
    assert m["config"] == PARAM
    assert m["seeds"] == list(SEEDS)
    return m


def _record_path(seed: int, key: str) -> Path:
    return OUT / "raw" / f"C{seed}_{key}.json.gz"


def _checked(path: Path, expected_id: dict) -> dict:
    data = json.loads(gzip.decompress(path.read_bytes()))
    rec = data["record"]
    assert data["sha256"] == digest(rec) and rec["id"] == expected_id, path
    return rec


def _store(path: Path, rec: dict) -> None:
    data = dict(record=rec, sha256=digest(rec))
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_bytes(gzip.compress(canonical(data).encode(), compresslevel=4, mtime=0))
    tmp.replace(path)


@torch.inference_mode()
def rollout_condition(
    net,
    scene: dict,
    model_shape: str,
    eval_bodies: list[str],
    *,
    use_dual: bool,
    mppi_seed: int,
) -> dict:
    """Run one trajectory using `model_shape` as the controller's assumed footprint,
    evaluating true physical collision & swept clearance independently on each `body in eval_bodies`."""
    fp_m = FOOT[model_shape]
    w_m = WIDTH[model_shape]
    t2_kw = dict(PARAM["tier2_ctrl"])
    ctrl = None
    if use_dual:
        m_p = PARAM["mppi"]
        mcfg = replace(
            v2_mppi_cfg(
                0.0,
                DT,
                n_samples=m_p["n_samples"],
                n_iters=m_p["n_iters"],
                conformal=False,
                proj=m_p["proj"],
                proj_cbf_margin=m_p["proj_cbf_margin"],
            ),
            horizon=m_p["horizon"],
            clr_band=m_p["clr_band"],
            w_clr=m_p["w_clr"],
            w_prog=m_p["w_prog"],
        )
        ctrl = UnifiedScaleFreeController(
            _CAdapter(net),
            mppi_config=deepcopy(mcfg),
            seed=mppi_seed,
            use_guidance=False,
            use_warm_start=True,
            use_dyn_screen=True,
            use_vor_gate=False,
            use_learned_frontier=False,
            enable_goal_lead=False,
            gate_mode="tier1_tier2",
            field_kwargs=dict(t2_kw),
            use_s15_projection=True,
            s15_cbf_rate="hocbf",
            s15_dt_hold=0.80,
            s15_hocbf_scale=0.85,
            s15_cbf_margin=0.025,
            s15_verify_mode="full",
            use_occlusion_guard=False,
        )

    pending = {b: ExactBodyScorer(scene, b) for b in eval_bodies}
    states = [np.asarray(scene["initial"], dtype=float)]
    commands: list[np.ndarray] = []
    scores: dict[str, dict] = {}
    prev = np.zeros(2, dtype=float)
    goal = np.asarray(scene["goal"], dtype=float)

    step_ms: list[float] = []
    cert_mismatches = 0
    uncert_steps = 0
    veto_steps = 0
    zero_alt_uncert = 0
    s2_steps = 0
    s15_saves = 0

    for i in range(LIMIT):
        st = states[-1]
        t_now = i * DT
        nav32 = _scan(scene, st, t_now, BEAMS_NET)
        nav96 = _scan(scene, st, t_now, BEAMS_DENSE) if use_dual else None

        t0 = time.perf_counter()
        fld = viability_field(
            DRIVE,
            fp_m,
            nav32,
            min_linear_command=-1.0,
            **PARAM["field_net"],
        )
        _, _, aux = inputs("C", DRIVE, fp_m, nav32, w_m, DT, prev, -1.0)
        if use_dual:
            obs_d = {
                "field": fld.channels.astype(np.float32),
                "aux": aux,
                "backup_raw": fld.backup_clearance,
                "grid_obs_matched": False,
            }
            u, used_s2 = ctrl.act(
                obs_d,
                DRIVE,
                fp_m,
                nav96,
                aspect=w_m,
                min_linear_command=-1.0,
                prev_u=prev,
                dt_star=DT,
                obs_age_star=0.0,
            )
            step_ms.append((time.perf_counter() - t0) * 1e3)
            tr = ctrl.last_trace
            assert tr is not None and np.allclose(u, tr["u_final"], atol=1e-12)
            # Independent Tier-2 re-verification of executed command on assumed model footprint
            indep_ok, _, _ = verify_candidate_tier2(
                u, nav96, DRIVE, fp_m, min_linear_command=-1.0, obs_packet_age=0.0, **t2_kw
            )
            if bool(tr["final_cert_ok"]) and not bool(indep_ok):
                cert_mismatches += 1
            if not bool(tr["final_cert_ok"]):
                uncert_steps += 1
                z_ok, _, _ = verify_candidate_tier2(
                    np.zeros(2), nav96, DRIVE, fp_m, min_linear_command=-1.0, obs_packet_age=0.0, **t2_kw
                )
                if z_ok:
                    zero_alt_uncert += 1
            if bool(tr.get("veto_applied", False)):
                veto_steps += 1
            if used_s2:
                s2_steps += 1
        else:
            u = net.propose_chunk(fld.channels.astype(np.float32), aux, min_linear_command=-1.0)[0][0]
            step_ms.append((time.perf_counter() - t0) * 1e3)

        u = np.asarray(u, dtype=float)
        nxt = DRIVE.step(st, u, DT)
        states.append(nxt)
        commands.append(u)
        prev = u.copy()
        reached = bool(np.linalg.norm(nxt[:2] - goal) <= GOAL_RADIUS)

        for b, scorer in list(pending.items()):
            collision = scorer.contact(i, st, u, nxt)
            if collision or reached or i + 1 == LIMIT:
                gap = scorer.sweep(states, commands)
                scores[b] = dict(
                    n=i + 1,
                    outcome=_classify(gap, collision, reached),
                    lo=gap["lower"],
                    hi=gap["upper"],
                    uncertified_steps=int(uncert_steps),
                    veto_steps=int(veto_steps),
                    s2_steps=int(s2_steps),
                    cert_mismatches=int(cert_mismatches),
                    zero_alt_uncert=int(zero_alt_uncert),
                )
                del pending[b]
        if not pending:
            break

    assert not pending
    if ctrl is not None:
        s15_saves = int(ctrl.s15_saves)
    return dict(
        model_shape=model_shape,
        use_dual=bool(use_dual),
        states=np.asarray(states, dtype=float).tolist(),
        commands=np.asarray(commands, dtype=float).tolist(),
        scores=scores,
        p50_ms=round(float(np.median(step_ms)), 3),
        p95_ms=round(float(np.percentile(step_ms, 95)), 3),
        s15_saves=s15_saves,
        cert_mismatches=int(cert_mismatches),
        zero_alt_uncert=int(zero_alt_uncert),
    )


_LOCK_ID: str = ""
_MAPS: dict[str, dict] = {}


def _run_one(job: tuple[int, str]) -> int:
    seed, key = job
    path = _record_path(seed, key)
    ident = dict(lock=_LOCK_ID, seed=seed, key=key)
    if path.exists():
        _checked(path, ident)
        return 0
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    net = policy(model_file("C", seed, 86)).eval()
    scene = _MAPS[key]
    shapes = list(scene["shapes"])  # ["T", "F"] or ["T", "F", "L"]
    # Deterministic seed derived from canonical digest (independent of PYTHONHASHSEED!)
    det_seed = 7_500_000 + int(digest([seed, key])[:8], 16) % 100_000_000

    runs = {}
    for sh in shapes:
        runs[f"{sh}_dual"] = rollout_condition(net, scene, sh, [sh], use_dual=True, mppi_seed=det_seed)
        runs[f"{sh}_s1"] = rollout_condition(net, scene, sh, [sh], use_dual=False, mppi_seed=det_seed)
    # Shared conservative bounding-box & core-chassis rollouts scored against every active real body
    runs["B_dual"] = rollout_condition(net, scene, "B", shapes, use_dual=True, mppi_seed=det_seed)
    runs["R_dual"] = rollout_condition(net, scene, "R", shapes, use_dual=True, mppi_seed=det_seed)

    for rk, rv in runs.items():
        assert rv["cert_mismatches"] == 0, (seed, key, rk, rv["cert_mismatches"])
        assert rv["zero_alt_uncert"] == 0, (seed, key, rk, rv["zero_alt_uncert"])

    rec = dict(id=ident, family=scene["family"], block=scene["block"], mirror=scene["mirror"], phase=scene["phase"], shapes=shapes, runs=runs)
    _store(path, rec)
    _checked(path, ident)
    return 1


def run_all(args) -> None:
    global _LOCK_ID, _MAPS
    m = locked()
    _LOCK_ID, _MAPS = digest(m), m["maps"]
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    all_keys = sorted(_MAPS)
    jobs = [(s, k) for idx, k in enumerate(all_keys) for s in SEEDS if idx % args.parts == args.part]
    assert jobs
    print(f"lock={_LOCK_ID[:16]} jobs={len(jobs)} workers={args.workers} part={args.part}/{args.parts}", flush=True)
    init()
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(args.workers) as pool:
        wrote = 0
        for i, w in enumerate(pool.imap_unordered(_run_one, jobs), 1):
            wrote += w
            if i % 8 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} new={wrote} elapsed={time.monotonic() - t0:.1f}s", flush=True)


def _pilot_one(job: tuple[str, str, bool]) -> str:
    key, msh, use_dual = job
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    net = policy(model_file("C", 101, 86)).eval()
    scene = _MAPS[key]
    evals = list(scene["shapes"]) if msh in ("B", "R") else [msh]
    det_seed = 7_500_000 + int(digest([101, key])[:8], 16) % 100_000_000
    r = rollout_condition(net, scene, msh, evals, use_dual=use_dual, mppi_seed=det_seed)
    tag = "dual" if use_dual else "s1  "
    parts = [
        f"{b}:{r['scores'][b]['outcome']:10s}(n={r['scores'][b]['n']:3d},lo={r['scores'][b]['lo']:.4f},unc={r['scores'][b]['uncertified_steps']},s2={r['scores'][b]['s2_steps']:3d})"
        for b in evals
    ]
    return f"  {key:22s} {msh}_{tag} (p50={r['p50_ms']:5.1f}ms) -> " + " | ".join(parts)


def run_pilot() -> None:
    global _MAPS
    init()
    _MAPS = layouts()
    jobs = []
    for key in ("chicane_b0_p_static", "portal_b3_p_static"):
        for sh in _MAPS[key]["shapes"]:
            jobs.append((key, sh, True))
            jobs.append((key, sh, False))
        jobs.append((key, "B", True))
        jobs.append((key, "R", True))
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        for line in sorted(pool.imap_unordered(_pilot_one, jobs)):
            print(line, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pilot", "freeze", "run"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    a = p.parse_args()
    if a.task == "pilot":
        run_pilot()
    elif a.task == "freeze":
        freeze()
    else:
        run_all(a)
