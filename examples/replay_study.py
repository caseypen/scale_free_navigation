"""Replay first discordant outcomes in both directions. No outcome-based retries."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
import torch

from examples.export_study import REPORT, STUDY, canonical_path, text_record
from examples.study_traffic import TrafficTrial
from scale_free_nav import native
from scale_free_nav.envs.irsim_env import CapabilityEnv
from scale_free_nav.study.evaluation import Trial, run_trial
from scale_free_nav.study.statistics import Records


def geometry(inner):
    obstacles = inner.simulator.obstacle_list
    length = inner.drive.parameters.length

    def coords(shape):
        return (shapely.get_coordinates(shape) / length).round(4).tolist()

    return dict(
        robot=coords(inner.robot.geometry),
        movers=[coords(b.geometry) for b in obstacles if not b.static],
        xy=(inner.robot.state.ravel()[:2] / length).round(4).tolist(),
        speed=round(float(inner.drive.velocity[0]), 4),
        gap=round(
            min(inner.robot.geometry.distance(b.geometry) for b in obstacles) / length,
            5,
        ),
    )


def trace(cfg, record, label):
    cls = TrafficTrial if "profile" in record else Trial
    trial = cls(**{k: record[k] for k in cls.__dataclass_fields__ if k in record})
    checkpoint = Path(canonical_path(cfg["ckpt"]))
    if sha256(checkpoint.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Wrong checkpoint for replay")
    frames = []

    def observe(inner, sensor, proposal, applied, used):
        frames.append(
            dict(
                **geometry(inner),
                s2=bool(used),
                packet=sensor.packet_ticks,
                proposal=np.round(proposal, 4).tolist(),
                command=np.round(applied, 4).tolist(),
            )
        )

    native.configure(cfg["backend"])
    env = CapabilityEnv("lidar_vel")
    try:
        replay = run_trial(env, trial, str(checkpoint), observer=observe)
        inner = env._episode
        frames.append(geometry(inner))
        length = inner.drive.parameters.length
        fixed = [
            (shapely.get_coordinates(b.geometry) / length).round(4).tolist()
            for b in inner.simulator.obstacle_list
            if b.static
        ]
        target = (inner.robot.goal.ravel()[:2] / length).round(4).tolist()
    finally:
        env.close()
    for k in (
        "steps",
        "outcome",
        "scene_hash",
        "s2_steps",
        "traffic_hash",
        "interventions",
    ):
        if replay.get(k) != record.get(k):
            raise ValueError(
                f"Replay discrepancy for {k} in {trial}: {replay.get(k)} vs {record.get(k)}"
            )
    if abs(replay["min_gap_L"] - record["min_gap_L"]) > 0.001:
        raise ValueError(f"Replay clearance diverged by more than 0.001L for {trial}")
    return dict(
        name=label,
        frames=frames,
        fixed=fixed,
        target=target,
        dt=record["dt"],
        outcome=record["outcome"],
        steps=record["steps"],
        s2=record["s2_steps"],
        interventions=record["interventions"],
        hash=record["scene_hash"],
        gap=record["min_gap_L"],
    )


def paired(records, traffic=False):
    if traffic:
        filters = dict(course="gate_sync", delay=4, profile="return")
        sources = [
            ("traffic_bc", dict(**filters, guard=guard), label)
            for guard, label in [
                ("tube", "BC · 横向误差包络"),
                ("yield", "BC · 让行规则"),
            ]
        ]
    else:
        sources = [
            ("cost_t", dict(policy="s1_gate"), "Flow · 门控"),
            ("cost_t_320", dict(policy="cold"), "冷启动 MPPI · 320 × 2"),
        ]
    series = []
    for run, filters, label in sources:
        rows = records.select(run, **filters)
        index = {(r["seed"], r["course"], r["split"]): r for r in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate case")
        series.append(index)
    a, b = series
    if a.keys() != b.keys():
        raise ValueError("Incomparable cases")
    for left, right in (("success", "collision"), ("collision", "success")):
        keys = [k for k in a if (a[k]["outcome"], b[k]["outcome"]) == (left, right)]
        key = keys[0]
        runs = [
            trace(records.load(run)[0], d[key], label)
            for (run, _, label), d in zip(sources, series, strict=True)
        ]
        if runs[0]["hash"] != runs[1]["hash"] or a[key].get("traffic_hash") != b[
            key
        ].get("traffic_hash"):
            raise ValueError("Incomparable initial geometry")
        yield dict(
            seed=key[0],
            course=key[1],
            split=key[2],
            n=len(keys),
            total=len(a),
            runs=runs,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=STUDY)
    p.add_argument("--out", type=Path, default=REPORT / "source_data/traces.json")
    p.add_argument("--group", choices=("both", "turns", "traffic"), default="both")
    a = p.parse_args()
    torch.set_num_threads(1)
    records = Records(a.root)
    cases = []
    for traffic in (False, True):
        if a.group != "both" and traffic != (a.group == "traffic"):
            continue
        for case in paired(records, traffic):
            print(case["seed"], case["course"], case["n"], flush=True)
            cases.append(case)
    a.out.write_bytes(text_record(cases))
    if a.group == "both":
        render(a.out)


def render(source):
    template = Path(__file__).with_name("study_replay.html").read_text()
    payload = source.read_text().replace("<", r"\u003c")
    (source.parent.parent / "REPLAY_ZH.html").write_text(
        template.replace("__TRACES__", payload)
    )


if __name__ == "__main__":
    main()
