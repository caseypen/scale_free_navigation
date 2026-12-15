"""Recompute paired evidence tables from the portable simulation release.

Use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for many small matrix products.
No simulator, checkpoints, or external worlds are read.
"""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scale_free_nav.study.statistics import N_BOOT, Condition, Records, cluster_estimate

DEFAULT = Path("reports/simulation_study")
TRAIN = (31, 47, 83)
PRE = (4, 7, 11, 19, 23)


def save(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: f"{x:.9g}" if isinstance(x, float) else x for k, x in row.items()}
            )


def group(rows, field):
    out = defaultdict(list)
    for row in rows:
        out[row[field]].append(row)
    return out


def success(r):
    return r["strict_arrival"] if "strict_arrival" in r else r["outcome"] == "success"


def summarize_subgroup(name, label, field, key, rows):
    n = len(rows)
    ok = sum(map(success, rows))
    cnt = sum(r.get("collision", r.get("outcome") == "collision") for r in rows)
    return dict(
        panel=name,
        method=label,
        axis=field,
        value=key,
        episodes=n,
        successes=ok,
        collisions=cnt,
        success=ok / n,
        collision=cnt / n,
    )


class Analysis:
    def __init__(self, root, n_boot):
        self.r = Records(root)
        self.n_boot = n_boot
        self.summary = []
        self.pairs = []
        self.details = []
        self.addenda = defaultdict(list)
        self.cache = {}

    def check(self):
        with (self.r.root / "manifest.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(self.r.archives):
            raise ValueError("Duplicate run in portable manifest")
        for name, items in group(rows, "archive").items():
            with ZipFile(self.r.root / name) as z:
                if sorted(z.namelist()) != sorted(r["run"] + ".jsonl" for r in items):
                    raise ValueError(f"Members in {name} do not match manifest")
                for r in items:
                    data = z.read(r["run"] + ".jsonl")
                    if (
                        sha256(data).hexdigest() != r["portable_sha256"]
                        or data.count(b"\n") != int(r["rows"]) + 1
                    ):
                        raise ValueError(f"Bad source {r['run']}")
        print(
            "Verified",
            len(rows),
            "runs",
            sum(int(r["rows"]) for r in rows),
            "rows",
            flush=True,
        )

    def panel(self, name):
        self.name = name
        self.cache = {}

    def add(self, label, sources, *, only=None, details=(), **criteria):
        if isinstance(sources, str):
            sources = [sources]
        if label in self.cache:
            raise ValueError(f"Duplicate method: {self.name}/{label}")
        reps = [self.r.select(n, **criteria) for n in sources]
        if only:
            reps = [[r for r in rows if only(r)] for rows in reps]
        cond = Condition(reps)
        self.cache[label] = cond
        allrows = [r for subset in reps for r in subset]
        res = cond.summarize(n_boot=self.n_boot)
        for col in (
            "mean_du",
            "brake_mape",
            "lag_mape",
            "final_brake_error",
            "final_lag_error",
            "no_packet",
            "no_contact_arrival",
        ):
            if col in allrows[0]:
                res[col] = float(np.mean([r[col] for r in allrows]))
        if "swept_lo_L" in allrows[0]:
            ok = np.array(list(map(success, allrows)))
            lo, hi, disc = (
                np.array([r[k] for r in allrows])
                for k in ("swept_lo_L", "swept_hi_L", "min_gap_L")
            )
            res.update(
                swept_confirmed=float(np.mean(ok & (lo >= 0.025))),
                swept_possible=float(np.mean(ok & (hi >= 0.025))),
                missed_contacts=int(np.sum(ok & (disc > 0) & (hi == 0))),
                undecided_contacts=int(np.sum(ok & (hi > 0) & (lo == 0))),
                extra_margin_failures=int(np.sum(ok & (disc >= 0.025) & (hi < 0.025))),
                max_bracket=float(np.max(hi - lo)),
                max_replay_error=max(r["sweep_pose_error"] for r in allrows),
            )
        self.summary.append(
            dict(panel=self.name, method=label, **res, sources=" ".join(sources))
        )
        for f in details:
            for k, v in sorted(group(allrows, f).items()):
                self.details.append(summarize_subgroup(self.name, label, f, k, v))
        if len(sources) > 1:
            for src, rep in zip(sources, reps, strict=True):
                self.details.append(
                    summarize_subgroup(self.name, label, "weight", src, rep)
                )
        return cond

    def compare(self, a, *bs, aligned=True):
        for b in bs:
            d = self.cache[a].paired(self.cache[b], aligned=aligned, n_boot=self.n_boot)
            self.pairs.append(dict(panel=self.name, method=a, reference=b, **d))

    def confirm(self):
        for p in ("ct", "cr"):
            self.panel(p)
            for pol in ("cold", "field_gate", "reflex_gate", "dwa"):
                self.add(pol, p + "_base", policy=pol, details=("course", "split"))
            for pol in ("s1_gate", "hybrid"):
                self.add(
                    pol,
                    [f"{p}_p{s}" for s in PRE],
                    policy=pol,
                    details=("course", "split"),
                )
                self.add(pol + "_s4", p + "_p4", policy=pol)
            self.add(
                "bc_gate", [f"{p}_bc{s}" for s in TRAIN], details=("course", "split")
            )
            for pol in ("mean_gate", "mode_gate", "random_gate"):
                self.add(pol, p + "_variants", policy=pol)
            self.compare(
                "s1_gate", "cold", "field_gate", "hybrid", "reflex_gate", "dwa"
            )
            self.compare("s1_gate", "bc_gate", aligned=False)
            self.compare(
                "s1_gate_s4", "mode_gate", "mean_gate", "random_gate", "hybrid_s4"
            )
            self.panel(p + "_low")
            for pol in ("s1_gate", "hybrid", "cold", "field_gate"):
                self.add(pol, p + "_low", policy=pol)
            self.compare("s1_gate", "cold", "hybrid", "field_gate")

    def evolution(self):
        for sensor in ("visible", "tracked"):
            self.panel("nn_" + sensor)
            self.add("v4", "nn_v4_4", sensor=sensor)
            for method in (
                "mix",
                "target",
                "brake",
                "bc",
                "bcmix",
                "bcfocus",
                "nofield",
                "nopi",
                "nopolar",
                "scratch",
            ):
                self.add(
                    method,
                    [f"nn_{method}_{s}" for s in TRAIN],
                    sensor=sensor,
                    details=("course",),
                )
            self.compare("target", "mix", "v4")
            self.compare("brake", "target")
            self.compare(
                "bc", "bcmix", "bcfocus", "nofield", "nopi", "nopolar", "scratch"
            )
            if "base_cross" in self.r.archives:
                for pol in ("field", "dwa", "mode", "mean16"):
                    self.add(pol, "base_cross", sensor=sensor, policy=pol)
                self.compare("v4", "field", "dwa", "mode", "mean16")

    def controls(self):
        self.panel("guards")
        for key, src, guards in (
            ("visible", "control_blind", ["none", "slow", "both"]),
            ("visible", "risk_extra", ["yield", "blind"]),
            ("tracked", "bc_safety", ["none", "yield"]),
            ("reflex", "control_reflex", ["none", "yield"]),
        ):
            for guard in guards:
                self.add(key + "_" + guard, src, guard=guard, details=("course",))
        self.compare("visible_both", "visible_slow", "visible_none")
        self.compare("tracked_yield", "tracked_none", "reflex_yield")
        self.panel("age")
        for d in (1, 2, 4):
            for sensor in self.r.load(f"age{d}")[0]["sensors"]:
                self.add(f"{sensor}_{d}", f"age{d}", sensor=sensor, guard="yield")
            self.compare(f"predicted_{d}", f"tracked_{d}")
            if d > 1:
                self.compare(f"repaired_{d}", f"degraded_{d}")
        for p in ("route", "turn"):
            self.panel(p + "_development")
            where = dict(guard="none")
            for pol in ("s1", "hybrid", "cold"):
                self.add(
                    pol,
                    p + ("_std" if p == "route" else "_standard"),
                    policy=pol,
                    details=("course",),
                    **where,
                )
            for pol in ("s1_gate", "field_gate"):
                self.add(
                    pol,
                    p + ("_gate_std" if p == "route" else "_gate"),
                    policy=pol,
                    details=("course",),
                    **where,
                )
            if p == "turn":
                self.add("reflex_yield", "turn_reflex", guard="yield")
                self.add(
                    "hybrid_yield", "turn_standard", guard="yield", policy="hybrid"
                )
            self.compare("s1_gate", "hybrid", "cold", "field_gate")

    def sensing(self):
        for method in ("bc", "v4"):
            self.panel("sensors_" + method)
            for s in self.r.load(self.name)[0]["sensors"]:
                self.add(s, self.name, sensor=s, details=("course",))
            self.compare(
                "exact_tracked", "exact_track_pos", "exact_disc_hit", "exact_visible"
            )
            self.compare("exact_visible", "exact_ray_pos", "endpoint")
            self.compare("exact_disc_hit", "exact_visible")
            if "bc_safety" in self.r.archives:
                for sensor, src in (
                    ("tracked", "bc_safety"),
                    ("visible", "control_blind"),
                ):
                    self.add(
                        sensor,
                        src if method == "bc" else "sense_flow",
                        sensor=sensor,
                        guard="none",
                    )
                self.compare("endpoint", "visible")
                self.compare("exact_tracked", "tracked")
        self.panel("sensors_plan")
        for pol in ("cold", "hybrid"):
            for sensor in ("exact_visible", "exact_tracked"):
                self.add(pol + "_" + sensor, self.name, policy=pol, sensor=sensor)
            self.compare(pol + "_exact_tracked", pol + "_exact_visible")
        for setting, rows in group(self.r.load("similarity")[1], "setting").items():
            sections = group(rows, "length_m")
            ref = {(r["seed"], r["course"]): r for r in sections[0.6]}
            for length, rr in sorted(sections.items()):
                exact = [ref[r["seed"], r["course"]] for r in rr]
                agree = [
                    x["outcome"] == y["outcome"] for x, y in zip(rr, exact, strict=True)
                ]
                agree_steps = [
                    a and x["steps"] == y["steps"]
                    for a, x, y in zip(agree, rr, exact, strict=True)
                ]
                probes = [r["probe"] for r in rr if r["probe"]]
                stats = (
                    {
                        k: sum(q[k] for q in probes)
                        for k in (
                            "travel_L",
                            "moving",
                            "assigned",
                            "fp",
                            "fn",
                            "wrong",
                            "returns",
                            "range_limit",
                        )
                    }
                    if probes
                    else {}
                )
                self.addenda["similarity"].append(
                    dict(
                        setting=setting,
                        L=length,
                        n=len(rr),
                        success=float(np.mean(list(map(success, rr)))),
                        terminal_matches=sum(agree),
                        step_and_terminal_matches=sum(agree_steps),
                        **stats,
                    )
                )

    def id(self):
        for method in ("id_flow", "id_bc"):
            for drift in ("none", "load", "step"):
                self.panel(method + "_" + drift)
                for est in ("stale", "mean", "prior", "probe", "quantile", "true"):
                    self.add(
                        est, method, drift=drift, estimator=est, details=("course",)
                    )
                    if est != "stale":
                        self.compare(est, "stale")
        for profile, rr in group(self.r.load("id_probe")[1], "profile").items():
            for noise, subset in group(rr, "noise").items():
                for step in subset[0]["estimates"]:
                    estimates = [r["estimates"][step] for r in subset]
                    correct = [
                        v["delay_est"] == r["delay"]
                        for v, r in zip(estimates, subset, strict=True)
                    ]
                    for method in estimates[0]["methods"]:
                        scores = [v["methods"][method] for v in estimates]
                        self.addenda["identification"].append(
                            dict(
                                profile=profile,
                                noise=noise,
                                step=step,
                                method=method,
                                n=len(subset),
                                delay_correct=sum(correct),
                                **{
                                    k: float(np.mean([s[k] for s in scores]))
                                    for k in scores[0]
                                },
                            )
                        )

    def transfer(self):
        extra = "mag_transfer_v4" in self.r.archives
        for course in ("static", "dynamic", "dynamic_goal", "lag", "large"):
            self.panel("mag_" + course)
            for pol in ("s1", "hybrid", "cold"):
                self.add(pol, "mag_v4", policy=pol, course=course)
            for pol in ("dwa", "field"):
                self.add(pol, "mag_baselines", policy=pol, course=course)
            for pol in ("s1", "hybrid"):
                self.add("bc_" + pol, "mag_bc", policy=pol, course=course)
            self.compare("hybrid", "cold", "field", "bc_hybrid")
            if extra:
                self.add(
                    "s1_gate",
                    ["mag_transfer_v4", *[f"mag_transfer_p{s}" for s in PRE[1:]]],
                    policy="s1_gate",
                    course=course,
                )
                self.add(
                    "s1_gate_s4", "mag_transfer_v4", policy="s1_gate", course=course
                )
                self.add(
                    "field_gate", "mag_transfer_v4", policy="field_gate", course=course
                )
                self.add("bc_gate", "mag_transfer_bc", course=course)
                self.compare("s1_gate", "field_gate", "cold")
                self.compare("s1_gate_s4", "hybrid", "bc_gate")
            if course in ("dynamic", "dynamic_goal"):
                for pol in ("cold", "hybrid", "s1"):
                    for sensor in ("none", "scan_diff"):
                        self.add(
                            pol + "_" + sensor,
                            "mag_sense",
                            sensor=sensor,
                            policy=pol,
                            course=course,
                        )
                    self.compare(pol + "_scan_diff", pol + "_none", pol)
                    if extra:
                        self.add(
                            pol + "_scan_uniform",
                            "mag_uniform",
                            policy=pol,
                            course=course,
                        )
                        self.compare(pol + "_scan_uniform", pol + "_scan_diff")
                if extra:
                    for pol in ("s1_gate", "field_gate"):
                        for sensor in ("none", "scan_diff", "scan_uniform"):
                            self.add(
                                pol + "_" + sensor,
                                "mag_uniform"
                                if sensor == "scan_uniform"
                                else "mag_gatesense",
                                sensor=sensor,
                                policy=pol,
                                course=course,
                            )
                        self.compare(
                            pol + "_scan_uniform", pol + "_scan_diff", pol + "_none"
                        )
        self.panel("dynabarn")
        for sensor in ("positions", "velocity", "oracle"):
            self.add("hybrid_" + sensor, "dyna_bound", sensor=sensor)
        for pol in ("s1", "cold"):
            self.add(pol, "dyna_main", policy=pol)
        self.add("bc_hybrid", "dyna_bc")
        self.add("bc", "dyna_bc_s1")
        self.compare(
            "hybrid_velocity", "hybrid_positions", "hybrid_oracle", "cold", "bc_hybrid"
        )
        if extra:
            self.add("field_gate", "dyna_transfer_v4", policy="field_gate")
            self.add("bc_gate", "dyna_transfer_bc")
            self.add("s1_gate_s4", "dyna_transfer_v4", policy="s1_gate")
            self.add(
                "s1_gate",
                ["dyna_transfer_v4", *[f"dyna_transfer_p{s}" for s in PRE[1:]]],
                policy="s1_gate",
                details=("world",),
            )
            self.compare("s1_gate", "field_gate", "cold")
            self.compare("s1_gate_s4", "hybrid_velocity", "bc_gate")

    def traffic(self, suffix):
        for method in ("ref", "bc", "flow"):
            run = "traffic_" + method + suffix
            cfg, rows = self.r.load(run)
            for course, rr in group(rows, "course").items():
                if course != "gate_empty":
                    by_id = {}
                    for r in rr:
                        by_id[r["seed"], r["split"], r["profile"]] = r["traffic_score"]
                    self.addenda["coverage"].append(
                        dict(
                            source=run,
                            course=course,
                            trajectories=len(by_id),
                            covered=sum(v <= cfg["risk_q"] for v in by_id.values()),
                            threshold=cfg["risk_q"],
                        )
                    )
                for age in cfg["delays"]:
                    self.panel(f"{run}_{course}_{age}")
                    for guard in cfg["guards"]:
                        self.add(
                            guard,
                            run,
                            course=course,
                            delay=age,
                            guard=guard,
                            details=("profile",),
                        )
                    self.compare("tube", *(g for g in cfg["guards"] if g != "tube"))
                    self.compare("ready", "yield")

    def packets(self):
        for method in ("ref", "bc", "flow"):
            name = f"pkt_{method}_"
            for course in ("gate_sync", "gate_empty"):
                for age in (0, 2, 4):
                    self.panel(f"{name}{course}_{age}")
                    src = name + ("both" if age == 4 else "early")
                    for guard in ("tube", "tube_const", "tube_x"):
                        self.add(
                            guard,
                            src,
                            delay=age,
                            course=course,
                            guard=guard,
                            details=("profile",),
                        )
                    self.compare("tube_x", "tube", "tube_const")
                    if age == 4:
                        for mode in ("clean", "noise", "loss"):
                            self.add(mode, name + mode, course=course)
                        self.compare("tube", "clean", "noise", "loss")
                        self.compare("noise", "clean")
                        self.compare("loss", "clean")

    def delay(self):
        for drift in ("load", "step"):
            for delay in (1, 2):
                self.panel(f"delay_{drift}_{delay}")
                for method in ("stale", "online_delay", "delay_only"):
                    c = self.add(
                        method,
                        "delay_test",
                        estimator=method,
                        drift=drift,
                        input_delay=delay,
                        details=("course",),
                    )
                    self.summary[-1].update(
                        final_id=float(
                            np.mean(
                                [r["last_delay"] == delay for r in c.example.values()]
                            )
                        )
                    )
                self.compare("delay_only", "online_delay", "stale")
                self.compare("online_delay", "stale")

    def actuation(self):
        for drift in ("none", "load", "step"):
            src = "act_" + drift
            for delay in (0, 1, 2):
                self.panel(f"{src}_{delay}")
                for m in self.r.load(src)[0]["estimators"]:
                    c = self.add(
                        m, src, estimator=m, input_delay=delay, details=("course",)
                    )
                    rows = list(c.example.values())
                    self.summary[-1].update(
                        initial_id=float(
                            np.mean([r["initial_delay"] == delay for r in rows])
                        ),
                        final_id=float(
                            np.mean([r["last_delay"] == delay for r in rows])
                        ),
                        delay_accuracy=float(
                            np.mean([r["delay_accuracy"] for r in rows])
                        ),
                    )
                self.compare(
                    "probe_delay",
                    "stale",
                    "known_delay",
                    "online_delay",
                    "oracle_delay",
                )
                self.compare("known_delay", "stale")
                self.compare("online_delay", "stale")
                if not delay:
                    a, b = (self.cache[k].example for k in ("known_delay", "stale"))
                    if any(
                        a[k][m] != b[k][m]
                        for k in a
                        for m in ("outcome", "steps", "first_u")
                    ):
                        raise ValueError("Zero delay projection changed the trajectory")

    def cost(self):
        for label in ("cost_r", "cost_t"):
            self.panel(label)
            for method in self.r.load(label)[0]["policies"]:
                self.add(method, label, policy=method, details=("course",))
            for method in ("bc", "256", "320", "384"):
                self.add(method, label + "_" + method, details=("course",))
            self.compare("s1_gate", *(m for m in self.cache if m != "s1_gate"))
        for label in ("sweep_reverse", "sweep_forward"):
            self.panel(label)
            for method in self.r.load(label)[0]["policies"]:
                self.add(method, label, policy=method, details=("course",))
            self.add("bc", label + "_bc")
            self.add("320", label + "_320")
            self.compare("s1_gate", *(m for m in self.cache if m != "s1_gate"))

    def routing(self):
        for context in ("turn", "cut", "fork"):
            prefix = "route_" + ("turn" if context == "fork" else context) + "_"
            sub = {"course": "gate_split"} if context == "fork" else {}
            for pol in ("s1", "s1_gate"):
                self.panel("route_" + context + "_" + pol)
                for base in ("s1", "s1_gate", "field_gate", "dwa"):
                    self.add(
                        "teacher" if base == "s1_gate" else base,
                        prefix + "base",
                        policy=base,
                        **sub,
                    )
                self.add("320", prefix + "320", **sub)
                for route in (
                    "joint",
                    "field",
                    "local",
                    "polar",
                    "steering",
                    "student",
                ):
                    self.add(
                        route,
                        [f"{prefix}{route}_{seed}" for seed in TRAIN],
                        policy=pol,
                        details=("course",),
                        **sub,
                    )
                self.compare(
                    "field",
                    "local",
                    "polar",
                    "joint",
                    "320",
                    "teacher",
                    "field_gate",
                    "dwa",
                )
                self.compare(
                    "steering", "field", "joint", "320", "teacher", "field_gate"
                )
                self.compare("student", "teacher", "field_gate", "320", "s1")
                self.compare("field", "student", aligned=False)

    def frozen(self):
        for course in ("dynabarn", "dynamic", "dynamic_goal"):
            self.panel("frozen_" + course)
            prefix = (
                "frozen_" + ("dynabarn" if course == "dynabarn" else "magrobot") + "_"
            )
            sub = {} if course == "dynabarn" else {"course": course}
            for method in ("cold", "hybrid", "field_gate", "s1_gate"):
                self.add(method, prefix + "base", policy=method, **sub)
            self.add("field_student", [f"{prefix}s{seed}" for seed in TRAIN], **sub)
            self.compare("field_student", "s1_gate", "hybrid", "cold", "field_gate")

    def progress(self):
        for course in ("turn", "dynamic_goal", "dynamic", "dynabarn"):
            self.panel("progress_" + course)
            mag = course in ("dynamic_goal", "dynamic")
            prefix = "progress_" + ("magrobot" if mag else course) + "_"
            sub = {"course": course} if mag else {}
            for method in ("hybrid", "field_gate", "analytic_progress_gate"):
                self.add(method, prefix + "base", policy=method, **sub)
            self.add(
                "cold",
                prefix + ("320" if course == "turn" else "base"),
                policy="cold",
                **sub,
            )
            for label, policy in (
                ("field_student", "s1_gate"),
                ("progress_student", "progress_gate"),
            ):
                self.add(
                    label, [f"{prefix}s{seed}" for seed in TRAIN], policy=policy, **sub
                )
            self.compare(
                "progress_student",
                "field_student",
                "analytic_progress_gate",
                "cold",
                "hybrid",
            )
            self.compare("field_student", "field_gate", "cold", "hybrid")
            self.compare("analytic_progress_gate", "field_gate")

    def distill(self):
        for view in ("pooled", "familiar", "fork"):

            def keep(row, split=view):
                return split == "pooled" or (
                    (row["course"] == "gate_split") == (split == "fork")
                )

            for pol in ("s1", "s1_gate"):
                self.panel(f"distill_{view}_{pol}")
                for method in ("s1", "s1_gate", "field_gate", "dwa", "hybrid"):
                    self.add(
                        "teacher" if method == "s1_gate" else method,
                        "st_base",
                        policy=method,
                        only=keep,
                    )
                self.add("320", "st_320", only=keep)
                for group_name in ("all", "strict", "matched", "flow"):
                    self.add(
                        group_name,
                        [f"st_{group_name}_{seed}" for seed in TRAIN],
                        policy=pol,
                        only=keep,
                        details=("course",),
                    )
                self.compare(
                    "strict",
                    "matched",
                    "all",
                    "teacher",
                    "s1",
                    "field_gate",
                    "320",
                    "dwa",
                    "hybrid",
                )
                self.compare("all", "teacher", "s1")
                self.compare("flow", "teacher", "s1", "strict")
                self.compare("teacher", "320", "dwa", "field_gate", "hybrid")

    def dense(self):
        for course in ("dyna", "dynamic", "dynamic_goal"):
            self.panel("dense_" + course)
            src = "dense_dyna" if course == "dyna" else "dense_mag"
            settings = {} if course == "dyna" else {"course": course}
            for method in self.r.load(src)[0]["policies"]:
                self.add(method, src, policy=method, **settings)
            self.compare("s1_dense", "s1_gate", "field_dense", "cold", "hybrid")
            self.compare("field_dense", "field_gate", "cold")

    def velocity(self):
        cfg, rows = self.r.load("mag_arcs")
        if not cfg.get("audit_velocity"):
            raise ValueError("Missing independent velocity audit")
        for course in cfg["courses"]:
            for method in cfg["policies"]:
                self.panel("arc_" + course + "_" + method)
                for sensor in cfg["sensors"]:
                    self.add(
                        sensor, "mag_arcs", policy=method, course=course, sensor=sensor
                    )
                self.compare(
                    "scan_arc", "known", "scan_odom", "scan_diff", "scan_uniform"
                )
                self.compare("scan_odom", "scan_uniform")
            paired = [
                r
                for r in rows
                if r["course"] == course
                and r["sensor"] == "known"
                and r["policy"] == "cold"
            ]
            seeds = np.array([r["seed"] for r in paired])
            for label in ("moving", "other"):
                errors = {}
                for sensor in (
                    "scan_diff",
                    "none",
                    "scan_uniform",
                    "scan_odom",
                    "scan_arc",
                ):
                    count, total, squared = np.asarray(
                        [r["velocity_errors"][sensor + "_" + label] for r in paired]
                    ).T
                    if sensor == "scan_diff":
                        denominator = count
                    if not np.array_equal(denominator, count):
                        raise ValueError("Estimator received different scan support")
                    error = np.divide(
                        total, count, out=np.full_like(total, np.nan), where=count > 0
                    )
                    errors[sensor] = error
                    self.addenda["velocity"].append(
                        dict(
                            course=course,
                            subset=label,
                            sensor=sensor,
                            rays=int(count.sum()),
                            pooled_rmse_mm_s=float(
                                np.sqrt(squared.sum() / count.sum())
                            ),
                            **cluster_estimate(error, seeds, n_boot=self.n_boot),
                            **{
                                "diff_" + k: v
                                for k, v in cluster_estimate(
                                    error - errors["scan_diff"],
                                    seeds,
                                    n_boot=self.n_boot,
                                ).items()
                            },
                        )
                    )

    def padding(self):
        self.panel("padding")
        for pad in ("000", "050", "100"):
            for method, pol, ext in (
                ("flow", "s1_gate", ""),
                ("dwa", "dwa", ""),
                ("bc", "s1_gate", "_bc"),
                ("320", "cold", "_320"),
            ):
                self.add(
                    method + "_" + pad,
                    "pad_" + pad + ext,
                    policy=pol,
                    details=("course",),
                )
                if pad != "000":
                    self.compare(method + "_" + pad, method + "_000")
            self.compare("flow_" + pad, *(m + "_" + pad for m in ("bc", "320", "dwa")))

    def learning(self, domain):
        name = "p" + domain + "_"
        for sensor in self.r.load(name + "base")[0]["sensors"]:
            for pol in ("s1", "s1_gate"):
                self.panel(name + sensor + "_" + pol)
                for base in ("cold", "field_gate", "reflex_gate", "hybrid", pol):
                    self.add("v4_" + base, name + "base", policy=base, sensor=sensor)
                for dist in ("mix", "target"):
                    for head in ("flow", "direct", "bc", "zero"):
                        key = dist + "_" + head
                        files = [
                            f"{name}{dist}_{'flow' if head == 'zero' else head}_{s}"
                            for s in TRAIN
                        ]
                        self.add(
                            key,
                            files,
                            sensor=sensor,
                            policy=pol.replace("s1", "mode") if head == "zero" else pol,
                            details=("course",),
                        )
                    self.compare(
                        dist + "_flow",
                        dist + "_direct",
                        dist + "_bc",
                        dist + "_zero",
                        "v4_" + pol,
                    )
                    self.compare(dist + "_direct", dist + "_bc")
                for head in ("flow", "direct", "bc", "zero"):
                    self.compare("target_" + head, "mix_" + head)

    def representation(self, domain):
        name = "rep" + domain + "_"
        for sensor in self.r.load(name + "none_896_s31")[0]["sensors"]:
            for size in (32, 128, 512, 896):
                for pol in ["s1"] if size != 896 else ["s1", "s1_gate"]:
                    self.panel(f"{name}{sensor}_{size}_{pol}")
                    masks = ["none", "backup", "polar_cnn"]
                    if pol == "s1":
                        masks += ["field", "polar"]
                        if size == 896:
                            masks += ["pi", "permute", "keep_backup"]
                    for mask in masks:
                        self.add(
                            mask,
                            [f"{name}{mask}_{size}_s{s}" for s in TRAIN],
                            sensor=sensor,
                            policy=pol,
                            details=("course",),
                        )
                    self.compare("none", *masks[1:])

    def execute(self, out):
        self.check()
        available = self.r.archives
        for key, fn in (
            ("ct_base", self.confirm),
            ("nn_v4_4", self.evolution),
            ("control_blind", self.controls),
            ("sensors_bc", self.sensing),
            ("id_probe", self.id),
            ("mag_v4", self.transfer),
            ("traffic_ref", lambda: self.traffic("")),
            ("traffic_ref_extra", lambda: self.traffic("_extra")),
            ("pkt_bc_both", self.packets),
            ("act_none", self.actuation),
            ("delay_test", self.delay),
            ("sweep_forward", self.cost),
            ("pad_000", self.padding),
            ("mag_arcs", self.velocity),
            ("dense_dyna", self.dense),
            ("st_base", self.distill),
            ("route_turn_base", self.routing),
            ("frozen_dynabarn_base", self.frozen),
            ("progress_turn_base", self.progress),
        ):
            if key in available:
                fn()
                print("Analyzed", key, flush=True)
        for label in "xrt":
            if f"p{label}_base" in available:
                self.learning(label)
        for label in "xt":
            if f"rep{label}_none_896_s31" in available:
                self.representation(label)
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in dict(
            conditions=self.summary,
            contrasts=self.pairs,
            subgroups=self.details,
            **self.addenda,
        ).items():
            save(out / (name + ".csv"), rows)
        info = dict(
            bootstrap=self.n_boot,
            manifest_sha256=sha256(
                (self.r.root / "manifest.csv").read_bytes()
            ).hexdigest(),
            conditions=len(self.summary),
            contrasts=len(self.pairs),
        )
        (out / "analysis.json").write_text(json.dumps(info, indent=2))
        print(info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=DEFAULT / "source_data")
    p.add_argument("--out", type=Path, default=DEFAULT / "tables")
    p.add_argument("--bootstrap", type=int, default=N_BOOT)
    a = p.parse_args()
    Analysis(a.source, a.bootstrap).execute(a.out)


if __name__ == "__main__":
    main()
