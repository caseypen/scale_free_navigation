"""Geometry, nested-clearance, feature and action probes. No closed-loop tests here."""
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import box

from scale_free_nav import Observation, PolygonFootprint, native
from scale_free_nav.representation import _point_terms
from shape_common import (BODIES, DRIVE, FOOT, OUT, RING, WEIGHT, act, checksum,
                          encode, field, load_c, save, scan)

TOOLS = Path(os.environ.get("EXACT_ROOT", str(Path.home() / "EXACT-mppi"))) / (
    "EXACT_MPPI_core/exact_mppi/mppi_jax/tools")
TOL = 1e-8


def external(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def error(a, b, tol=TOL):
    err = float(np.max(np.abs(a - b)))
    assert err <= tol, err
    return err


def oracle(poly, z):
    return (np.where(shapely.contains_xy(poly, z[:, 0], z[:, 1]), -1., 1.)
            * shapely.distance(poly.boundary, shapely.points(z)))


def geometry():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sdf = external("signed_distance_polygon")
    point = external("point_cbf")
    v8 = external("v8")
    rng = np.random.default_rng(20261223)
    random = rng.uniform(-.85, .85, (4096, 2))
    analytic = np.array([[0, .26], [0, .35], [.65, 0], [-.24, .26], [-.3, 0],
                         [-.4, .19], [-.4, 0], [-.3, .1999999], [-.3, .2000001]])
    vertices = np.array(RING)
    z = np.vstack([random, analytic, vertices, (vertices + np.roll(vertices, 1, axis=0))/2])
    stem, bar = BODIES["R"], box(-.5, -.3, -.3, .3)
    shape = stem.union(bar)
    assert shape.equals(BODIES["T"]) and shape.within(BODIES["B"])
    overlap = PolygonFootprint(stem, bar)
    assert len(FOOT["T"]._start) == 8
    expected = oracle(shape, z)
    out = {"points": len(z), "random_seed": 20261223,
           "reference_sha256": {s: checksum(TOOLS / (s + ".py"))
                                for s in ("signed_distance_polygon", "point_cbf", "v8")}}
    for name, fp in [("outline", FOOT["T"]), ("overlap", overlap)]:
        out[name] = {"sdf_error": error(fp.signed_distance(z), expected),
                     "query_error": error(fp.query(z).signed_distance, expected)}
    moved = affinity.translate(affinity.rotate(shape, .73, origin=(0, 0), use_radians=True),
                               1.1, -.47)
    c, s = np.cos(.73), np.sin(.73)
    zm = z @ np.array([[c, s], [-s, c]]) + [1.1, -.47]
    out["rotation_translation_error"] = error(PolygonFootprint(moved).signed_distance(zm), expected)
    exact = sdf.sdf_polygon(jnp.asarray(z), jnp.asarray(vertices), jnp.asarray(8))
    out["exact_polygon_sdf_error"] = error(np.asarray(exact), expected)
    # Compare the residual with the normalized nearest-boundary direction only outside.
    use = random[oracle(shape, random) > .0001]
    parts = [np.asarray(p.exterior.coords[:-1]) for p in (stem, bar)]
    q = v8.project_numpy(use, parts)
    check = np.stack([np.asarray(point.project_points_to_convex_polygon(
        jnp.asarray(use), jnp.asarray(p), jnp.asarray(4))) for p in parts], axis=1)
    out["jax_projection_error"] = error(check, q)
    dist = np.linalg.norm(use[:, None, :] - q, axis=2)
    ii = np.arange(len(use))
    closest = q[ii, dist.argmin(axis=1)]
    nav = Observation(use, [0, 0], [1, 0], rng.uniform(-.4, .4, use.shape))
    g, _, coeff, speed = _point_terms(DRIVE, FOOT["T"], nav)
    j = np.argmax(g.active, axis=1)
    n = (use - closest) / np.linalg.norm(use - closest, axis=1, keepdims=True)
    out["exterior_points"] = len(use)
    out["closest_error"] = error(g.closest_points[ii, j], closest)
    out["normal_error"] = error(g.normals[ii, j], n)
    u = np.array([.61, -.43])
    def shift(t):
        theta = t * u[1] * DRIVE.turn
        c, s = np.cos(theta), np.sin(theta)
        return (use + nav.obstacle_velocity * t - [u[0] * t, 0]) @ [[c, -s], [s, c]]
    fd = (oracle(shape, shift(1e-6)) - oracle(shape, shift(-1e-6))) / 2e-6
    out["rate_fd_error"] = error(fd, coeff[ii, j] @ u + speed[ii, j])
    out["analytic_sdf"] = {k: fp.signed_distance(analytic[:3]).tolist() for k, fp in FOOT.items()}
    error(np.asarray(out["analytic_sdf"]["T"]), [.06, .15, .15])
    error(np.asarray(out["analytic_sdf"]["B"]), [-.04, .05, .15])
    # Exact binary tie on a scaled shoulder with a step at (-.25, .25).
    binary = PolygonFootprint(box(-.5, -.25, .5, .25), box(-.5, -.375, -.25, .375))
    tie = np.array([[-.1875, .3125]])
    out["binary_active_edges"] = int(binary.query(tie).active.sum())
    assert out["binary_active_edges"] == 2
    target = analytic[3:4]
    out["decimal_active_edges"] = int(FOOT["T"].query(target).active.sum())
    out["decimal_edges_tol_1e_12"] = int(FOOT["T"].query(target, active_tolerance=1e-12).active.sum())
    assert out["decimal_edges_tol_1e_12"] == 2
    near = FOOT["T"].query(target + [[-1e-7, 0], [1e-7, 0]])
    error(near.normals[near.active], np.array([[1, 0], [0, 1]]))
    # Deliberately touch components without overlapping. Do not use in the rollouts.
    touch = PolygonFootprint(box(-.3, -.2, .5, .2), bar)
    seam = analytic[4:5]
    out["touching_seam"] = {"query": float(touch.query(seam).signed_distance[0]),
                            "fast_sdf": float(touch.signed_distance(seam)[0]),
                            "oracle": float(oracle(shape, seam)[0])}
    return out


def probes():
    yield "empty", Observation(np.zeros((0, 2)), [.37, 0.], [3., 0.])
    for x in (-.26, -.04, .22, .49, .74):
        for side in (1, -1):
            for moving in (0, 1):
                name = f"x{x:+.2f}_side{side:+d}_moving{moving}"
                scene = {"goal": [3., .55 * side], "disks": [
                    [x, .50 * side, .135, .08 * moving, -.11 * side * moving],
                    [1.45, -.94 * side, .25, 0., 0.]]}
                yield name, scan(scene, np.array([0., 0., 0., .53, .18 * side]), 0.)


def fields(net):
    rows, arrays = [], {}
    for key, nav in probes():
        prev = nav.velocity.copy()
        native.configure("reference")
        ref = {k: field(nav, k) for k in FOOT}
        native.configure("compiled")
        fs = {k: field(nav, k) for k in FOOT}
        obs = {k: encode(nav, k, prev) for k in FOOT}
        assert np.array_equal(obs["T"][1], obs["B"][1])
        max_error = 0.
        for k, f in fs.items():
            max_error = max(max_error, error(f.channels, ref[k].channels, 1e-6),
                            error(f.channels, obs[k][0], 1e-6))
            error(f.channels[[0, 3]], fs["R"].channels[[0, 3]], 1e-6)
            if key != "empty":
                error(f.backup_clearance, ref[k].backup_clearance)
                error(f.cbf_margin, ref[k].cbf_margin)
            arrays[key+"_"+k] = f.channels
            arrays[key+"_"+k+"_raw"] = np.stack([f.cbf_margin, f.backup_clearance])
        if key == "empty":
            assert np.array_equal(obs["T"][0], obs["B"][0])
            gain = np.zeros((11, 11))
        else:
            m = [fs[k].backup_clearance for k in "RTB"]
            assert np.min(m[0] - m[1]) >= -TOL and np.min(m[1] - m[2]) >= -TOL
            gain = m[1] - m[2]
        u = {k: act(net, *obs[k]) for k in FOOT}
        for i in [1, 2]:
            x = obs["T"][0].copy()
            x[i] = obs["B"][0][i]
            u[f"swap_F{i}"] = act(net, x, obs["T"][1])
        if key == "empty":
            assert np.array_equal(u["B"], u["T"])
        delta = np.abs(obs["T"][0] - obs["B"][0])
        rows.append(dict(probe=key, hits=len(nav.points), max_channel_error=max_error,
                         max_F1=float(delta[1].max()), max_F2=float(delta[2].max()),
                         max_F2_gain_L=float(gain.max()),
                         F2_sign_changes=int(np.sum((fs["T"].backup_clearance > 0) !=
                                                   (fs["B"].backup_clearance > 0))),
                         u={k: v.tolist() for k, v in u.items()}))
    assert any(r["max_F1"] > 1e-6 and r["max_F2"] > 1e-6 for r in rows)
    return rows, arrays


if __name__ == "__main__":
    net = load_c()
    stats = geometry()
    print(stats)
    data, arrays = fields(net)
    save(OUT/"stage0.json", {"weight": WEIGHT, "geometry": stats, "probes": data}, pretty=True)
    np.savez_compressed(OUT/"fields.npz", **arrays)
    print("Stage 0 passed", len(data), "probes,", sum(r["F2_sign_changes"] for r in data),
          "F2 sign changes")
