"""Unit tests for theory v2 upgrades: static/dynamic conformal DCSVF, C++ parity,
Theorem 3.4 closed-form Lipschitz certificates, unified MPPI margins, and variable-grid CNN."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import box

from scale_free_nav import (
    DCSVFFlowPolicy,
    DEFAULT_CHECKPOINT,
    DimensionlessDrive,
    Observation,
    PolygonFootprint,
    ScaleFreeModalMPPI,
    ScaleFreeMPPIConfig,
    backup_clearance_single,
    lipschitz_cert_margin,
    lipschitz_constants,
    native,
    viability_field,
)
from scale_free_nav.study.ablation import transform
from scale_free_nav.study.field_policy import accepts_certified, field_action
from scale_free_nav.study.vor_network import UnifiedDCSVFPolicy


@pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="optional C++17 compiler"
)
def test_cpp_python_parity_conformal_split_and_resolutions():
    rng = np.random.default_rng(20261220)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    drive = DimensionlessDrive(1.8, 2.2, 2.5, 4.0, 0.12, 0.10)
    pts = rng.uniform(-2.5, 3.0, size=(32, 2))
    vel = rng.uniform(-0.8, 0.8, size=(32, 2))
    vel[::2] = 0.0
    obs = Observation(pts, [0.4, -0.2], [3.5, 0.5], vel, 0.025)

    for grid_size in (7, 11, 15, 21):
        for split in (False, True):
            kw = dict(
                grid_size=grid_size,
                steps_per_phase=8,
                terminal_hold=0.5,
                dyn_const_buffer=0.08,
                dyn_conformal_q=1.25,
                obs_packet_age=0.12,
                dt_ref_star=0.15,
                dyn_conformal_t_cap=1.25,
                dyn_conformal_cap=1.5,
                split_static_dynamic=split,
                ackermann_kappa=1.5 if grid_size == 15 else None,
                vel_gain=(0.85, 0.90) if split else (1.0, 1.0),
            )
            native.disable()
            ref = viability_field(drive, fp, obs, **kw)
            b_ref, dt_ref, _ = backup_clearance_single(
                drive, fp, obs, np.array([0.45, -0.35]),
                steps_per_phase=8, terminal_hold=0.5,
                dyn_const_buffer=0.08, dyn_conformal_q=1.25,
                obs_packet_age=0.12, dt_ref_star=0.15,
                dyn_conformal_t_cap=1.25, dyn_conformal_cap=1.5,
                vel_gain=kw["vel_gain"],
            )
            try:
                native.enable()
                cpp = viability_field(drive, fp, obs, **kw)
                b_cpp, dt_cpp, _ = backup_clearance_single(
                    drive, fp, obs, np.array([0.45, -0.35]),
                    steps_per_phase=8, terminal_hold=0.5,
                    dyn_const_buffer=0.08, dyn_conformal_q=1.25,
                    obs_packet_age=0.12, dt_ref_star=0.15,
                    dyn_conformal_t_cap=1.25, dyn_conformal_cap=1.5,
                    vel_gain=kw["vel_gain"],
                )
            finally:
                native.disable()

            expected_c = 5 if split else 4
            assert ref.channels.shape == (expected_c, grid_size, grid_size)
            np.testing.assert_allclose(cpp.channels, ref.channels, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(cpp.backup_clearance, ref.backup_clearance, rtol=1e-10, atol=1e-10)
            if split:
                assert ref.backup_dyn_clearance is not None and cpp.backup_dyn_clearance is not None
                np.testing.assert_allclose(
                    cpp.backup_dyn_clearance, ref.backup_dyn_clearance, rtol=1e-10, atol=1e-10
                )
            else:
                assert ref.backup_dyn_clearance is None
            np.testing.assert_allclose(b_cpp, b_ref, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(dt_cpp, dt_ref, rtol=1e-12, atol=1e-12)


def test_static_obstacles_unaffected_by_dynamic_conformal_buffer():
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    drive = DimensionlessDrive(1.5, 2.0, 2.0, 3.0, 0.1, 0.1)
    pts = np.array([[1.2, 0.35], [1.2, -0.35], [2.0, 0.0]])
    obs_static = Observation(pts, [0.5, 0.0], [3.0, 0.0], np.zeros_like(pts), 0.025)

    base = viability_field(drive, fp, obs_static, steps_per_phase=12, terminal_hold=0.5)
    conf = viability_field(
        drive, fp, obs_static, steps_per_phase=12, terminal_hold=0.5,
        dyn_const_buffer=0.25, dyn_conformal_q=2.0, obs_packet_age=0.3,
        split_static_dynamic=True,
    )
    np.testing.assert_allclose(conf.backup_clearance, base.backup_clearance, atol=1e-12)
    np.testing.assert_allclose(conf.channels[:4], base.channels, atol=1e-12)
    assert np.all(np.isposinf(conf.backup_dyn_clearance))
    np.testing.assert_allclose(conf.channels[4], 1.0)
    # field_action must also seamlessly accept 5-channel fields
    u = field_action(conf.channels, drive.turn, obs_static, np.zeros(2), min_v=-1.0)
    assert u.shape == (2,) and np.all(np.isfinite(u))

    # Moving obstacle strictly shrinks backup clearance under D2/D3
    obs_dyn = Observation(
        pts, [0.5, 0.0], [3.0, 0.0],
        np.array([[0.0, 0.0], [0.0, 0.0], [-0.4, 0.0]]), 0.025,
    )
    d0 = viability_field(drive, fp, obs_dyn, steps_per_phase=12, terminal_hold=0.5)
    d3 = viability_field(
        drive, fp, obs_dyn, steps_per_phase=12, terminal_hold=0.5,
        dyn_conformal_q=1.5, obs_packet_age=0.1, split_static_dynamic=True,
    )
    assert np.all(d3.backup_clearance <= d0.backup_clearance + 1e-12)
    assert np.any(d3.backup_clearance < d0.backup_clearance - 1e-3)
    assert np.all(np.isfinite(d3.backup_dyn_clearance))


def test_theorem_3_4_lipschitz_bound_and_certificates():
    rng = np.random.default_rng(314159)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    for _ in range(30):
        drive = DimensionlessDrive(
            rng.uniform(0.5, 3.2),
            rng.uniform(0.8, 3.5),
            rng.uniform(0.8, 3.5),
            rng.uniform(1.5, 5.0),
            rng.uniform(0.05, 0.35),
            rng.uniform(0.05, 0.35),
        )
        pts = rng.uniform(-2.5, 3.0, size=(12, 2))
        vel = rng.uniform(-0.5, 0.5, size=(12, 2))
        obs = Observation(pts, rng.uniform(-0.8, 0.8, 2), [3.0, 0.0], vel, 0.025)
        u1 = rng.uniform(-1.0, 1.0, 2)
        u2 = rng.uniform(-1.0, 1.0, 2)
        b1, _, st1 = backup_clearance_single(drive, fp, obs, u1, horizon=0.8, steps_per_phase=16, terminal_hold=0.0)
        b2, _, st2 = backup_clearance_single(drive, fp, obs, u2, horizon=0.8, steps_per_phase=16, terminal_hold=0.0)
        l_v, l_w, _ = lipschitz_constants(
            drive, fp, horizon=0.8, stop_time_est=max(st1, st2), terminal_hold=0.0,
        )
        bound = l_v * abs(u1[0] - u2[0]) + l_w * abs(u1[1] - u2[1])
        assert abs(b1 - b2) <= bound + 1e-3

    # Tier-1 threshold monotonically decreases as grid resolution increases
    drive = DimensionlessDrive(1.8, 2.0, 2.2, 3.5, 0.12, 0.10)
    t1_vals = [
        lipschitz_cert_margin(drive, fp, grid_size=n, horizon=0.8, stop_time_est=0.6, dt_sub=0.05)[0]
        for n in (7, 11, 15, 21)
    ]
    assert t1_vals[0] > t1_vals[1] > t1_vals[2] > t1_vals[3] > 0.0

    # Open scene accepts via Tier-1; narrow corridor can pass Tier-2 when Tier-1 is conservative
    obs_open = Observation([[6.0, 0.0]], [0.5, 0.0], [5.0, 0.0], [[0.0, 0.0]], 0.025)
    fld_open = viability_field(drive, fp, obs_open, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ok, reason = accepts_certified(
        fld_open.channels, np.array([0.55, 0.05]), obs_open, drive, fp,
        backup_raw=fld_open.backup_clearance, grid_obs_matched=True, tier2=False,
    )
    assert ok and reason == "tier1"

    obs_narrow = Observation([[0.6, 0.42], [0.6, -0.42]], [0.5, 0.0], [4.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], 0.025)
    fld_narrow = viability_field(drive, fp, obs_narrow, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ok_t1, r_t1 = accepts_certified(
        fld_narrow.channels, np.array([0.55, 0.0]), obs_narrow, drive, fp,
        backup_raw=fld_narrow.backup_clearance, grid_obs_matched=True, tier2=False, use_exact_offset=False,
    )
    ok_t2, r_t2 = accepts_certified(
        fld_narrow.channels, np.array([0.55, 0.0]), obs_narrow, drive, fp,
        backup_raw=fld_narrow.backup_clearance, grid_obs_matched=True, tier2=True, use_exact_offset=False,
    )
    assert not ok_t1 and r_t1 == "reject_tier1"
    assert ok_t2 and r_t2 == "tier2"


@pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="optional C++17 compiler"
)
def test_mppi_unified_mode_cpp_parity():
    rng = np.random.default_rng(777)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    drive = DimensionlessDrive(1.6, 2.0, 2.4, 3.5, 0.12, 0.10)
    pts = rng.uniform(-2.0, 3.0, size=(20, 2))
    vel = rng.uniform(-0.7, 0.7, size=(20, 2))
    vel[::2] = 0.0
    obs = Observation(pts, [0.4, 0.1], [3.5, 0.2], vel, 0.025)
    for extra_kw in (
        dict(dyn_margin_mode="unified"),
        dict(dyn_margin_mode="unified", static_extra_buffer=0.15),
        dict(dyn_margin_mode="unified", dyn_const_buffer=0.15),
        dict(
            dyn_margin_mode="unified",
            dyn_conformal_q=1.8,
            obs_packet_age=0.1,
            dt_ref_star=0.15,
            dyn_conformal_t_cap=1.25,
            dyn_conformal_cap=1.5,
        ),
    ):
        cfg = ScaleFreeMPPIConfig(horizon=8, n_samples=32, n_iters=1, **extra_kw)
        native.disable()
        r_py = ScaleFreeModalMPPI(cfg, seed=13).solve(drive, fp, obs, prev_u=np.zeros(2), dt_sim_star=0.15)
        try:
            native.enable()
            r_cpp = ScaleFreeModalMPPI(cfg, seed=13).solve(drive, fp, obs, prev_u=np.zeros(2), dt_sim_star=0.15)
        finally:
            native.disable()
        np.testing.assert_allclose(r_cpp["action"], r_py["action"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(r_cpp["sequence"], r_py["sequence"], rtol=1e-10, atol=1e-10)


def test_flow_policy_variable_resolution_matched_params_and_compat(tmp_path: Path):
    # Matched parameter count across N = 7, 11, 15, 21 with adaptive_pool=True
    counts = []
    for n in (7, 11, 15, 21):
        m = DCSVFFlowPolicy(
            encoding="v2", field_channels=4, grid_size=n, adaptive_pool=True,
            use_far_polar=True, use_film=True, policy_type="unimodal_bc",
        )
        counts.append(sum(p.numel() for p in m.parameters()))
        sp = np.zeros((4, n, n), dtype=np.float32)
        aux = np.zeros((15,), dtype=np.float32)
        pol = np.zeros((4, 64), dtype=np.float32)
        chunk = m.sample_chunks(sp, aux, obs_polar=pol)
        assert chunk.shape == (1, 8, 2)
    assert len(set(counts)) == 1

    # Save/load roundtrip for 5ch x 15x15
    m5 = DCSVFFlowPolicy(encoding="v2", field_channels=5, grid_size=15, use_far_polar=True, use_film=True)
    p5 = tmp_path / "m5.pt"
    m5.save(p5)
    m5_loaded = DCSVFFlowPolicy.load(p5)
    assert m5_loaded.field_channels == 5 and m5_loaded.grid_size == 15 and m5_loaded.adaptive_pool
    out = m5_loaded.sample_chunks(np.zeros((5, 15, 15), np.float32), np.zeros(15, np.float32), obs_polar=np.zeros((4, 64), np.float32))
    assert out.shape == (1, 8, 2)

    # Permute ablation works for non-11x11 grids
    sp15, _, _ = transform(np.arange(5 * 15 * 15).reshape(5, 15, 15).astype(np.float32), np.zeros(15), np.zeros((4, 64)), "permute", np.zeros(15))
    assert sp15.shape == (5, 15, 15)

    # Backward compatibility with existing shipped checkpoints
    if DEFAULT_CHECKPOINT.exists():
        old = DCSVFFlowPolicy.load(DEFAULT_CHECKPOINT)
        assert old.field_channels == 4 and old.grid_size == 11 and not old.adaptive_pool
    vfg_ckpt = Path(__file__).resolve().parents[1] / "runs/study/sr_unified/vfg_gru_s31.pt"
    if vfg_ckpt.exists():
        u = UnifiedDCSVFPolicy.load(vfg_ckpt)
        assert u.backbone.field_channels == 4 and u.backbone.grid_size == 11


def test_lexicographic_static_first_prevents_conformal_wall_slamming():
    """Under a large dynamic conformal halo in a narrow static corridor, unified MPPI
    and certify_action_with_brake must stay physically wall-free rather than slamming
    into static corridor walls to flee a virtual conformal bubble."""
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    drive = DimensionlessDrive(1.5, 2.0, 2.0, 3.0, 0.12, 0.10)
    # Narrow horizontal corridor walls at y = +-0.40 (robot half-width 0.25 -> 0.15L clearance)
    xs = np.linspace(-0.8, 2.5, 12)
    wall_top = np.column_stack((xs, np.full_like(xs, 0.40)))
    wall_bot = np.column_stack((xs, np.full_like(xs, -0.40)))
    # Moving obstacle ahead at x=1.0, y=0.05 (physically 0.50L ahead, but covered by 0.65L conformal halo!)
    mover = np.array([[1.0, 0.05]])
    pts = np.vstack((wall_top, wall_bot, mover))
    vels = np.zeros_like(pts)
    vels[-1] = [0.0, -0.5]
    obs = Observation(pts, [0.2, 0.0], [3.5, 0.0], vels, 0.025)

    cfg = ScaleFreeMPPIConfig(
        horizon=8,
        n_samples=64,
        n_iters=2,
        dyn_margin_mode="unified",
        dyn_conformal_q=2.0,
        obs_packet_age=0.35,
        dt_ref_star=0.15,
        dyn_conformal_t_cap=0.85,
        dyn_conformal_cap=0.65,
        dyn_soft_band=0.24,
        dyn_br3_band=0.0,
        w_dyn_br3=0.0,
    )
    mppi = ScaleFreeModalMPPI(cfg, seed=7)
    plan = mppi.solve(drive, fp, obs, prev_u=np.array([0.2, 0.0]), dt_sim_star=0.15)
    u_cert, _, _ = mppi.certify_action_with_brake(
        drive, fp, obs, plan["action"], dt_sim_star=0.15, min_linear_command=-1.0,
        extra_candidates=plan["candidate_actions"],
    )
    # Step forward one hold and confirm robot did NOT collide with the static walls!
    next_st = drive.step(np.array([0.0, 0.0, 0.0, obs.velocity[0], obs.velocity[1]]), u_cert, 0.15)
    c, s = np.cos(next_st[2]), np.sin(next_st[2])
    walls = np.vstack((wall_top, wall_bot)) - next_st[:2]
    local_walls = np.column_stack((c * walls[:, 0] + s * walls[:, 1], -s * walls[:, 0] + c * walls[:, 1]))
    min_wall_d = float(np.min(fp.signed_distance(local_walls)))
    assert min_wall_d > 0.025, f"Slammed into static wall under conformal halo: min_wall_d={min_wall_d:.4f}"


def test_hocbf_online_gamma_and_800x_scale_invariance():
    """Verify HOCBF C^1 continuity, physical monotonicity, and <1e-12 800x scale invariance."""
    from scale_free_nav import DriveParameters, hocbf_safe_closing_speed, project_command_cbf

    # 1. C^1 continuity and physical monotonicity w.r.t. braking & lag
    d_agile = DimensionlessDrive(1.5, 3.0, 3.0, 4.0, 0.05, 0.05)
    d_heavy = DimensionlessDrive(1.5, 0.8, 0.7, 1.8, 0.35, 0.25)
    sens = np.array([[-1.0, 0.0], [-0.7, 0.45]])
    hs = np.array([0.08, 0.35, 0.80])
    for h_val in hs:
        v_a, g_a = hocbf_safe_closing_speed(d_agile, sens, np.full(2, h_val), dt_hold=0.15)
        v_h, g_h = hocbf_safe_closing_speed(d_heavy, sens, np.full(2, h_val), dt_hold=0.15)
        assert np.all(v_a > v_h)
        assert np.all(g_a > g_h)

    # Check continuity across transition h_tr = D * tau * (tau + dt_hold)
    d_m = d_heavy.braking
    tau_m = d_heavy.linear_lag
    h_tr = d_m * tau_m * (tau_m + 0.15)
    v_lo, _ = hocbf_safe_closing_speed(d_heavy, np.array([[-1.0, 0.0]]), np.array([h_tr - 1e-7]), dt_hold=0.15)
    v_hi, _ = hocbf_safe_closing_speed(d_heavy, np.array([[-1.0, 0.0]]), np.array([h_tr + 1e-7]), dt_hold=0.15)
    np.testing.assert_allclose(v_lo, v_hi, atol=1e-6)

    # 2. Exact 800x physical scale invariance: 3 mm microrobot vs 2.4 m rover
    L_micro, v_micro = 0.003, 0.006
    L_macro, v_macro = 2.4, 1.8
    # Same dimensionless Pi tuple
    pi = DimensionlessDrive(1.6, 1.5, 1.4, 2.8, 0.18, 0.14)
    def make_phys(L, vmax):
        T = L / vmax
        wmax = pi.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )
    p_micro = make_phys(L_micro, v_micro)
    p_macro = make_phys(L_macro, v_macro)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    pts_star = np.array([[0.75, 0.05], [0.90, -0.28], [1.20, 0.40]])
    vel_star = np.array([[-0.35, 0.0], [0.0, 0.25], [0.0, 0.0]])
    obs_micro = Observation.from_physical(
        p_micro, pts_star * L_micro, [0.7 * v_micro, 0.1 * p_micro.omega_max], [3.0 * L_micro, 0.0],
        obstacle_velocity=vel_star * v_micro, safety_clearance=0.025 * L_micro,
    )
    obs_macro = Observation.from_physical(
        p_macro, pts_star * L_macro, [0.7 * v_macro, 0.1 * p_macro.omega_max], [3.0 * L_macro, 0.0],
        obstacle_velocity=vel_star * v_macro, safety_clearance=0.025 * L_macro,
    )
    u_nom = np.array([0.95, -0.10])
    for mode in (1.0, "hocbf"):
        u_mi, m_mi, mg_mi = project_command_cbf(
            p_micro.dimensionless(), fp, obs_micro, u_nom, cbf_rate=mode, dt_hold=0.15,
            dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
        )
        u_ma, m_ma, mg_ma = project_command_cbf(
            p_macro.dimensionless(), fp, obs_macro, u_nom, cbf_rate=mode, dt_hold=0.15,
            dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
        )
        assert m_mi and m_ma
        np.testing.assert_allclose(u_mi, u_ma, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mg_mi, mg_ma, rtol=1e-12, atol=1e-12)

    # 3. Kinematic masks (wheel_coupled & ackermann_kappa)
    u_wc, _, _ = project_command_cbf(
        pi, fp, obs_macro, np.array([0.9, 0.9]), cbf_rate="hocbf", wheel_coupled=True,
    )
    assert abs(u_wc[0]) + abs(u_wc[1]) <= 1.0 + 1e-9
    u_ack, _, _ = project_command_cbf(
        pi, fp, obs_macro, np.array([0.3, 0.9]), cbf_rate="hocbf", ackermann_kappa=1.2,
    )
    assert abs(u_ack[1]) <= 1.2 * abs(u_ack[0]) + 1e-9


def test_projected_cbf_field_800x_invariance_and_expansion():
    """Verify F2^proj (<1e-12 across 800x), U_bak^zero <= U_bak^proj, genuine static/dynamic rescue,
    Iron Rule #1 (intent immutability), unidirectional constraint, and non-convex T-shape fallback."""
    from scale_free_nav import DriveParameters
    from scale_free_nav.representation import _backup_trajectory, _evaluate_backup_clearances

    # 1. Exact 800x scale invariance (3 mm microrobot vs 2.4 m rover) on mixed static + dynamic scene
    L_micro, v_micro = 0.003, 0.006
    L_macro, v_macro = 2.4, 1.8
    pi = DimensionlessDrive(1.8, 1.8, 1.5, 3.0, 0.14, 0.12)

    def make_phys(L, vmax):
        T = L / vmax
        wmax = pi.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )

    p_micro = make_phys(L_micro, v_micro)
    p_macro = make_phys(L_macro, v_macro)
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))

    # Corner turn wall ahead-left + moving obstacle crossing from right
    wall_pts = np.array([[1.45, 0.15], [1.45, 0.45], [1.45, 0.75], [1.15, 0.75], [0.85, 0.75]])
    mover_pts = np.array([[0.35, -0.95], [1.65, -0.55]])
    pts_star = np.vstack((wall_pts, mover_pts))
    vel_star = np.zeros_like(pts_star)
    vel_star[-2] = [0.0, 0.55]
    vel_star[-1] = [-0.45, 0.20]

    obs_mi = Observation.from_physical(
        p_micro, pts_star * L_micro, [0.55 * v_micro, 0.0], [2.5 * L_micro, -1.5 * L_micro],
        obstacle_velocity=vel_star * v_micro, safety_clearance=0.025 * L_micro,
    )
    obs_ma = Observation.from_physical(
        p_macro, pts_star * L_macro, [0.55 * v_macro, 0.0], [2.5 * L_macro, -1.5 * L_macro],
        obstacle_velocity=vel_star * v_macro, safety_clearance=0.025 * L_macro,
    )
    kw = dict(
        grid_size=11, steps_per_phase=8, terminal_hold=0.5, backup_model="projected_cbf",
        dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
        split_static_dynamic=True,
    )
    f_mi = viability_field(p_micro.dimensionless(), fp, obs_mi, **kw)
    f_ma = viability_field(p_macro.dimensionless(), fp, obs_ma, **kw)
    assert f_mi.backup_zero_clearance is not None and f_ma.backup_zero_clearance is not None
    np.testing.assert_allclose(f_mi.channels, f_ma.channels, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_mi.backup_clearance, f_ma.backup_clearance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_mi.backup_zero_clearance, f_ma.backup_zero_clearance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_mi.backup_dyn_clearance, f_ma.backup_dyn_clearance, rtol=1e-12, atol=1e-12)

    # 2. Strict monotonicity U_bak^zero <= U_bak^proj + genuine static narrow-turn rescue (even forward-only!)
    f_zero_ref = viability_field(p_macro.dimensionless(), fp, obs_ma, **{**kw, "backup_model": "full"})
    np.testing.assert_allclose(f_ma.backup_zero_clearance, f_zero_ref.backup_clearance, rtol=1e-12, atol=1e-12)
    assert np.all(f_ma.backup_clearance >= f_zero_ref.backup_clearance - 1e-12)

    # Pure static right-turn wall ahead-left where passive brake coasts into wall, but steer-brake curves right!
    turn_pts = np.array([[1.42, -0.05], [1.42, 0.25], [1.42, 0.55], [1.10, 0.65], [0.75, 0.65]])
    obs_turn = Observation(turn_pts, [0.55, 0.0], [1.0, -2.0], np.zeros_like(turn_pts), 0.025)
    f_turn_z = viability_field(
        pi, fp, obs_turn, grid_size=11, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="full",
    )
    f_turn_p = viability_field(
        pi, fp, obs_turn, grid_size=11, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="projected_cbf",
    )
    assert np.all(f_turn_p.backup_clearance >= f_turn_z.backup_clearance - 1e-12)
    rescued_turn = (f_turn_z.backup_clearance <= 0.0) & (f_turn_p.backup_clearance > 0.01)
    assert int(np.sum(rescued_turn)) >= 1, f"Expected >=1 rescued static-turn cell, got {int(np.sum(rescued_turn))}"

    # Pure dynamic chase from behind + lateral cut-in where passive zero-brake gets hit during braking/dwell!
    obs_chase = Observation(
        np.array([[-1.15, 0.05]]), [0.25, 0.0], [3.0, 0.0], np.array([[0.95, 0.0]]), 0.025
    )
    f_ch_z = viability_field(
        pi, fp, obs_chase, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model="full"
    )
    f_ch_p = viability_field(
        pi, fp, obs_chase, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model="projected_cbf"
    )
    rescued_dyn = (f_ch_z.backup_clearance <= 0.0) & (f_ch_p.backup_clearance > 0.05)
    assert int(np.sum(rescued_dyn)) >= 5, f"Expected >=5 rescued dynamic-chase cells, got {int(np.sum(rescued_dyn))}"

    obs_cutin = Observation(
        np.array([[1.35, 0.85], [1.15, 0.85]]), [0.65, 0.0], [3.0, 0.0],
        np.array([[0.0, -0.85], [0.0, -0.85]]), 0.025,
    )
    f_ci_z = viability_field(
        pi, fp, obs_cutin, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model="full"
    )
    f_ci_p = viability_field(
        pi, fp, obs_cutin, grid_size=11, steps_per_phase=12, terminal_hold=0.5, backup_model="projected_cbf"
    )
    rescued_cutin = (f_ci_z.backup_clearance <= 0.0) & (f_ci_p.backup_clearance > 0.03)
    assert int(np.sum(rescued_cutin)) >= 2, f"Expected >=2 rescued cut-in cells, got {int(np.sum(rescued_cutin))}"

    # 3. Iron Rule #1: Intent-colliding pixels MUST NEVER be rescued!
    poses_all, times_all, _ = _backup_trajectory(
        pi, obs_turn.velocity, f_turn_z.commands.reshape(-1, 2), 0.8, 12, 0.01, terminal_hold=0.5
    )
    intent_clr, _ = _evaluate_backup_clearances(
        poses_all[:13], times_all[:13], fp, obs_turn, "full"
    )
    intent_dead = intent_clr.reshape(11, 11) <= 0.0
    assert np.any(intent_dead)
    np.testing.assert_allclose(
        f_turn_p.backup_clearance[intent_dead], f_turn_z.backup_clearance[intent_dead], atol=1e-12
    )
    assert np.all(f_turn_p.backup_clearance[intent_dead] <= 0.0)

    # 4. Non-convex T-shape footprint fallback works cleanly & stays scale-invariant
    fp_t = PolygonFootprint(box(-0.5, -0.15, 0.5, 0.15), box(0.15, -0.45, 0.5, 0.45))
    assert fp_t.axis_aligned_box is None
    f_t_z = viability_field(pi, fp_t, obs_turn, grid_size=7, steps_per_phase=6, terminal_hold=0.3, backup_model="full")
    f_t_p = viability_field(pi, fp_t, obs_turn, grid_size=7, steps_per_phase=6, terminal_hold=0.3, backup_model="projected_cbf")
    assert np.all(np.isfinite(f_t_p.backup_clearance))
    assert np.all(f_t_p.backup_clearance >= f_t_z.backup_clearance - 1e-12)


def test_projected_cbf_single_and_tier2_certificate():
    """Verify exact grid-vs-single parity for projected_cbf and strict Tier-1/Tier-2 certification."""
    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    pi = DimensionlessDrive(1.8, 1.8, 1.5, 3.0, 0.14, 0.12)
    obs_cutin = Observation(
        np.array([[1.35, 0.85], [1.15, 0.85]]), [0.65, 0.0], [3.0, 0.0],
        np.array([[0.0, -0.85], [0.0, -0.85]]), 0.025,
    )
    f_p = viability_field(
        pi, fp, obs_cutin, grid_size=11, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="projected_cbf",
    )
    rescued = (f_p.backup_zero_clearance <= 0.0) & (f_p.backup_clearance > 0.12)
    assert np.any(rescued)
    idx = np.argwhere(rescued)[0]
    cmd = f_p.commands[idx[0], idx[1]]

    b_single, max_dt, _ = backup_clearance_single(
        pi, fp, obs_cutin, cmd, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="projected_cbf",
    )
    np.testing.assert_allclose(b_single, f_p.backup_clearance[idx[0], idx[1]], rtol=1e-10, atol=1e-10)
    assert max_dt > 0.0

    # Tier-1 alone MUST reject a rescued cell (since passive B_zero <= 0), while Tier-1+Tier-2 certifies it!
    ok_t1, why_t1 = accepts_certified(
        f_p.channels, cmd, obs_cutin, pi, fp,
        backup_raw=f_p.backup_clearance, backup_zero_raw=f_p.backup_zero_clearance,
        backup_model="projected_cbf", min_linear_command=0.0, tier2=False,
    )
    assert not ok_t1 and why_t1 == "reject_tier1"

    ok_t2, why_t2 = accepts_certified(
        f_p.channels, cmd, obs_cutin, pi, fp,
        backup_raw=f_p.backup_clearance, backup_zero_raw=f_p.backup_zero_clearance,
        backup_model="projected_cbf", min_linear_command=0.0, tier2=True,
    )
    assert why_t2 in ("tier2", "reject_tier2")
    if b_single > 0.5 * lipschitz_constants(pi, fp, max_obs_speed=0.85)[2] * max_dt:
        assert ok_t2 and why_t2 == "tier2"

    # C++17 sfn_proj_backup vs Python reference parity (<1e-12)
    native.disable()
    f_py = viability_field(
        pi, fp, obs_cutin, grid_size=11, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="projected_cbf",
        dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
        split_static_dynamic=True,
    )
    s_py = backup_clearance_single(
        pi, fp, obs_cutin, cmd, steps_per_phase=12, terminal_hold=0.5,
        min_linear_command=0.0, backup_model="projected_cbf",
        dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
    )
    native.enable()
    try:
        f_cpp = viability_field(
            pi, fp, obs_cutin, grid_size=11, steps_per_phase=12, terminal_hold=0.5,
            min_linear_command=0.0, backup_model="projected_cbf",
            dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
            split_static_dynamic=True,
        )
        s_cpp = backup_clearance_single(
            pi, fp, obs_cutin, cmd, steps_per_phase=12, terminal_hold=0.5,
            min_linear_command=0.0, backup_model="projected_cbf",
            dyn_conformal_q=1.977, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28,
        )
    finally:
        native.disable()
    np.testing.assert_allclose(f_cpp.channels, f_py.channels, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_cpp.backup_clearance, f_py.backup_clearance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_cpp.backup_dyn_clearance, f_py.backup_dyn_clearance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_cpp, s_py, rtol=1e-12, atol=1e-12)


def test_p4_projected_mppi_cpp_parity_and_800x_invariance():
    """Verify P4 dimensionless HOCBF-projected System-2 C++/Python parity (<1e-10)
    and exact 800x Buckingham-Pi scale invariance (<1e-12)."""
    from scale_free_nav import DriveParameters

    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    pi = DimensionlessDrive(1.6, 1.5, 1.5, 2.8, 0.14, 0.12)
    pts = np.array([[0.95, 0.15], [1.10, -0.42], [1.65, 0.35], [1.20, 0.72], [0.55, -0.52]])
    vels = np.zeros_like(pts)
    vels[2] = [-0.35, -0.20]
    obs = Observation(pts, [0.55, 0.0], [3.5, 0.0], vels, 0.025)

    cfg = ScaleFreeMPPIConfig(
        horizon=8, n_samples=48, n_iters=2,
        proj_frac=0.50, proj_horizon=4, proj_hocbf_scale=0.85, proj_cbf_margin=0.035,
    )
    native.disable()
    r_py = ScaleFreeModalMPPI(cfg, seed=19).solve(pi, fp, obs, dt_sim_star=0.15)
    native.enable()
    try:
        r_cpp = ScaleFreeModalMPPI(cfg, seed=19).solve(pi, fp, obs, dt_sim_star=0.15)
    finally:
        native.disable()
    np.testing.assert_allclose(r_cpp["action"], r_py["action"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_cpp["sequence"], r_py["sequence"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_cpp["min_clr"], r_py["min_clr"], rtol=1e-10, atol=1e-10)

    # Exact 800x scale invariance (3 mm microrobot vs 2.4 m rover)
    def make_phys(L, vmax):
        T = L / vmax
        wmax = pi.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )

    p_mi, p_ma = make_phys(0.003, 0.006), make_phys(2.4, 1.8)
    obs_mi = Observation.from_physical(
        p_mi, pts * p_mi.length, [0.55 * p_mi.v_max, 0.0], [3.5 * p_mi.length, 0.0],
        obstacle_velocity=vels * p_mi.v_max, safety_clearance=0.025 * p_mi.length,
    )
    obs_ma = Observation.from_physical(
        p_ma, pts * p_ma.length, [0.55 * p_ma.v_max, 0.0], [3.5 * p_ma.length, 0.0],
        obstacle_velocity=vels * p_ma.v_max, safety_clearance=0.025 * p_ma.length,
    )
    native.enable()
    try:
        sol_mi = ScaleFreeModalMPPI(cfg, seed=19).solve(p_mi.dimensionless(), fp, obs_mi, dt_sim_star=0.15)
        sol_ma = ScaleFreeModalMPPI(cfg, seed=19).solve(p_ma.dimensionless(), fp, obs_ma, dt_sim_star=0.15)
    finally:
        native.disable()
    np.testing.assert_allclose(sol_mi["action"], sol_ma["action"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sol_mi["sequence"], sol_ma["sequence"], rtol=1e-12, atol=1e-12)


def test_occlusion_frontier_800x_invariance_and_corridor_specificity():
    """Verify Step 4 occlusion-frontier detector:
    1) Zero false triggers in clear continuous corridors;
    2) Accurately flags approaching blind wall corners & lowers v_occ_cap;
    3) Ignores already-passed or far-side exit corners;
    4) Exact <1e-12 Buckingham-Pi scale invariance across 800x (3 mm vs 2.4 m)."""
    from scale_free_nav import (
        DriveParameters,
        apply_occlusion_peeking_guard,
        detect_occlusion_frontiers,
    )

    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    pi = DimensionlessDrive(1.6, 1.5, 1.5, 2.8, 0.14, 0.12)

    # 1. Clear continuous corridor (no side openings) -> blind=False, v_cap=1.0
    xs = np.linspace(-2.0, 5.0, 22)
    pts_clr = np.vstack([np.column_stack((xs, np.full_like(xs, 0.72))), np.column_stack((xs, np.full_like(xs, -0.72)))])
    obs_clr = Observation(pts_clr, [0.85, 0.0], [5.0, 0.0], np.zeros_like(pts_clr), 0.025)
    occ_clr = detect_occlusion_frontiers(pi, fp, obs_clr, dt_hold=0.15)
    assert not occ_clr.has_blind_corner and occ_clr.v_occ_cap == 1.0 and occ_clr.occlusion_risk == 0.0

    # 1b. Small isolated circular pillar (diameter 0.45 L) in open arena -> blind=False (cannot hide a 1.0 L agent)
    th_p = np.linspace(np.pi * 0.75, np.pi * 1.45, 5)
    pts_pillar = np.vstack([
        np.column_stack((1.4 + 0.22 * np.cos(th_p), 0.65 + 0.22 * np.sin(th_p))),
        np.array([[4.5, 0.2], [4.5, -0.2], [4.5, 1.5], [4.5, -1.5]]),
    ])
    obs_pil = Observation(pts_pillar, [0.85, 0.0], [4.5, 0.0], np.zeros_like(pts_pillar), 0.025)
    occ_pil = detect_occlusion_frontiers(pi, fp, obs_pil, dt_hold=0.15)
    assert not occ_pil.has_blind_corner and occ_pil.v_occ_cap == 1.0

    # 2. Blind corridor ending at x = 1.25 L (walls at y = +-0.65 ending abruptly into open intersection!)
    xs_wall = np.linspace(-1.0, 1.25, 8)
    pts_blind = np.vstack([
        np.column_stack((xs_wall, np.full_like(xs_wall, 0.65))),
        np.column_stack((xs_wall, np.full_like(xs_wall, -0.65))),
        np.array([[3.8, 0.1], [3.8, -0.1]]),  # distant wall across intersection
    ])
    obs_blind = Observation(pts_blind, [0.85, 0.0], [4.0, 0.0], np.zeros_like(pts_blind), 0.025)
    occ_b = detect_occlusion_frontiers(pi, fp, obs_blind, dt_hold=0.15)
    assert occ_b.has_blind_corner
    assert abs(occ_b.nearest_corner_x - 1.25) < 1e-6
    assert 0.28 <= occ_b.v_occ_cap < 0.75
    u_clamped, mod = apply_occlusion_peeking_guard(np.array([0.95, 0.0]), occ_b, v_cur=0.85)
    assert mod and u_clamped[0] < 0.65

    # 3. Exact 800x physical scale invariance (3 mm vs 2.4 m)
    def make_phys(L, vmax):
        T = L / vmax
        wmax = pi.turn / T
        return DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )

    p_mi, p_ma = make_phys(0.003, 0.006), make_phys(2.4, 1.8)
    obs_mi = Observation.from_physical(
        p_mi, pts_blind * p_mi.length, [0.85 * p_mi.v_max, 0.0], [4.0 * p_mi.length, 0.0],
        obstacle_velocity=np.zeros_like(pts_blind), safety_clearance=0.025 * p_mi.length,
    )
    obs_ma = Observation.from_physical(
        p_ma, pts_blind * p_ma.length, [0.85 * p_ma.v_max, 0.0], [4.0 * p_ma.length, 0.0],
        obstacle_velocity=np.zeros_like(pts_blind), safety_clearance=0.025 * p_ma.length,
    )
    occ_mi = detect_occlusion_frontiers(p_mi.dimensionless(), fp, obs_mi, dt_hold=0.15)
    occ_ma = detect_occlusion_frontiers(p_ma.dimensionless(), fp, obs_ma, dt_hold=0.15)
    np.testing.assert_allclose(occ_mi.v_occ_cap, occ_ma.v_occ_cap, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(occ_mi.occlusion_risk, occ_ma.occlusion_risk, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(occ_mi.frontiers, occ_ma.frontiers, rtol=1e-12, atol=1e-12)


# =========================================================================
# OnlinePlantID (Causal Delay + Traction + Yaw-Slip/Bias Estimator) Tests
# =========================================================================

def test_online_plant_id_identifies_delay_slip_bias_traction():
    """OnlinePlantID accurately identifies 1-step delay, yaw slip, steering bias & traction drop."""
    from collections import deque
    from scale_free_nav import DriveParameters, OnlinePlantID

    phys = DriveParameters(0.32, 0.50, 1.00, 1.50, 1.50, 2.50, 0.02, 0.02)
    dt = 0.10
    oid = OnlinePlantID(phys, dt, v_min=-0.20)
    rng = np.random.default_rng(7)
    queue = deque([np.zeros(2)])
    actual = np.zeros(2)
    true_slip, true_bias, true_acc = 0.22, 0.04, 0.70

    for k in range(30):
        cmd = np.array([
            0.10 if 12 <= k <= 15 else (0.45 if k >= 2 else 0.30),
            0.70 * np.sin(0.35 * k) + 0.10 * rng.standard_normal(),
        ])
        cmd = np.clip(cmd, [-0.20, -1.0], [0.50, 1.0])
        dv_nom = np.array([phys.acceleration, phys.angular_acceleration]) * dt
        c_nom = np.clip(cmd, actual - dv_nom, actual + dv_nom)
        queue.append(c_nom.copy())
        u_del = queue.popleft()
        vfrac = abs(u_del[0]) / phys.v_max
        w_eff = u_del[1] * (1.0 - true_slip * vfrac) + true_bias * vfrac
        u_phys = np.array([u_del[0], w_eff])
        nxt = np.clip(u_phys, actual - dv_nom * true_acc, actual + dv_nom * true_acc)
        oid.update(actual, cmd, nxt)
        actual = nxt

    assert oid.delay_hat == 1
    assert oid.has_mismatch
    assert abs(oid.yaw_slip - true_slip) < 0.05
    assert abs(oid.yaw_bias - true_bias) < 0.02
    assert abs(oid.accel_scale - true_acc) < 0.12


def test_online_plant_id_zero_false_trigger_nominal():
    """On a clean nominal plant (0 delay, 0 slip, 0 bias), OnlinePlantID stays neutral."""
    from scale_free_nav import DriveParameters, OnlinePlantID

    phys = DriveParameters(0.32, 0.50, 1.00, 1.50, 1.50, 2.50, 0.02, 0.02)
    dt = 0.10
    oid = OnlinePlantID(phys, dt, v_min=-0.20)
    actual = np.zeros(2)
    dv_nom = np.array([phys.acceleration, phys.angular_acceleration]) * dt

    for k in range(25):
        cmd = np.array([0.45, 0.65 * np.sin(0.4 * k)])
        nxt = np.clip(cmd, actual - dv_nom, actual + dv_nom)
        oid.update(actual, cmd, nxt)
        actual = nxt

    assert oid.delay_hat == 0
    assert not oid.has_mismatch
    assert abs(oid.yaw_slip) < 1e-3
    assert abs(oid.yaw_bias) < 1e-3
    assert abs(oid.accel_scale - 1.0) < 1e-2


def test_online_plant_id_800x_scale_invariant():
    """OnlinePlantID produces identical dimensionless posteriors across 800x physical scaling."""
    from collections import deque
    from scale_free_nav import DimensionlessDrive, DriveParameters, OnlinePlantID

    pi = DimensionlessDrive(1.8, 1.2, 1.2, 1.6, 0.05, 0.05)

    def run_scale(L, vmax):
        T = L / vmax
        wmax = pi.turn / T
        phys = DriveParameters(
            L, vmax, wmax,
            pi.acceleration * vmax / T, pi.braking * vmax / T,
            pi.angular_acceleration * wmax / T,
            pi.linear_lag * T, pi.angular_lag * T,
        )
        dt = 0.15 * T
        oid = OnlinePlantID(phys, dt)
        q = deque([np.zeros(2)])
        act = np.zeros(2)
        dv_nom = np.array([phys.acceleration, phys.angular_acceleration]) * dt
        for k in range(20):
            cmd = np.array([0.8 * vmax, 0.7 * np.sin(0.5 * k) * wmax])
            c_nom = np.clip(cmd, act - dv_nom, act + dv_nom)
            q.append(c_nom.copy())
            u_del = q.popleft()
            vfrac = abs(u_del[0]) / vmax
            w_eff = u_del[1] * (1.0 - 0.22 * vfrac) + (0.04 * wmax) * vfrac
            nxt = np.clip([u_del[0], w_eff], act - dv_nom * 0.70, act + dv_nom * 0.70)
            oid.update(act, cmd, nxt)
            act = nxt
        return oid

    o_mi = run_scale(0.003, 0.006)
    o_ma = run_scale(2.4, 1.8)
    assert o_mi.delay_hat == o_ma.delay_hat == 1
    np.testing.assert_allclose(o_mi.yaw_slip, o_ma.yaw_slip, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(o_mi.yaw_bias_star, o_ma.yaw_bias_star, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(o_mi.accel_scale, o_ma.accel_scale, rtol=1e-12, atol=1e-12)


# =========================================================================
# P0-2 Certificate Time-Domain Fix & Theorem 5.1 Cost-Affine Invariance
# =========================================================================

def test_p02_tier1_moving_counterexample_rejected_both_backends():
    """P0-2 regression: moving-obstacle variable-stop-time counterexample MUST be rejected
    in both Python reference and C++17 compiled backends, and in both full & projected_cbf modes."""
    from scale_free_nav.study.vor_network import UnifiedScaleFreeController

    drive = DimensionlessDrive(
        turn=1.0, acceleration=1.5, braking=1.5, angular_acceleration=3.0,
        linear_lag=0.2, angular_lag=0.1,
    )
    body = PolygonFootprint([(-0.5, -0.25), (0.5, -0.25), (0.5, 0.25), (-0.5, 0.25)])
    nav = Observation(
        points=[[2.8, 0.0]], velocity=[0.25, 0.0], goal=[4.0, 0.0],
        obstacle_velocity=[[-1.35, 0.0]], safety_clearance=0.025,
    )
    action = np.array([0.08, 0.0])

    class ConstantProposal:
        vor_head = None

        def propose_chunk(self, *args, **kwargs):
            return np.tile(action, (8, 1)), None

    backends = ("reference", "compiled") if shutil.which(os.environ.get("CXX", "c++")) else ("reference",)
    for backend in backends:
        native.configure(backend)
        try:
            for mode in ("full", "projected_cbf"):
                cfg = dict(
                    steps_per_phase=12, terminal_hold=0.5,
                    min_linear_command=0.0, backup_model=mode,
                )
                fld = viability_field(drive, body, nav, **cfg)
                raw = dict(backup_raw=fld.backup_clearance, backup_zero_raw=fld.backup_zero_clearance)

                # Must NOT pass via Tier-1, and Tier-2 must reject the colliding [0.08, 0.0] action!
                ok_t1, why_t1 = accepts_certified(
                    fld.channels, action, nav, drive, body, tier2=False, **raw, **cfg
                )
                assert not ok_t1 and why_t1 == "reject_tier1"

                ok_t2, why_t2 = accepts_certified(
                    fld.channels, action, nav, drive, body, tier2=True, **raw, **cfg
                )
                assert not ok_t2 and why_t2 == "reject_tier2"

                ctrl = UnifiedScaleFreeController(
                    ConstantProposal(), gate_mode="tier1_tier2",
                    field_kwargs={"backup_model": mode},
                    use_s15_projection=True, s15_verify_mode="full", use_occlusion_guard=True,
                )
                u_out, planned = ctrl.act(
                    dict(field=fld.channels, aux=None, grid_obs_matched=True, **raw),
                    drive, body, nav,
                    aspect=0.5, min_linear_command=0.0, prev_u=np.zeros(2), dt_star=0.15,
                )
                assert ctrl.last_trace is not None
                assert not ctrl.last_trace["s1_cert_ok"]
                assert ctrl.last_trace["final_source"] != "s1"
                assert planned or ctrl.s15_attempts > 0
                # Option A strict final veto: because certified fallbacks (e.g. [0,0]) exist,
                # final_cert_ok MUST be True and independent Tier-2 check on u_out MUST pass!
                assert ctrl.last_trace["final_cert_ok"] is True
                assert ctrl.uncertified_steps == 0
                from scale_free_nav.study.field_policy import verify_candidate_tier2
                indep_ok, indep_m, indep_e = verify_candidate_tier2(
                    u_out, nav, drive, body,
                    backup_model=mode, min_linear_command=0.0,
                )
                assert indep_ok and indep_m > indep_e
                assert not np.allclose(u_out, action, atol=1e-4)
        finally:
            native.disable()


def test_p02_dense_scan_mismatch_and_conformal_rate_and_asymmetric_stop():
    """Verify: (1) grid_obs_matched=False catches obstacles absent from coarse field;
    (2) conformal_rate_upper_bound dominates finite-difference derivative of _conformal_radius;
    (3) asymmetric reverse braking is bounded by lipschitz_constants & accepts_certified."""
    from scale_free_nav.representation import (
        _conformal_radius,
        conformal_rate_upper_bound,
        static_residual_stop_margin,
    )
    from scale_free_nav.study.field_policy import verify_candidate_tier2

    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    # Asymmetric drive: reverse braking (acceleration=0.6) slower than forward braking (braking=2.2)
    drive = DimensionlessDrive(1.5, 0.6, 2.2, 3.0, 0.15, 0.10)
    t_fwd = float(drive.stop_time(np.array([1.0, 1.0]), 0.01))
    t_rev = float(drive.stop_time(np.array([-1.0, 1.0]), 0.01))
    assert t_rev > t_fwd + 0.5
    _, lw_default, _ = lipschitz_constants(drive, fp, horizon=0.8, terminal_hold=0.5)
    _, lw_rev, _ = lipschitz_constants(drive, fp, horizon=0.8, stop_time_est=t_rev, terminal_hold=0.5)
    np.testing.assert_allclose(lw_default, lw_rev, rtol=1e-12)
    assert static_residual_stop_margin(drive, fp, 0.01) > 0.0

    # Coarse field sees empty space; dense scan has a narrow pillar dead ahead at x = 0.95 L!
    obs_coarse = Observation([[6.0, 0.0]], [0.5, 0.0], [5.0, 0.0], [[0.0, 0.0]], 0.025)
    obs_dense = Observation([[0.95, 0.0], [6.0, 0.0]], [0.5, 0.0], [5.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], 0.025)
    fld_coarse = viability_field(drive, fp, obs_coarse, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ok_mismatch, why_mismatch = accepts_certified(
        fld_coarse.channels, np.array([0.8, 0.0]), obs_dense, drive, fp,
        backup_raw=fld_coarse.backup_clearance, grid_obs_matched=False, tier2=True,
    )
    assert not ok_mismatch and why_mismatch == "reject_tier2"

    # Conformal derivative upper bound vs numerical derivative across uncapped & capped regimes
    ts = np.linspace(0.0, 2.0, 4001)
    for kw in (
        dict(dyn_conformal_q=1.977, obs_packet_age=0.0, dt_ref_star=0.15, dyn_conformal_t_cap=None, dyn_conformal_cap=None),
        dict(dyn_conformal_q=1.977, obs_packet_age=0.1, dt_ref_star=0.15, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28),
        dict(dyn_conformal_q=1.977, obs_packet_age=0.6, dt_ref_star=0.15, dyn_conformal_t_cap=0.50, dyn_conformal_cap=0.28),
    ):
        r = _conformal_radius(ts, **kw)
        num_max_slope = float(np.max(np.diff(r) / np.diff(ts)))
        ana_bound = conformal_rate_upper_bound(2.0, **kw)
        assert ana_bound + 1e-6 >= num_max_slope

    # verify_candidate_tier2 rejects kinematically infeasible commands
    ok_kin, _, _ = verify_candidate_tier2(
        np.array([-0.5, 0.0]), obs_coarse, drive, fp, min_linear_command=0.0
    )
    assert not ok_kin


def test_theorem_5_1_exact_cost_affine_invariance():
    """Verify Theorem 5.1: _solve_rc_propess_weights is strictly invariant (up to float64 rounding)
    under arbitrary positive affine cost transforms J' = a*J + b across 12 orders of magnitude."""
    from scale_free_nav.scale_free_mppi import _solve_rc_propess_weights

    cfg = ScaleFreeMPPIConfig()
    base_costs = np.arange(10.0)
    w_ref, lam_ref = _solve_rc_propess_weights(base_costs, cfg.ess_ratio, cfg.lambda_min, cfg.lambda_max)
    target_ess = cfg.ess_ratio * len(base_costs)
    ess_ref = 1.0 / float(np.sum(w_ref * w_ref))
    np.testing.assert_allclose(ess_ref, target_ess, rtol=1e-9, atol=1e-9)

    # Pure positive scaling across 12 orders of magnitude: < 1e-12 invariance
    for a in (1e-6, 1e-3, 1.0, 1e3, 1e6):
        w, lam = _solve_rc_propess_weights(a * base_costs, cfg.ess_ratio, cfg.lambda_min, cfg.lambda_max)
        ess = 1.0 / float(np.sum(w * w))
        np.testing.assert_allclose(w, w_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lam, a * lam_ref, rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(ess, target_ess, rtol=1e-11, atol=1e-11)

    # Combined positive affine transform J' = a*J + b (well-conditioned in float64)
    for a, b in ((1e-3, -5.0), (1.0, -500.0), (1.0, 1e4), (1e3, 1e5), (1e6, -1e6)):
        w, lam = _solve_rc_propess_weights(a * base_costs + b, cfg.ess_ratio, cfg.lambda_min, cfg.lambda_max)
        ess = 1.0 / float(np.sum(w * w))
        np.testing.assert_allclose(w, w_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(lam, a * lam_ref, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(ess, target_ess, rtol=1e-9, atol=1e-9)

    # Tied minima where n_min >= target_ess: returns uniform over tied minima
    tied = np.array([3.0, 3.0, 3.0, 10.0, 20.0])
    w_tie, _ = _solve_rc_propess_weights(tied, 0.4, cfg.lambda_min, cfg.lambda_max)
    np.testing.assert_allclose(w_tie, [1/3, 1/3, 1/3, 0.0, 0.0], atol=1e-12)


def test_option_a_safety_veto_drift_default_api_and_eq52a():
    """Verify all Option-A safety fixes audited by Codex:
    (1) accepts_certified defaults to grid_obs_matched=False;
    (2) max_drift propagates cumulatively along backup trajectory nodes (rejects -0.085 drift probe);
    (3) obstacle_tube is subtracted in Tier-2 backup clearance;
    (4) corrected Eq. (5.2a) static_delayed_stop_distance matches exact ODE queue acceleration;
    (5) packet-age override, negative-control tag separation, and uncertifiable min-violation fallback."""
    from scale_free_nav import static_delayed_stop_distance
    from scale_free_nav.study.field_policy import (
        certify_final_candidate_tier2,
        verify_candidate_tier2,
    )
    from scale_free_nav.study.vor_network import UnifiedScaleFreeController

    fp = PolygonFootprint(box(-0.5, -0.25, 0.5, 0.25))
    drive = DimensionlessDrive(1.0, 4.0, 0.65, 3.0, 0.1, 0.1)

    # (1) Default grid_obs_matched=False catches obstacle missing from coarse field
    obs_coarse = Observation([[6.0, 0.0]], [0.5, 0.0], [5.0, 0.0], [[0.0, 0.0]], 0.025)
    obs_dense = Observation([[0.95, 0.0], [6.0, 0.0]], [0.5, 0.0], [5.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], 0.025)
    fld_c = viability_field(drive, fp, obs_coarse, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ok_def, why_def = accepts_certified(
        fld_c.channels, np.array([0.8, 0.0]), obs_dense, drive, fp,
        backup_raw=fld_c.backup_clearance, tier2=True,
    )
    assert not ok_def and why_def == "reject_tier2"

    # (2) Cumulative drift propagation rejects Codex's static drift counterexample
    obs_drift = Observation([[0.7, 0.0]], [0.0, 0.0], [4.0, 0.0], [[0.0, 0.0]], 0.025)
    ok_d0, m_d0, _ = verify_candidate_tier2(
        np.zeros(2), obs_drift, drive, fp, max_drift=0.0, horizon=0.8, terminal_hold=0.5,
    )
    ok_d2, m_d2, _ = verify_candidate_tier2(
        np.zeros(2), obs_drift, drive, fp, max_drift=0.2, horizon=0.8, terminal_hold=0.5,
    )
    assert ok_d0 and np.isclose(m_d0, 0.175, atol=1e-9)
    assert (not ok_d2) and np.isclose(m_d2, -0.085, atol=1e-9)

    # (3) obstacle_tube subtracted in Tier-2 and disables Tier-1
    obs_tube = Observation([[0.7, 0.0]], [0.0, 0.0], [4.0, 0.0], [[0.0, 0.0]], 0.025, obstacle_tube=[0.20])
    ok_tb, m_tb, _ = verify_candidate_tier2(
        np.zeros(2), obs_tube, drive, fp, horizon=0.8, terminal_hold=0.5,
    )
    assert (not ok_tb) and np.isclose(m_tb, -0.025, atol=1e-9)

    # (4) Corrected Eq. (5.2a) matches exact ODE integration of queued u=+1 over delay=0.2
    total_d, x_q, v_act = static_delayed_stop_distance(drive, v0=0.5, delay_star=0.2, queue_cmd=1.0)
    assert np.isclose(v_act, 0.930490422619822, atol=1e-12)
    assert np.isclose(x_q, 0.15570095773801781, atol=1e-12)
    assert np.isclose(total_d, 0.82496051665126, atol=1e-11)
    assert total_d > 0.55  # rejects the h=0.55 counterexample!
    # Cross-check with fine numerical stepping of DimensionlessDrive.step
    st = np.array([0.0, 0.0, 0.0, 0.5, 0.0])
    for _ in range(200):
        st = drive.step(st, np.array([1.0, 0.0]), 0.001)
    assert np.isclose(st[0], x_q, atol=1e-9) and np.isclose(st[3], v_act, atol=1e-9)
    for _ in range(5000):
        st = drive.step(st, np.array([0.0, 0.0]), 0.001)
    assert np.isclose(st[0], total_d, atol=1e-9)

    # (5) Uncertifiable surrounded state selects min-violation action & tags uncertified_event=True
    obs_trap = Observation(
        [[0.51, 0.0], [-0.51, 0.0], [0.0, 0.26], [0.0, -0.26]],
        [0.0, 0.0], [4.0, 0.0],
        [[0.0, 0.0]] * 4, 0.025,
    )
    u_mv, ok_mv, why_mv, src_mv, aud_mv = certify_final_candidate_tier2(
        [("bad_fwd", np.array([1.0, 0.0])), ("zero_brake", np.array([0.0, 0.0]))],
        obs_trap, drive, fp, min_linear_command=-1.0,
    )
    assert (not ok_mv) and why_mv == "uncertified_min_violation" and src_mv == "s2_uncertified"
    assert aud_mv["uncertified_event"] is True and aud_mv["veto_applied"] is True
    np.testing.assert_allclose(u_mv, [0.0, 0.0], atol=1e-12)

    # (6) Live obs_age_star overrides pre-filled field_kwargs['obs_packet_age']=0.0; magic not certified
    class ConstProp:
        vor_head = None
        def propose_chunk(self, *args, **kwargs):
            return np.tile(np.array([0.5, 0.0]), (8, 1)), None

    ctrl_magic = UnifiedScaleFreeController(ConstProp(), gate_mode="magic")
    fld_o = viability_field(drive, fp, obs_coarse, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ctrl_magic.act(
        dict(field=fld_o.channels, aux=None), drive, fp, obs_coarse,
        aspect=0.5, min_linear_command=0.0, prev_u=np.zeros(2), dt_star=0.15,
    )
    assert ctrl_magic.last_trace["final_cert_ok"] is False
    assert ctrl_magic.last_trace["final_cert_reason"] == "magic_heuristic"

    # Non-zero obs_age_star must reach Tier-2 even when field_kwargs sets obs_packet_age=0.0
    obs_dyn = Observation([[6.0, 0.0]], [0.3, 0.0], [8.0, 0.0], [[-0.5, 0.0]], 0.025)
    ctrl_age = UnifiedScaleFreeController(
        ConstProp(), gate_mode="tier1_tier2",
        field_kwargs={"backup_model": "full", "dyn_conformal_q": 1.0, "obs_packet_age": 0.0},
        use_s15_projection=False, use_occlusion_guard=False,
    )
    fld_d = viability_field(drive, fp, obs_dyn, grid_size=11, steps_per_phase=12, terminal_hold=0.5)
    ctrl_age.act(
        dict(field=fld_d.channels, aux=None, grid_obs_matched=True),
        drive, fp, obs_dyn, aspect=0.5, min_linear_command=0.0, prev_u=np.zeros(2),
        dt_star=0.15, obs_age_star=0.0,
    )
    assert ctrl_age.last_trace["s1_cert_ok"] is True
    ctrl_age.reset()
    ctrl_age.act(
        dict(field=fld_d.channels, aux=None, grid_obs_matched=True),
        drive, fp, obs_dyn, aspect=0.5, min_linear_command=0.0, prev_u=np.zeros(2),
        dt_star=0.15, obs_age_star=1.0,
    )
    assert ctrl_age.last_trace["s1_cert_ok"] is False
