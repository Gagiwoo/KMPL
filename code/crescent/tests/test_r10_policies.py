"""validation_r10 policies: interface, equality with the original apf_dir, SurfaceAPF ladder, VFH+ 3D, KMPL variants."""
from pathlib import Path
import sys

import numpy as np
import pytest

CRESCENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CRESCENT))
sys.path.insert(0, str(CRESCENT / "scripts"))

from validation_r9.engine import GeofencePlanner, original
from validation_r9_aux.wall_apf import apf_dir_walls
from validation_r10 import policies as P
from validation_r10 import runner

NH = original.NH
WS = (float(original.WORLD_XY), float(original.WORLD_XY), float(original.WORLD_Z))
UPPER = np.array(WS)
R = float(original.R_OBS)


def prm_for(dyn):
    return dict(GeofencePlanner(dyn).prm)


def rand_state(rng, n_obs=40, margin=15.0):
    p = rng.uniform(margin, UPPER - margin)
    goal = rng.uniform(5.0, UPPER - 5.0)
    obs = rng.uniform(0.0, UPPER, size=(n_obs, 3))
    el = np.radians(rng.uniform(-10, 10)); az = rng.uniform(0, 2 * np.pi)
    v = 8.0 * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return p, v, goal, obs, np.full(n_obs, R)


def visible(p, obs, radii, reach=30.0):
    keep = np.linalg.norm(obs - p, axis=1) < reach
    return obs[keep], radii[keep]


def make_all(dyn):
    prm = prm_for(dyn)
    out = {
        "legacy_apf": P.build_policy("legacy_apf", dict(beta_mult=4.0, d_safe=12.0), dyn),
        "kmpl": P.build_policy("kmpl", {}, dyn),
        "kmpl_noboundary": P.build_policy("kmpl_noboundary", {}, dyn),
        "surface_apf": P.build_policy("surface_apf", dict(eta=64.0, rho0=6.4, kappa=1.0, k_wall=8.0), dyn),
        "vfh3d": P.build_policy("vfh3d", dict(tau_high=0.5, tau_ratio=0.6, margin=2.0, mu=(5.0, 2.0, 2.0)), dyn),
        "kmpl_k75": P.build_policy("kmpl_k75", {}, dyn),
    }
    if dyn != "holo":
        out["dwa"] = P.build_policy("dwa", dict(speeds=(6.0, 10.0)), dyn)
    return prm, out


@pytest.mark.parametrize("dyn", ["R15", "holo"])
def test_interface_conformance(dyn):
    prm, pols = make_all(dyn)
    rng = np.random.default_rng(3)
    goals = rng.uniform(5, UPPER - 5, size=(3, 3))
    assert set(P.POLICIES) == set(pols) | ({"dwa"} if dyn == "holo" else set())
    for name, pol in pols.items():
        assert pol.name == name
        pol.reset(3, goals, prm, WS)
        episodes = 1 if name.startswith("kmpl") else 4
        for k in range(episodes):
            p, v, goal, obs, radii = rand_state(rng)
            if not getattr(pol, "uses_all_obstacles", False):
                obs, radii = visible(p, obs, radii)
            d = pol.act(k % 3, p, v, goal, obs, radii)
            d = np.asarray(d)
            assert d.shape == (3,) and np.all(np.isfinite(d)), name
            assert abs(np.linalg.norm(d) - 1.0) < 1e-6, name
        d = pol.act(0, p, v, goal, np.empty((0, 3)), np.empty(0))
        assert np.all(np.isfinite(d)) and abs(np.linalg.norm(d) - 1) < 1e-6


def test_unknown_policy_and_kmpl_radius():
    with pytest.raises(KeyError):
        P.build_policy("nope", {}, "R15")
    pol = P.build_policy("kmpl", {}, "R15")
    pol.reset(1, np.zeros((1, 3)), prm_for("R15"), WS)
    with pytest.raises(NotImplementedError):
        pol.act(0, np.array([50., 50, 40]), np.array([8., 0, 0]), np.array([150., 50, 40]),
                np.array([[80., 50, 40]]), np.array([5.0]))


def test_legacy_apf_equals_apf_dir_rows():
    rng = np.random.default_rng(11)
    n, n_obs = 15, 60
    pos = rng.uniform(0, UPPER, size=(n, 3)); goals = rng.uniform(0, UPPER, size=(n, 3))
    obs = rng.uniform(0, UPPER, size=(n_obs, 3))
    for bm, ds in [(1.0, 12.0), (4.0, 12.0), (16.0, 30.0)]:
        ref = NH.apf_dir(pos, goals, obs, bm, ds)
        pol = P.LegacyAPF(bm, ds)
        pol.reset(n, goals, prm_for("R15"), WS)
        for i in range(n):
            got = pol.act(i, pos[i], np.zeros(3), goals[i], obs, np.full(n_obs, R))
            assert np.array_equal(got, ref[i])
    assert P.LegacyAPF.uses_all_obstacles is True


def test_surface_apf_ladder_a_equals_legacy_exactly():
    """Mode (a): center distance, apf_dir form, no wall, THETA rotation -> same ops, same order."""
    rng = np.random.default_rng(5)
    n_obs = 60
    count = 0
    for bm, ds in [(1.0, 12.0), (4.0, 12.0), (8.0, 20.0)]:
        pol = P.SurfaceAPF(eta=NH.BETA * bm, rho0=ds, k_rot=NH.THETA, k_wall=0.0, repulsion="center")
        pol.reset(1, np.zeros((1, 3)), prm_for("R15"), WS)
        for _ in range(60):
            pos = rng.uniform(0, UPPER); goal = rng.uniform(0, UPPER)
            obs = rng.uniform(0, UPPER, size=(n_obs, 3))
            obs[:6] = pos + rng.uniform(-ds, ds, size=(6, 3))
            ref = NH.apf_dir(pos[None], goal[None], obs, bm, ds)[0]
            got = pol.act(0, pos, np.zeros(3), goal, obs, np.full(n_obs, R))
            assert np.array_equal(got, ref)
            count += 1
    assert count == 180


def test_surface_apf_ladder_b_center_plus_wall_equals_wall_apf():
    rng = np.random.default_rng(6)
    n_obs = 50
    for bm, ds in [(4.0, 12.0), (16.0, 30.0)]:
        gain = 1.0
        pol = P.SurfaceAPF(eta=NH.BETA * bm, rho0=ds, k_rot=NH.THETA,
                           k_wall=NH.BETA * bm * gain, rho_wall=ds, repulsion="center")
        pol.reset(1, np.zeros((1, 3)), prm_for("R15"), WS)
        active = 0
        for _ in range(80):
            pos = rng.uniform(0, UPPER); goal = rng.uniform(1.5, UPPER - 1.5)
            pos[rng.integers(3)] = rng.uniform(0.5, 8.0)
            obs = rng.uniform(0, UPPER, size=(n_obs, 3))
            ref = apf_dir_walls(pos[None], goal[None], obs, bm, ds, gain)[0]
            got = pol.act(0, pos, np.zeros(3), goal, obs, np.full(n_obs, R))
            assert np.array_equal(got, ref)
            active += int(np.linalg.norm(pol.force_components(pos, goal, obs, np.full(n_obs, R))[4]) > 0)
        assert active > 10


def test_surface_apf_surface_mode_properties():
    bank = P.make_apf_bank()
    assert len(bank) == 180
    pos = np.array([100.0, 100.0, 40.0]); goal = np.array([200.0, 100.0, 40.0])
    obs = np.array([[100.0 + R + P.R_DR + 0.05, 100.0, 40.0]])
    dominating = 0
    for cfg in bank:
        pol = P.SurfaceAPF(cfg["eta"], cfg["rho0"], cfg["k_rot"], cfg["k_wall"])
        pol.reset(1, goal[None], prm_for("R15"), WS)
        _, attr, rep, _, _ = pol.force_components(pos, goal, obs, np.array([R]))
        dominating += int(np.linalg.norm(rep) > np.linalg.norm(attr))
        if cfg["rho0"] == min(P.APF_AXES["rho0"]) and cfg["eta"] == min(P.APF_AXES["eta"]):
            assert np.linalg.norm(rep) > 1.0
    assert dominating == len(bank)
    pol = P.SurfaceAPF(64.0, 10.0, 0.5, 0.0)
    pol.reset(1, goal[None], prm_for("R15"), WS)
    far = np.array([[100.0 + R + P.R_DR + 10.5, 100.0, 40.0]])
    assert np.linalg.norm(pol.force_components(pos, goal, far, np.array([R]))[2]) == 0.0
    obs2 = np.array([[100.0 + 14.0, 100.0, 40.0]])
    rep_big = np.linalg.norm(pol.force_components(pos, goal, obs2, np.array([8.0]))[2])
    rep_small = np.linalg.norm(pol.force_components(pos, goal, obs2, np.array([4.0]))[2])
    assert rep_big > rep_small


def test_surface_apf_bank_axes_and_edges():
    bank = P.make_apf_bank()
    ax = P.APF_AXES
    assert [len(ax[n]) for n in ("eta", "rho0", "kappa", "k_wall")] == [5, 3, 4, 3]
    assert ax["eta"] == (1.0, 8.0, 64.0, 512.0, 4096.0) and ax["kappa"] == (0.0, 1.0, 4.0, 16.0)
    assert ax["rho0"][0] == 2.0 and ax["rho0"][-1] == P.RHO_SENSE_CAP == 20.5
    assert 0.0 in ax["kappa"] and 0.0 in ax["k_wall"]
    assert len({c["idx"] for c in bank}) == len(bank) == 180
    assert all(c["rho_wall"] == 20.0 for c in bank)
    corner = [c for c in bank if c["idx"] == (4, 2, 3, 2)][0]
    assert {e for e, _ in P.edge_axes(corner, ax)} == {"eta", "rho0", "kappa", "k_wall"}
    off = [c for c in bank if c["idx"] == (1, 1, 0, 0)][0]
    assert P.edge_axes(off, ax) == []
    low = [c for c in bank if c["idx"] == (0, 0, 1, 1)][0]
    assert sorted(P.edge_axes(low, ax)) == [("eta", "lower"), ("rho0", "lower")]


def test_kappa_maps_to_k_rot_ratio():
    for cfg in P.make_apf_bank():
        assert cfg["k_rot"] == cfg["kappa"] * cfg["eta"]
        pol = P.build_policy("surface_apf", dict(eta=cfg["eta"], rho0=cfg["rho0"], kappa=cfg["kappa"],
                                                 k_wall=cfg["k_wall"]), "R15")
        assert pol.k_rot == cfg["kappa"] * cfg["eta"] and pol.rho_wall == 20.0
        assert pol.k_rot / pol.eta == cfg["kappa"]
        same = P.build_policy("surface_apf", cfg, "R15")
        assert same.k_rot == pol.k_rot
    with pytest.raises(ValueError):
        P.build_policy("surface_apf", dict(eta=8.0, rho0=2.0, kappa=1.0, k_rot=3.0, k_wall=0.0), "R15")
    pos = np.array([100.0, 100.0, 40.0]); goal = np.array([200.0, 100.0, 40.0])
    obs = np.array([[118.0, 103.0, 40.0]]); rad = np.array([R])
    rot = {}
    for kap in (1.0, 4.0):
        pol = P.build_policy("surface_apf", dict(eta=64.0, rho0=20.5, kappa=kap, k_wall=0.0), "R15")
        pol.reset(1, goal[None], prm_for("R15"), WS)
        rot[kap] = np.linalg.norm(pol.force_components(pos, goal, obs, rad)[3])
    assert abs(rot[4.0] / rot[1.0] - 4.0) < 1e-9


def test_runner_accepts_bank_axes_and_policies_build():
    for axes in (P.APF_AXES, P.VFH_AXES):
        cfgs = runner.bank_configs(axes)
        assert len({tuple(sorted(c["params"].items())) for c in cfgs}) == len(cfgs)
        name = "surface_apf" if axes is P.APF_AXES else "vfh3d"
        for c in (cfgs[0], cfgs[len(cfgs) // 2], cfgs[-1]):
            pol = P.build_policy(name, c["params"], "R15")
            assert pol.name == name
            json_roundtrip = __import__("json").loads(__import__("json").dumps(c["params"]))
            assert json_roundtrip == c["params"]
    assert len(runner.bank_configs(P.APF_AXES)) == 180
    assert len(runner.bank_configs(P.VFH_AXES)) == len(P.make_vfh_bank())


def test_edge_axes_unified():
    ax = P.VFH_AXES
    p = dict(tau_high=0.8, tau_ratio=0.5, margin=0.0, mu_idx=1, turn_mask="off")
    assert sorted(P.edge_axes(p, ax)) == [("tau_high", "upper"), ("tau_ratio", "lower")]
    assert P.edge_axes(dict(p, margin=8.0), ax) == [("margin", "upper"), ("tau_high", "upper"), ("tau_ratio", "lower")] or         sorted(P.edge_axes(dict(p, margin=8.0), ax)) == [("margin", "upper"), ("tau_high", "upper"), ("tau_ratio", "lower")]
    inner = dict(tau_high=0.25, tau_ratio=0.8, margin=3.0, mu_idx=0, turn_mask="horizontal")
    assert P.edge_axes(inner, ax) == [("tau_ratio", "upper")]
    assert P.edge_axes(dict(eta=8.0, rho0=2.0, kappa=0.0, k_wall=0.0), P.APF_AXES) == [("rho0", "lower")]
    assert P.edge_axes(dict(eta=4096.0, rho0=6.4, kappa=16.0, k_wall=64.0), P.APF_AXES) == [
        ("eta", "upper"), ("kappa", "upper"), ("k_wall", "upper")]
    for c in P.make_apf_bank()[::17]:
        params = {n: c[n] for n in ("eta", "rho0", "kappa", "k_wall")}
        assert P.edge_axes(c, P.APF_AXES) == P.edge_axes(params, P.APF_AXES)


def test_wall_zero_when_kwall_zero_and_goal_near_face_not_blocked():
    rng = np.random.default_rng(8)
    pos = np.array([50.0, 50.0, 0.5]); goal = np.array([150.0, 50.0, 40.0])
    p0 = P.SurfaceAPF(64.0, 14.7, 0.5, 0.0)
    p0.reset(1, goal[None], prm_for("R15"), WS)
    assert np.all(p0.force_components(pos, goal, np.empty((0, 3)), np.empty(0))[4] == 0.0)
    p1 = P.SurfaceAPF(64.0, 14.7, 0.5, 8.0)
    p1.reset(1, goal[None], prm_for("R15"), WS)
    w = p1.force_components(pos, goal, np.empty((0, 3)), np.empty(0))[4]
    assert w[2] > 0 and w[0] == 0 and w[1] == 0
    goal_low = np.array([150.0, 50.0, 1.5])
    pos3 = np.array([50.0, 50.0, 3.0])
    assert np.all(p1.force_components(pos3, goal_low, np.empty((0, 3)), np.empty(0))[4] == 0.0)
    d = p1.act(0, pos3, np.zeros(3), goal_low, np.empty((0, 3)), np.empty(0))
    ref = (goal_low - pos3) / np.linalg.norm(goal_low - pos3)
    assert np.allclose(d, ref, atol=1e-6)
    pos4 = np.array([50.0, 50.0, 1.0])
    assert p1.force_components(pos4, goal_low, np.empty((0, 3)), np.empty(0))[4][2] > 0
    w_top = p1.force_components(np.array([50.0, 50.0, 79.5]), np.array([150.0, 50.0, 40.0]),
                                np.empty((0, 3)), np.empty(0))[4]
    assert w_top[2] < 0


def vfh(dyn="R15", **kw):
    pol = P.VFHPlus3D(dyn, **kw)
    pol.reset(3, np.zeros((3, 3)), prm_for(dyn), WS)
    return pol


def test_vfh_no_obstacles_returns_goal_direction():
    pol = vfh("R15")
    pos = np.array([60.0, 100.0, 40.0]); goal = np.array([200.0, 100.0, 40.0])
    d = pol.act(0, pos, np.array([9.0, 0.0, 0.0]), goal, np.empty((0, 3)), np.empty(0))
    assert np.degrees(np.arccos(np.clip(d @ np.array([1.0, 0, 0]), -1, 1))) < 5.0
    goal2 = np.array([160.0, 160.0, 50.0])
    g = (goal2 - pos) / np.linalg.norm(goal2 - pos)
    d2 = pol.act(1, pos, g * 9.0, goal2, np.empty((0, 3)), np.empty(0))
    assert np.degrees(np.arccos(np.clip(d2 @ g, -1, 1))) < 5.0


def test_vfh_climb_limit_and_masked_rows():
    pol = vfh("R15")
    pos = np.array([100.0, 100.0, 20.0]); goal = np.array([105.0, 100.0, 75.0])
    d = pol.act(0, pos, np.array([9.0, 0.0, 0.0]), goal, np.empty((0, 3)), np.empty(0))
    assert np.degrees(np.arcsin(d[2])) <= 15.0 + 1e-6
    assert np.all(np.abs(pol.last_info["rows_el"]) <= 15.0)
    rng = np.random.default_rng(1)
    for _ in range(20):
        p, v, g, o, r = rand_state(rng)
        o, r = visible(p, o, r)
        dd = pol.act(1, p, v, g, o, r)
        assert np.degrees(np.arcsin(dd[2])) <= 15.0 + 1e-6
    ph = vfh("holo")
    dh = ph.act(0, pos, np.array([9.0, 0.0, 0.0]), goal, np.empty((0, 3)), np.empty(0))
    assert np.degrees(np.arcsin(dh[2])) > 60.0
    assert ph.last_info["turn_ok"].all()


def test_vfh_turning_mask_blocks_sector():
    pos = np.array([100.0, 100.0, 40.0]); vel = np.array([10.0, 0.0, 0.0])
    goal = np.array([200.0, 160.0, 40.0])
    obs = np.array([[120.0, 115.0, 40.0]]); radii = np.array([R])
    pol = vfh("R15", margin=0.0)
    pol.act(0, pos, vel, goal, obs, radii)
    info = pol.last_info
    phi_r, phi_l = info["limits"]
    assert 0.0 <= phi_l < 40.0 and phi_r == -180.0
    az_rel = (pol.az_c - 0.0 + 180.0) % 360.0 - 180.0
    k = int(np.argmin(np.abs(az_rel - 90.0)))
    r_mid = len(pol.rows) // 2
    assert not info["binary"][r_mid, k]
    assert not info["turn_ok"][r_mid, k]
    assert not info["free"][r_mid, k]
    kr = int(np.argmin(np.abs(az_rel + 90.0)))
    assert info["turn_ok"][r_mid, kr]
    ph = vfh("holo", margin=0.0)
    ph.act(0, pos, vel, goal, obs, radii)
    assert ph.last_info["turn_ok"].all()


def test_vfh_turn_mask_option_and_validation():
    assert vfh("R15").turn_mode == "horizontal" and vfh("holo").turn_mode == "off"
    assert vfh("R15", turn_mask="off").turn_mask is False
    assert vfh("R15", turn_mask=False).turn_mode == "off"
    with pytest.raises(ValueError):
        P.VFHPlus3D("R15", turn_mask="3d")
    with pytest.raises(ValueError):
        P.VFHPlus3D("R15", fallback_rule="x")
    pos = np.array([100.0, 100.0, 40.0]); vel = np.array([10.0, 0.0, 0.0])
    obs = np.array([[120.0, 115.0, 40.0]]); rad = np.array([R])
    off = vfh("R15", margin=0.0, turn_mask="off")
    off.act(0, pos, vel, np.array([200.0, 160.0, 40.0]), obs, rad)
    assert off.last_info["limits"] == (-180.0, 180.0) and off.last_info["turn_ok"].all()


def test_vfh_turn_mask_horizontal_cross_section():
    """Only |dz| < r_inf blocks a turning side, with effective radius sqrt(r_inf^2 - dz^2)."""
    pos = np.array([100.0, 100.0, 40.0]); vel = np.array([10.0, 0.0, 0.0]); goal = np.array([200.0, 160.0, 40.0])
    r_inf = R + P.R_DR + 0.0
    rel = np.array([20.0, 15.0])
    alpha = np.degrees(np.arctan2(rel[1], rel[0])); dh = np.linalg.norm(rel)

    def limits(dz, **kw):
        pol = vfh("R15", margin=0.0, wall_arc=False, **kw)
        pol.act(0, pos, vel, goal, np.array([[120.0, 115.0, 40.0 + dz]]), np.array([R]))
        return pol.last_info["limits"]
    eps0 = np.degrees(np.arcsin(r_inf / dh))
    assert abs(limits(0.0)[1] - max(alpha - eps0, 0.0)) < 1e-9
    dz = 6.0
    r_h = np.sqrt(r_inf ** 2 - dz ** 2)
    eps1 = np.degrees(np.arcsin(r_h / dh))
    assert eps1 < eps0
    assert abs(limits(dz)[1] - max(alpha - eps1, 0.0)) < 1e-9 and limits(dz)[1] > limits(0.0)[1]
    assert abs(limits(-dz)[1] - limits(dz)[1]) < 1e-9
    assert limits(r_inf + 0.5)[1] == 180.0 and limits(-(r_inf + 0.5))[0] == -180.0


def test_vfh_wall_arc_limits_turn():
    """Minimum-radius arc reaching a side face caps phi_l / phi_r; heading away from walls gives no cap."""
    vel = np.array([10.0, 0.0, 0.0]); goal = np.array([200.0, 100.0, 40.0])
    rmin = 10.0 ** 2 / (P.G * np.tan(np.radians(35.0)))
    pos = np.array([100.0, 10.0, 40.0])
    pol = vfh("R15", wall_arc=True)
    pol.act(0, pos, vel, goal, np.empty((0, 3)), np.empty(0))
    phi_r, phi_l = pol.last_info["limits"]
    assert phi_l == 180.0
    theta_star = np.degrees(np.arccos(1.0 - (10.0 - 1.0) / rmin))
    assert abs(phi_r + (theta_star - 1.0)) <= 1.0 + 1e-9, (phi_r, theta_star)
    az_rel = (pol.az_c + 180.0) % 360.0 - 180.0
    k_block = int(np.argmin(np.abs(az_rel + 120.0)))
    assert not pol.last_info["turn_ok"][len(pol.rows) // 2, k_block]
    nowall = vfh("R15", wall_arc=False)
    nowall.act(0, pos, vel, goal, np.empty((0, 3)), np.empty(0))
    assert nowall.last_info["limits"] == (-180.0, 180.0)
    mid = vfh("R15", wall_arc=True)
    mid.act(0, np.array([100.0, 100.0, 40.0]), vel, goal, np.empty((0, 3)), np.empty(0))
    assert mid.last_info["limits"] == (-180.0, 180.0)
    corner = vfh("R15", wall_arc=True)
    d = corner.act(0, np.array([4.0, 4.0, 40.0]), np.array([-7.0, -7.0, 0.0]), np.array([150.0, 150.0, 40.0]),
                   np.empty((0, 3)), np.empty(0))
    assert abs(np.linalg.norm(d) - 1.0) < 1e-9 and np.all(np.isfinite(d))
    lo, hi = corner.last_info["limits"]
    assert lo <= 0.0 <= hi and hi - lo < 360.0


def test_vfh_fallback_rule_respects_turn_limits():
    pos = np.array([100.0, 100.0, 40.0]); vel = np.array([10.0, 0.0, 0.0]); goal = np.array([200.0, 100.0, 40.0])
    ring = np.array([[100 + 14 * np.cos(a) * np.cos(b), 100 + 14 * np.sin(a) * np.cos(b), 40 + 14 * np.sin(b)]
                     for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) for b in (-0.6, 0.0, 0.6)])
    for rule in ("bounds", "turn"):
        pol = vfh("R15", margin=0.0, tau_high=0.05, tau_ratio=0.5, fallback_rule=rule)
        d = pol.act(0, pos, vel, goal, ring, np.full(len(ring), R))
        assert pol.last_info["fallback"] is True and abs(np.linalg.norm(d) - 1) < 1e-9
    pol = vfh("R15", margin=0.0, tau_high=0.05, tau_ratio=0.5, fallback_rule="turn", wall_arc=True)
    p = np.array([100.0, 8.0, 40.0])
    ring2 = ring - np.array([0.0, 92.0, 0.0])
    d = pol.act(0, p, vel, goal, ring2, np.full(len(ring2), R))
    info = pol.last_info
    if info["fallback"] and info["turn_ok"].any():
        az = np.degrees(np.arctan2(d[1], d[0]))
        phi_r, phi_l = info["limits"]
        assert phi_r - 5.0 <= az <= phi_l + 5.0


def test_vfh_magnitude_reference_distinct_blocking_distances():
    """mag_ref = 20.5 m: every visible surface distance (<= 20.5) has m >= 0, tau_high maps to distinct distances."""
    assert P.VFHPlus3D("R15").mag_ref == P.RHO_SENSE_CAP == 20.5
    dist = [20.5 * np.sqrt(1.0 - t) for t in P.VFH_AXES["tau_high"]]
    assert len({round(x, 6) for x in dist}) == len(dist) and max(dist) <= 20.5
    pol = vfh("R15", margin=0.0)
    for surf in (20.4, 10.0, 0.0):
        o = np.array([[100.0 + R + P.R_DR + surf, 100.0, 40.0]])
        H = pol._primary(np.array([100.0, 100.0, 40.0]), o, np.array([R]))
        assert abs(H.max() - (1.0 - (surf / 20.5) ** 2)) < 1e-9
    H = pol._primary(np.array([100.0, 100.0, 40.0]), np.array([[100.0 + R + P.R_DR + 20.4, 100.0, 40.0]]), np.array([R]))
    assert H.max() < 0.01


def test_vfh_per_uav_state_independence():
    pos0 = np.array([100.0, 100.0, 40.0]); vel0 = np.array([10.0, 0.0, 0.0])
    goal0 = np.array([200.0, 100.0, 40.0])
    obs0 = np.array([[124.0, 100.0, 40.0]]); r0 = np.array([R])
    pos1 = np.array([60.0, 60.0, 30.0]); vel1 = np.array([0.0, 9.0, 0.0])
    goal1 = np.array([60.0, 180.0, 30.0])
    fresh = vfh("R15", tau_high=0.4, tau_ratio=0.5)
    ref1 = fresh.act(1, pos1, vel1, goal1, np.empty((0, 3)), np.empty(0)).copy()
    mixed = vfh("R15", tau_high=0.4, tau_ratio=0.5)
    out0 = mixed.act(0, pos0, vel0, goal0, obs0, r0)
    out1 = mixed.act(1, pos1, vel1, goal1, np.empty((0, 3)), np.empty(0))
    assert np.array_equal(out1, ref1)
    assert mixed.binary[0] is not None and mixed.binary[0].any()
    assert mixed.binary[1] is not None and not mixed.binary[1].any()
    assert mixed.binary[2] is None and mixed.prev_dir[2] is None
    assert not np.array_equal(out0, out1)
    pol = vfh("R15", tau_high=0.9, tau_ratio=0.1)
    pol.act(0, pos0, vel0, goal0, np.array([[115.0, 100.0, 40.0]]), r0)
    blocked_close = pol.binary[0].copy()
    assert blocked_close.any()
    pol.act(0, pos0, vel0, goal0, np.array([[126.0, 100.0, 40.0]]), r0)
    H = pol.last_info["H"]
    between = (H >= pol.tau_low) & (H <= pol.tau_high) & (H > 0)
    assert (between & blocked_close).any()
    assert np.array_equal(pol.binary[0], np.where(H > pol.tau_high, True, np.where(H < pol.tau_low, False, blocked_close)))
    assert pol.binary[0][between & blocked_close].all()
    pol.act(0, pos0, vel0, goal0, np.empty((0, 3)), np.empty(0))
    assert not pol.binary[0].any()


def test_vfh_workspace_mask_and_bank():
    pol = vfh("R15")
    pos = np.array([100.0, 100.0, 3.0]); goal = np.array([200.0, 100.0, 3.0])
    pol.act(0, pos, np.array([10.0, 0.0, 0.0]), goal, np.empty((0, 3)), np.empty(0))
    info = pol.last_info
    rows_el = info["rows_el"]
    assert not info["bound_ok"][np.argmin(np.abs(rows_el + 12.5))].any()
    assert info["bound_ok"][np.argmin(np.abs(rows_el - 2.5))].any()
    bank = P.make_vfh_bank()
    assert len(bank) == 96 and len({c["idx"] for c in bank}) == 96
    assert all(c["mu"][0] > c["mu"][1] + c["mu"][2] for c in bank)
    assert {c["turn_mask"] for c in bank} == {"horizontal", "off"}
    with pytest.raises(ValueError):
        P.VFHPlus3D("R15", mu=(3.0, 2.0, 2.0))
    pol2 = vfh("R15", margin=0.0, tau_high=0.05, tau_ratio=0.5)
    p = np.array([100.0, 100.0, 40.0])
    ring = np.array([[100 + 14 * np.cos(a) * np.cos(b), 100 + 14 * np.sin(a) * np.cos(b), 40 + 14 * np.sin(b)]
                     for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) for b in (-0.6, 0.0, 0.6)])
    d = pol2.act(0, p, np.array([10.0, 0, 0]), np.array([200.0, 100, 40]), ring, np.full(len(ring), R))
    assert np.all(np.isfinite(d)) and abs(np.linalg.norm(d) - 1) < 1e-9
    assert pol2.last_info["fallback"] is True


def test_kmpl_rsense_30_equals_none():
    """Rollouts reach at most 20 m and contact needs center distance < 9.5 m, so 30 m changes nothing."""
    rng = np.random.default_rng(21)
    prm = prm_for("R15")
    pa = P.KMPLPolicy("R15", r_sense=None); pb = P.KMPLPolicy("R15", r_sense=30.0)
    for pol in (pa, pb):
        pol.reset(1, np.zeros((1, 3)), prm, WS)
    outs = []
    for k in range(3):
        p = np.array([100.0, 100.0, 40.0]) + rng.uniform(-10, 10, 3)
        v = np.array([8.0, 3.0, 0.5]); v = v / np.linalg.norm(v) * 8.0
        goal = np.array([200.0, 130.0, 45.0])
        near = p + np.array([[22.0, 4.0, 0.0], [12.0, -8.0, 1.0]])
        far = p + rng.uniform(31.0, 70.0, size=(8, 3)) * rng.choice([-1, 1], size=(8, 3))
        obs = np.vstack([near, far]); rad = np.full(len(obs), R)
        da = pa.act(0, p, v, goal, obs, rad); db = pb.act(0, p, v, goal, obs, rad)
        assert np.array_equal(da, db)
        keep = np.linalg.norm(obs - p, axis=1) < 30.0
        dc = pa.act(0, p, v, goal, obs[keep], rad[keep])
        assert np.array_equal(da, dc)
        outs.append(da)
    assert len({tuple(o) for o in outs}) >= 2


def test_kmpl_noboundary_differs_only_at_workspace_exit():
    prm = prm_for("R15")
    kb = P.KMPLPolicy("R15", r_sense=30.0, boundary_prediction=True)
    kn = P.KMPLPolicy("R15", r_sense=30.0, boundary_prediction=False)
    for pol in (kb, kn):
        pol.reset(1, np.zeros((1, 3)), prm, WS)
    obs = np.array([[150.0, 130.0, 40.0]]); rad = np.array([R])
    p = np.array([100.0, 100.0, 40.0]); v = np.array([9.0, 1.0, 0.0]); goal = np.array([180.0, 120.0, 42.0])
    assert np.array_equal(kb.act(0, p, v, goal, obs, rad), kn.act(0, p, v, goal, obs, rad))
    assert kb.last_diagnostics["prediction_boundary_candidates"] == 0
    p2 = np.array([100.0, 100.0, 77.0]); v2 = np.array([9.0, 0.0, 2.3])
    goal2 = np.array([100.0, 100.0 + 120.0, 79.5])
    d_b = kb.act(0, p2, v2, goal2, np.empty((0, 3)), np.empty(0))
    d_n = kn.act(0, p2, v2, goal2, np.empty((0, 3)), np.empty(0))
    assert kb.last_diagnostics["prediction_boundary_candidates"] > 0
    assert kn.last_diagnostics["prediction_boundary_candidates"] == 0
    assert not np.array_equal(d_b, d_n)


def test_vfh_holo_turn_mask_forced_off():
    """Holonomic vehicles have no turning radius; an explicit 'horizontal' must not enable the mask."""
    pol = P.VFHPlus3D("holo", turn_mask="horizontal")
    assert pol.turn_mode == "off" and pol.turn_mask is False


def test_vfh_wall_mode_validation_and_default():
    with pytest.raises(ValueError):
        P.VFHPlus3D("R15", wall_mode="box")
    assert P.VFHPlus3D("R15").wall_mode == "legacy"


def test_vfh_wall_mode_arc_inert_without_turning_knowledge():
    """arc applies only with turn_mask='horizontal': turn_mask='off' and holo give identical commands."""
    rng = np.random.default_rng(7)
    for dyn, kw in (("R30", dict(turn_mask="off")), ("holo", {})):
        a, b = vfh(dyn, **kw), vfh(dyn, wall_mode="arc", **kw)
        for _ in range(60):
            p, v, goal, obs, radii = rand_state(rng, margin=1.0)
            o, r = visible(p, obs, radii)
            assert np.array_equal(a.act(0, p, v, goal, o, r), b.act(0, p, v, goal, o, r))


def _brute_arc_mask(pol, p, v, goal, prm):
    """Per cell, hold the cell as the command and step the transition the engine executes."""
    step = GeofencePlanner(pol.dyn_key).execution_step
    s = max(float(np.linalg.norm(v)), pol.v_min)
    L = pol.window
    if pol.wall_window == "pi_rmin":
        L = max(L, np.pi * pol.v_max ** 2 / (P.G * np.tan(np.radians(pol.phi_deg))))
    T = int(np.ceil(L / (s * pol.dt)))
    ok = np.ones(len(pol.flat), dtype=bool)
    for k, u in enumerate(pol.flat):
        q, w = p.copy(), v.copy()
        for _ in range(T):
            q, w = step(q, w, u, prm)
            if np.any(q < 0.0) or np.any(q > pol.bounds):
                ok[k] = False
                break
            if np.linalg.norm(q - goal) < original.GOAL_RADIUS:
                break
    return ok.reshape(len(pol.rows), pol.n_az)


@pytest.mark.parametrize("ww", ["window", "pi_rmin"])
@pytest.mark.parametrize("dyn", ["R7.5", "R15", "R30"])
def test_vfh_arc_mask_matches_engine_dynamics(dyn, ww):
    """The arc mask equals a brute-force projection through the engine step near side walls and the floor."""
    prm = prm_for(dyn)
    pol = vfh(dyn, wall_mode="arc", wall_window=ww)
    el = np.radians(-15.0)
    states = [
        (np.array([100.0, 12.0, 40.0]), np.array([10.0, 0.0, 0.0]), np.array([200.0, 100.0, 40.0])),
        (np.array([120.0, 120.0, 3.0]), 10.0 * np.array([np.cos(el), 0.0, np.sin(el)]), np.array([200.0, 120.0, 10.0])),
        (np.array([240.0, 240.0, 76.0]), np.array([7.0, 7.0, 0.0]), np.array([30.0, 30.0, 40.0])),
        (np.array([20.0, 125.0, 40.0]), np.array([-10.0, 0.0, 0.0]), np.array([12.0, 125.0, 40.0])),
    ]
    for p, v, goal in states:
        mask, clear = pol._bound_ok_arc(p, v / np.linalg.norm(v), float(np.linalg.norm(v)), goal)
        brute = _brute_arc_mask(pol, p, v, goal, prm)
        assert np.array_equal(mask, brute), (p, int((mask != brute).sum()))
    p, v, goal = states[1]
    assert not pol._bound_ok_arc(p, v / 10.0, 10.0, goal)[0].all()
    assert pol._bound_ok_arc(np.array([125.0, 125.0, 40.0]), np.array([1.0, 0.0, 0.0]), 10.0,
                             np.array([200.0, 125.0, 40.0]))[0].all()
