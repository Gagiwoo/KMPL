"""Bounded acceptance tests for the endpoint-geofence rules of validation_r9."""
import json

import numpy as np
import pytest

from validation_r9 import engine
from algorithms.kinodynamic_planner import KinodynamicPlanner


@pytest.mark.parametrize("p, outside", [([0, 0, 0], False), ([250, 250, 80], False),
    ([125, 125, 40], False), ([np.nextafter(250., 0.), 1, 1], False),
    ([np.nextafter(250., np.inf), 1, 1], True), ([-1e-15, 1, 1], True), ([1, 1, 81], True)])
def test_closed_workspace(p, outside):
    assert engine.outside_workspace(p) is outside


@pytest.mark.parametrize("p", [[np.nan, 0, 0], [np.inf, 1, 1], [1, 2]])
def test_workspace_rejects_invalid(p):
    with pytest.raises(ValueError):
        engine.outside_workspace(p)


@pytest.mark.parametrize("dyn", engine.original.DYN_KEYS)
def test_crosspath_and_unclipped_endpoint(dyn):
    planner = engine.GeofencePlanner(dyn)
    p, v, d = np.array([249.9, 100., 40.]), np.array([10., 0, 0]), np.array([1., 0, 0])
    pp, pv = planner._rollout_step(p, v, d, planner.prm)
    ep, ev = planner.execution_step(p, v, d, planner.prm)
    np.testing.assert_array_equal(pp, ep)
    np.testing.assert_array_equal(pv, ev)
    assert ep[0] > 250
    np.testing.assert_array_equal(ep, p + ev * planner.prm["dt"])
    engine.validate_transition(p, v, ep, ev, planner.prm, dyn)
    with pytest.raises(RuntimeError, match="Position"):
        engine.validate_transition(p, v, np.minimum(ep, [250, 250, 80]), ev, planner.prm, dyn)


@pytest.mark.parametrize("dyn", engine.original.DYN_KEYS)
def test_interior_original_selection_with_corrected_transition(dyn):
    r9 = engine.GeofencePlanner(dyn)
    control = KinodynamicPlanner(engine.original.R_OBS, engine.original.R_DR, dyn_key=dyn)
    control._rollout_step = r9.execution_step
    p, v, goal = np.array([125., 125., 40.]), np.array([10., 0, 0]), np.array([160., 145., 40.])
    obstacles = np.array([[145., 120., 40.]])
    expected = control.plan(p, v, goal, obstacles)
    actual = r9.plan(p, v, goal, obstacles)
    np.testing.assert_array_equal(actual, expected)
    assert r9.last_diagnostics["prediction_boundary_candidates"] == 0


def test_all_failure_fallback_and_early_stop(monkeypatch):
    planner = engine.GeofencePlanner("R15")
    monkeypatch.setattr(planner, "_candidates", lambda g: [np.array([1., 0, 0]), np.array([1., 0, 0])])
    p, v, goal = np.array([249.9, 100., 40.]), np.array([10., 0, 0]), np.array([240., 100., 40.])
    actual = planner.plan(p, v, goal, np.empty((0, 3)))
    np.testing.assert_array_equal(actual, [1., 0, 0])
    assert planner.last_diagnostics["all_prediction_failure"] == 1
    assert planner.last_diagnostics["selected_prediction_boundary"] == 1
    assert planner.last_diagnostics["prediction_state_evaluations"] == 2


def test_safe_candidate_beats_boundary(monkeypatch):
    planner = engine.GeofencePlanner("holo")
    planner.prm["horizon"] = 20
    monkeypatch.setattr(planner, "_candidates", lambda g: [np.array([1., 0, 0]), np.array([-1., 0, 0])])
    actual = planner.plan(np.array([249.99, 100., 40.]), np.zeros(3), np.array([249., 100., 40.]), np.empty((0, 3)))
    np.testing.assert_array_equal(actual, [-1., 0, 0])
    assert planner.last_diagnostics["prediction_boundary_candidates"] == 1
    assert planner.last_diagnostics["selected_prediction_boundary"] == 0


def mock_scene(monkeypatch, starts, goals, velocity, obstacles=()):
    starts, goals, velocity = [np.asarray(a, dtype=float) for a in (starts, goals, velocity)]
    obs = np.asarray(obstacles, dtype=float).reshape(-1, 3)
    def make(*args, **kwargs):
        return (obs.copy(), starts.copy(), goals.copy(), velocity.copy(),
                dict(scene_start_fallback_count=0, scene_goal_fallback_count=0))
    monkeypatch.setattr(engine, "make_scene", make)
    monkeypatch.setattr(engine, "scene_diagnostics", lambda *args: dict(scene_valid=True))
    monkeypatch.setattr(engine.original.NH, "apf_dir", lambda p, g, o, *cfg: np.tile([1., 0, 0], (len(p), 1)))


def test_boundary_goal_priority_and_terminal_persistence(monkeypatch, tmp_path):
    mock_scene(monkeypatch, [[249.8, 10, 40], [10, 30, 40]],
               [[249.9, 10, 40], [200, 30, 40]], [[10, 0, 0], [10, 0, 0]])
    path = tmp_path / "trace.jsonl"
    result = engine.episode(0., 42, "R15", "reactive_tuned_fair", (1., 12.), 3, path)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert result["boundary_failure_count"] == 1
    assert result["reached_count"] == 0
    assert result["simultaneous_boundary_goal"] == 1
    assert result["active_uav_updates"] == 4
    assert result["outcomes"][0]["final_position"][0] > 250
    assert rows[1]["pos"][0] == rows[2]["pos"][0] == rows[3]["pos"][0]
    assert rows[1]["vel"][0] == rows[3]["vel"][0]
    assert result["timeout_count"] == 1
    assert result["episode_steps"] == 3


def test_contact_budget_goal_priority_and_executed_frames(monkeypatch):
    mock_scene(monkeypatch, [[10, 30, 40]], [[18.9, 30, 40]], [[10, 0, 0]], [[13, 30, 40]])
    result = engine.episode(0., 42, "R15", "reactive_tuned_fair", (1., 12.), 10)
    assert result["obstacle_budget_failure_count"] == 1
    assert result["simultaneous_contact_budget_goal"] == 1
    assert result["reached_count"] == 0
    assert result["obstacle_contact_steps"] == 4
    assert result["episode_steps"] == 4
    assert result["col_rate"] == 100.


def test_allowed_contact_goal_reaches(monkeypatch):
    mock_scene(monkeypatch, [[10, 30, 40]], [[12, 30, 40]], [[10, 0, 0]], [[13, 30, 40]])
    result = engine.episode(0., 42, "R15", "reactive_tuned_fair", (1., 12.), 5)
    assert result["reached_count"] == 1 and result["strict_count"] == 0
    assert result["episode_steps"] == 1


def test_boundary_priority_excludes_contact_and_peer(monkeypatch):
    mock_scene(monkeypatch, [[249.8, 30, 40], [249.7, 30, 40]],
               [[100, 30, 40], [100, 30, 40]], [[10, 0, 0], [10, 0, 0]], [[250, 30, 40]])
    result = engine.episode(0., 42, "R15", "reactive_tuned_fair", (1., 12.), 5)
    assert result["boundary_failure_count"] == 2
    assert result["obstacle_contact_steps"] == result["dd_col"] == 0


def test_failure_cannot_become_reached():
    assert engine.update_reached(np.array([True, False]), np.array([True, True]), np.array([False, True])).tolist() == [False, False]


@pytest.mark.parametrize("dyn", engine.original.DYN_KEYS)
@pytest.mark.parametrize("method", ["kmpl", "reactive_tuned_fair"])
def test_bounded_episode_invariants_repeatability(dyn, method):
    first = engine.episode(0.03, 42, dyn, method, (1., 12.), max_steps=2)
    second = engine.episode(0.03, 42, dyn, method, (1., 12.), max_steps=2)
    first.pop("elapsed_seconds"); second.pop("elapsed_seconds")
    assert first == second
    assert first["reached_count"] / 15 == first["fraction"]
    assert sum(first[k] for k in ("reached_count", "boundary_failure_count", "obstacle_budget_failure_count", "timeout_count")) == 15
    assert first["actual_turn_violation_steps"] == first["execution_clip_steps"] == 0
    assert first["max_displacement_residual_m"] == 0
    if dyn == "holo":
        assert first["initial_projected"] == 0


def test_geometry_rng_and_velocity_hashes():
    first = engine.episode(0.03, 42, "R15", "reactive_tuned_fair", (1., 12.), 1)
    holo = engine.episode(0.03, 42, "holo", "reactive_tuned_fair", (1., 12.), 1)
    rng = np.random.default_rng(42)
    obs = engine.original.p3d.generate_spheres_3d(0.03, rng)
    starts = engine.original.p3d.sample_positions_3d(rng, 15, obstacles=obs)
    goals = engine.original.p3d.sample_positions_3d(rng, 15, obstacles=obs)
    assert first["scene_geometry_sha256"] == engine.scene_sha256(obs, starts, goals, np.empty((0, 3)))
    assert first["scene_geometry_sha256"] == holo["scene_geometry_sha256"]
    assert first["initial_velocity_sha256"] != holo["initial_velocity_sha256"]


def test_runtime_rejects_invalid_dynamics():
    planner = engine.GeofencePlanner("R15")
    p, v = np.array([20., 30., 40.]), np.array([10., 0, 0])
    for nv in (np.array([np.nan, 0, 0]), np.array([11., 0, 0]), np.array([0., 10., 0]), np.array([9., 0, 4.])):
        with pytest.raises(RuntimeError):
            engine.validate_transition(p, v, p + nv * .1, nv, planner.prm, "R15")
