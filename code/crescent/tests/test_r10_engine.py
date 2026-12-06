"""Equality of the validation_r10 engine with the validation_r9 engine, plus runner end-to-end and tuning selection tests."""
import json

import numpy as np
import pytest

from validation_r8.engine import make_scene
from validation_r9 import engine as r9
from validation_r10 import engine as r10
from validation_r10 import runner, scenes
from validation_r10.scenes import Scene
from tests.r10_stubs import GoalStub, LegacyAPFStub, RecordingStub

APF_CFG = (4.0, 25.0)


def legacy_scene(gamma, seed):
    obstacles, pos, goals, vel = make_scene(gamma, seed)
    return Scene(obstacles, np.full(len(obstacles), r9.original.R_OBS), pos, goals, vel,
                 gamma=gamma, seed=seed)


@pytest.mark.parametrize("dyn, gamma, seed", [("R15", 0.20, 42), ("holo", 0.10, 7), ("R30", 0.06, 123),
                                              ("R7.5", 0.15, 1)])
def test_engine_parity_with_r9_apf(dyn, gamma, seed):
    ref = r9.episode(gamma, seed, dyn, "reactive_tuned_fair", APF_CFG)
    new = r10.episode_r10(legacy_scene(gamma, seed), dyn, LegacyAPFStub(*APF_CFG))
    assert new["initial_scene_sha256"] == ref["initial_scene_sha256"]
    for a, b in zip(ref["outcomes"], new["outcomes"]):
        assert a["outcome"] == b["outcome"]
        assert a["obstacle_contacts"] == b["obstacle_contacts"]
        assert a["terminal_step"] == b["terminal_step"]
        assert a["final_position"] == b["final_position"]
        assert a["final_velocity"] == b["final_velocity"]
    for key in ("fraction", "strict", "dd_col", "obstacle_contact_steps", "episode_steps",
                "boundary_failure_count", "obstacle_budget_failure_count", "timeout_count",
                "active_uav_updates", "simultaneous_failure_goal"):
        assert ref[key] == new[key], key
    assert new["reached_first_contact_count"] == ref["strict_count"]


def test_visibility_filter_and_per_obstacle_radius():
    obstacles = np.array([[100., 100., 40.], [129., 100., 40.], [131., 100., 40.], [100., 129., 40.]])
    start = np.array([[100., 100., 40.]]) + np.array([[0., 0., 0.]])
    scene = Scene(obstacles[1:], np.array([8., 8., 20.]), start, np.array([[100., 100., 60.]]),
                  np.array([[0., 0., 10.]]))
    stub = RecordingStub()
    r10.episode_r10(scene, "R15", stub, max_steps=1, sense_radius=30.0)
    _, p, seen, radii = stub.seen[0]
    np.testing.assert_array_equal(seen, obstacles[[1, 3]])
    np.testing.assert_array_equal(radii, [8., 20.])
    assert not getattr(RecordingStub, "uses_all_obstacles", False)


def test_contact_uses_per_obstacle_radius():
    start = np.array([[50., 50., 40.]])
    scene = Scene(np.array([[58., 50., 50.]]), np.array([14.]), start, np.array([[50., 50., 60.]]),
                  np.array([[0., 0., 10.]]))
    out = r10.episode_r10(scene, "holo", GoalStub(), max_steps=40)
    assert out["outcomes"][0]["obstacle_contacts"] > 0
    assert out["outcomes"][0]["first_contact_step"] >= 1
    small = Scene(np.array([[58., 50., 50.]]), np.array([4.]), start, np.array([[50., 50., 60.]]),
                  np.array([[0., 0., 10.]]))
    out2 = r10.episode_r10(small, "holo", GoalStub(), max_steps=40)
    assert out2["outcomes"][0]["obstacle_contacts"] == 0


def test_policy_must_return_finite_direction():
    class Bad(GoalStub):
        def act(self, *a):
            return np.array([np.nan, 0, 0])
    with pytest.raises(RuntimeError, match="malformed"):
        r10.episode_r10(scenes.make_scene_r10(0.0, 1, "inside"), "R15", Bad(), max_steps=2)


def test_scene_episode_reproducible():
    s = scenes.make_scene_r10(0.03, 5, "inside")
    a = r10.episode_r10(s, "R15", GoalStub(), max_steps=60)
    b = r10.episode_r10(scenes.make_scene_r10(0.03, 5, "inside"), "R15", GoalStub(), max_steps=60)
    a.pop("elapsed_seconds"), b.pop("elapsed_seconds")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def tiny_plan():
    return dict(name="tiny", max_steps=30, sense_radius=30.0, stages=[dict(
        stage="smoke", method="tests.r10_stubs:GoalStub",
        cfgs=[dict(cfg_id="a", params={"x": 1}), dict(cfg_id="b", params={"x": 2})],
        dyn=["R15"], gamma=[0.0, 0.03], seeds=[1, 2], mission_sets=["inside"])])


def test_runner_end_to_end_and_resume(tmp_path):
    plan = tiny_plan()
    st = runner.run_plan(plan, tmp_path, workers=2)
    assert st["total"] == 8 and st["done"] == 8 and st["failed"] == 0
    files = sorted(p.name for p in (tmp_path / "records").glob("*.json"))
    assert len(files) == 8
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["git_commit"]) == 40 and manifest["seeds"] == [1, 2]
    assert "validation_r10/engine.py" in manifest["source_sha256"] and "validation_r9/engine.py" in manifest["source_sha256"] and manifest["densities"] == [0.0, 0.03]
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "records").glob("*.json")}
    st2 = runner.run_plan(plan, tmp_path, workers=2)
    assert st2["skipped_existing"] == 8 and st2["done"] == 0
    after = {p: p.stat().st_mtime_ns for p in (tmp_path / "records").glob("*.json")}
    assert before == after
    final = json.loads((tmp_path / "status.json").read_text())
    assert final["final"] is True
    assert not list((tmp_path / "records").glob("*.tmp*"))
    victim = tmp_path / "records" / files[0]
    old = json.loads(victim.read_text())
    victim.unlink()
    runner.run_plan(plan, tmp_path, workers=1)
    new = json.loads(victim.read_text())
    old["result"].pop("elapsed_seconds"), new["result"].pop("elapsed_seconds")
    assert old == new


def test_runner_reports_failures(tmp_path):
    plan = tiny_plan()
    plan["stages"][0]["method"] = "tests.r10_stubs:Missing"
    with pytest.raises(RuntimeError, match="jobs failed"):
        runner.run_plan(plan, tmp_path, workers=1)
    assert list((tmp_path / "errors").glob("*.txt"))


BANK = {"beta": [1., 2., 4.], "d_safe": [12., 25.], "wall": [0.0]}


PARAMS = {c["cfg_id"]: c["params"] for c in runner.bank_configs(BANK)}


def rec(cfg_id, dyn, gamma, seed, reached, contacts, dist):
    return dict(key=dict(stage="tune", method="m", cfg_id=cfg_id, dyn=dyn, gamma=gamma, seed=seed,
                         mission_set="inside"), params=PARAMS[cfg_id],
                result=dict(reached_first_contact_count=reached, obstacle_contact_steps=contacts,
                            final_distance_sum=dist, n_uav=15))


def test_tuning_selection_tiebreaks_and_edges():
    cfgs = runner.bank_configs(BANK)
    assert len(cfgs) == 6 and cfgs[0]["cfg_id"] == "c00000"
    by = {(c["params"]["beta"], c["params"]["d_safe"]): c["cfg_id"] for c in cfgs}
    recs = []
    cell = ("R15", 0.1)
    for seed in (1, 2):
        recs.append(rec(by[(1., 12.)], *cell, seed, 5, 0, 100.))
        recs.append(rec(by[(1., 25.)], *cell, seed, 4, 0, 100.))
        recs.append(rec(by[(2., 25.)], *cell, seed, 10, 9, 900.))
        recs.append(rec(by[(4., 25.)], *cell, seed, 10, 3, 900.))
        recs.append(rec(by[(4., 12.)], *cell, seed, 10, 3, 500.))
        recs.append(rec(by[(2., 12.)], *cell, seed, 10, 3, 500.))
    sel = runner.select_tuning(recs, BANK)[cell]
    assert sel["params"] == {"beta": 2., "d_safe": 12., "wall": 0.0}
    assert sel["cfg_id"] == by[(2., 12.)]
    assert sel["totals"]["reached"] == 20
    assert sel["edge"] == {"beta": None, "d_safe": "min", "wall": None} and sel["on_edge"]
    sel2 = runner.select_tuning([r for r in recs if r["key"]["cfg_id"] != by[(2., 12.)]], BANK,
                              require_full_bank=False)[cell]
    assert sel2["params"]["beta"] == 4. and sel2["params"]["d_safe"] == 12.
    assert sel2["edge"]["beta"] == "max"
    keep = [r for r in recs if r["key"]["cfg_id"] not in (by[(2., 12.)], by[(4., 12.)])]
    assert runner.select_tuning(keep, BANK, require_full_bank=False)[cell]["params"]["beta"] == 4.
    assert runner.select_tuning(keep, BANK, require_full_bank=False)[cell]["params"]["d_safe"] == 25.
    with pytest.raises(ValueError):
        runner.bank_configs({"beta": [2., 1.]})


def test_runner_refuses_stale_records(tmp_path):
    """Resume must not reuse a record produced with different params or max_steps."""
    plan = tiny_plan()
    runner.run_plan(plan, tmp_path, workers=1)
    changed = tiny_plan()
    changed["max_steps"] = 31
    with pytest.raises(RuntimeError, match="max_steps"):
        runner.run_plan(changed, tmp_path, workers=1)
    changed = tiny_plan()
    changed["stages"][0]["cfgs"][0]["params"] = {"x": 9}
    with pytest.raises(RuntimeError, match="params"):
        runner.run_plan(changed, tmp_path, workers=1)


def test_engine_rejects_bad_radii():
    import dataclasses
    scene = scenes.make_scene_r10(0.03, 1, "inside")
    bad = dataclasses.replace(scene, radii=np.full(len(scene.radii), np.nan))
    with pytest.raises(ValueError, match="radii"):
        r10.episode_r10(bad, "R15", GoalStub(), max_steps=2)
