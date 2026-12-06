"""Deterministic runner for the Liu et al. partial reconstruction.

This is an isolated external-validity check. It does not import, modify, or
execute the validation_r9 simulator. The canonical setting follows the prose/Eq. (1)
meaning of attraction (toward the goal); a prespecified OAT setting preserves
the literal Eq. (6) sign because the printed vector and prose are inconsistent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

from .equations import APFConfig, apf_force, step_position
from .scenes import (
    GOAL_RADIUS, N_UAV, OBSTACLE_RADIUS, SCENARIO_LABELS,
    SCENARIO_OBSTACLES, SCENARIOS, UAV_RADIUS, WORLD_HALF, make_scene,
)


CONTRACT = "liu-partial-reconstruction-v1"
CONFIG_PATH = Path(__file__).with_name("config.json")
SOURCE_NAMES = ("__init__.py", "equations.py", "scenes.py", "runner.py", "config.json")
OUTCOMES = ("reached", "collision", "boundary_exit", "timeout")
ROW_FIELDS = (
    "contract", "setting_id", "scenario", "scenario_label", "seed",
    "scene_sha256", "uav_id", "outcome", "success", "terminal_step",
    "collision_kind", "final_x", "final_y", "final_z",
)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def object_sha256(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_bytes(path, payload):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path, value):
    _atomic_bytes(path, json.dumps(value, sort_keys=True, indent=2,
                                   ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")


def source_hashes():
    base = Path(__file__).resolve().parent
    return {f"validation_external_liu/{name}": file_sha256(base / name)
            for name in SOURCE_NAMES}


def _canonical_setting():
    return dict(v_step=.02, rho_goal=2., rho_obstacle=.24, rho_peer=.04,
                k_att=1., k_rep=1., k_inter=1.,
                attraction_direction="semantic_toward_goal")


def _expected_settings():
    canonical = _canonical_setting()
    changes = [
        ("canonical", "none", {}),
        ("oat_v_step_0p01", "v_step=0.01", {"v_step": .01}),
        ("oat_rho_goal_1p0", "rho_goal=1.0", {"rho_goal": 1.}),
        ("oat_rho_obstacle_0p36", "rho_obstacle=0.36", {"rho_obstacle": .36}),
        ("oat_rho_peer_0p08", "rho_peer=0.08", {"rho_peer": .08}),
        ("oat_gains_1_0p5_0p5", "gains=(1,0.5,0.5)", {"k_rep": .5, "k_inter": .5}),
        ("oat_gains_0p5_1_1", "gains=(0.5,1,1)", {"k_att": .5}),
        ("oat_literal_eq6_sign", "attraction_direction=literal_away_from_goal",
         {"attraction_direction": "literal_away_from_goal"}),
    ]
    result = []
    for setting_id, label, changed in changes:
        values = canonical | changed
        result.append(dict(id=setting_id, changed_from_canonical=label, **values))
    return result


def load_config(path=CONFIG_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_header = {
        "schema": 1, "contract": CONTRACT, "world_bounds": [-1., 1.],
        "radii": {"uav": .02, "obstacle": .12, "goal": .13},
        "n_uav": 5, "obstacles": {"S1": 25, "S2": 30},
        "scenario_labels": SCENARIO_LABELS, "max_steps": 100,
        "seeds": {"start": 0, "stop_exclusive": 100},
        "reported_apf_sr_percent": {"S1": 78.79, "S2": 52.},
        "reported_metric_note": ("The paper's success-rate denominator is textually ambiguous; "
                                 "compare both per-UAV and all-reached episode rates without "
                                 "claiming either is exact."),
        "terminated_agent_handling": ("Reached or failed UAVs remain static, remain sensed as "
                                      "peers, and remain present for peer-contact checks; their "
                                      "terminal outcomes do not change."),
    }
    for key, value in expected_header.items():
        if data.get(key) != value:
            raise ValueError(f"config contract differs: {key}")
    if data.get("settings") != _expected_settings():
        raise ValueError("the eight prespecified canonical/OAT settings differ")
    return data


def setting_config(setting):
    return APFConfig(
        k_att=setting["k_att"], k_rep=setting["k_rep"],
        k_inter=setting["k_inter"], rho_goal=setting["rho_goal"],
        rho_obstacle=setting["rho_obstacle"], rho_peer=setting["rho_peer"],
        v_step=setting["v_step"],
        attraction_direction=setting["attraction_direction"],
    )


def expected_episode_specs(config, mode="full"):
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    seeds = [0] if mode == "smoke" else list(range(
        config["seeds"]["start"], config["seeds"]["stop_exclusive"]))
    return [(setting, scenario, seed) for setting in config["settings"]
            for scenario in SCENARIOS for seed in seeds]


def _segment_point_contact(start, end, point, threshold):
    displacement = end - start
    denominator = float(np.dot(displacement, displacement))
    fraction = 0. if denominator == 0. else float(np.clip(
        np.dot(point - start, displacement) / denominator, 0., 1.))
    distance = np.linalg.norm(start + fraction * displacement - point)
    return bool(distance <= threshold)


def _peer_contact(start_i, end_i, start_j, end_j):
    relative_start = start_i - start_j
    relative_delta = (end_i - start_i) - (end_j - start_j)
    denominator = float(np.dot(relative_delta, relative_delta))
    fraction = 0. if denominator == 0. else float(np.clip(
        -np.dot(relative_start, relative_delta) / denominator, 0., 1.))
    return bool(np.linalg.norm(relative_start + fraction * relative_delta) <= 2 * UAV_RADIUS)


def _transition_contacts(previous, proposed, obstacles, active):
    """Return order-independent obstacle/peer contact masks for one transition."""
    obstacle = np.zeros(N_UAV, dtype=bool)
    peer = np.zeros(N_UAV, dtype=bool)
    for i in range(N_UAV):
        if active[i]:
            obstacle[i] = any(_segment_point_contact(
                previous[i], proposed[i], centre, UAV_RADIUS + OBSTACLE_RADIUS)
                for centre in obstacles)
    for i in range(N_UAV):
        for j in range(i + 1, N_UAV):
            if (active[i] or active[j]) and _peer_contact(
                    previous[i], proposed[i], previous[j], proposed[j]):
                if active[i]:
                    peer[i] = True
                if active[j]:
                    peer[j] = True
    return obstacle, peer


def run_episode(scenario, seed, setting):
    scene = make_scene(scenario, seed)
    cfg = setting_config(setting)
    positions = np.array(scene.starts, dtype=np.float64, copy=True)
    outcomes = np.full(N_UAV, "", dtype=object)
    terminal_steps = np.zeros(N_UAV, dtype=np.int64)
    collision_kinds = np.full(N_UAV, "", dtype=object)

    initially_reached = (np.linalg.norm(positions - scene.goal, axis=1)
                         <= UAV_RADIUS + GOAL_RADIUS)
    outcomes[initially_reached] = "reached"

    for step in range(1, 101):
        active = outcomes == ""
        if not active.any():
            break
        previous = positions.copy()
        proposed = positions.copy()
        active_ids = np.flatnonzero(active)
        for i in active_ids:
            peers = np.delete(previous, i, axis=0)
            force = apf_force(previous[i], scene.goal, scene.obstacles, peers, cfg)
            proposed[i] = step_position(previous[i], force, cfg)
        obstacle_hit, peer_hit = _transition_contacts(
            previous, proposed, scene.obstacles, active)
        positions = proposed

        collided = active & (obstacle_hit | peer_hit)
        for i in np.flatnonzero(collided):
            outcomes[i] = "collision"
            terminal_steps[i] = step
            collision_kinds[i] = ("obstacle_peer" if obstacle_hit[i] and peer_hit[i]
                                  else "obstacle" if obstacle_hit[i] else "peer")

        active = outcomes == ""
        outside = active & np.any(np.abs(positions) + UAV_RADIUS > WORLD_HALF, axis=1)
        outcomes[outside] = "boundary_exit"
        terminal_steps[outside] = step

        active = outcomes == ""
        reached = active & (np.linalg.norm(positions - scene.goal, axis=1)
                            <= UAV_RADIUS + GOAL_RADIUS)
        outcomes[reached] = "reached"
        terminal_steps[reached] = step

    unfinished = outcomes == ""
    outcomes[unfinished] = "timeout"
    terminal_steps[unfinished] = 100

    rows = []
    for i in range(N_UAV):
        rows.append({
            "contract": CONTRACT, "setting_id": setting["id"],
            "scenario": scenario, "scenario_label": SCENARIO_LABELS[scenario],
            "seed": seed, "scene_sha256": scene.scene_sha256, "uav_id": i,
            "outcome": str(outcomes[i]), "success": bool(outcomes[i] == "reached"),
            "terminal_step": int(terminal_steps[i]),
            "collision_kind": str(collision_kinds[i]),
            "final_x": float(positions[i, 0]), "final_y": float(positions[i, 1]),
            "final_z": float(positions[i, 2]),
        })
    return rows


def summarize(rows, config):
    result = {"contract": CONTRACT, "groups": []}
    for setting in config["settings"]:
        for scenario in SCENARIOS:
            group = [row for row in rows if row["setting_id"] == setting["id"]
                     and row["scenario"] == scenario]
            seeds = sorted({int(row["seed"]) for row in group})
            counts = {outcome: sum(row["outcome"] == outcome for row in group)
                      for outcome in OUTCOMES}
            reached_by_seed = {seed: sum(
                row["outcome"] == "reached" for row in group if int(row["seed"]) == seed)
                for seed in seeds}
            trials = len(group)
            published = config["reported_apf_sr_percent"][scenario]
            sr = counts["reached"] / trials if trials else 0.
            all_reached = sum(value == N_UAV for value in reached_by_seed.values())
            all_reached_rate = all_reached / len(seeds) if seeds else 0.
            result["groups"].append({
                "setting_id": setting["id"], "scenario": scenario,
                "scenario_label": SCENARIO_LABELS[scenario], "episodes": len(seeds),
                "uav_trials": trials, **counts, "uav_success_rate": sr,
                "all_reached_episodes": all_reached,
                "all_reached_rate": all_reached_rate,
                "reported_apf_sr_percent": published,
                "per_uav_difference_from_reported_percentage_points": 100. * sr - published,
                "all_reached_difference_from_reported_percentage_points": 100. * all_reached_rate - published,
            })
    return result


def _write_rows(path, rows):
    lines = []
    from io import StringIO
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=ROW_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        encoded = dict(row)
        encoded["success"] = "1" if row["success"] else "0"
        for key in ("final_x", "final_y", "final_z"):
            encoded[key] = format(row[key], ".17g")
        writer.writerow(encoded)
    _atomic_bytes(path, stream.getvalue().encode("utf-8"))


def _read_rows(path):
    rows = []
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != ROW_FIELDS:
            raise RuntimeError("per-UAV CSV columns differ")
        for value in reader:
            row = dict(value)
            row["seed"] = int(row["seed"])
            row["uav_id"] = int(row["uav_id"])
            row["success"] = row["success"] == "1"
            row["terminal_step"] = int(row["terminal_step"])
            for key in ("final_x", "final_y", "final_z"):
                row[key] = float(row[key])
            rows.append(row)
    return rows


def _manifest(config, mode, hashes):
    episodes = len(expected_episode_specs(config, mode))
    return {
        "schema": 1, "contract": CONTRACT, "mode": mode,
        "claim_scope": "partial reconstruction; structural reimplementation and performance-level consistency check",
        "scenario_2_scope": "inferred structured family; not exact published coordinates",
        "attraction_sign_scope": "canonical semantic toward-goal interpretation plus prespecified literal Eq. (6) OAT",
        "reported_metric_ambiguity": config["reported_metric_note"],
        "terminated_agent_handling": config["terminated_agent_handling"],
        "settings": config["settings"], "scenarios": list(SCENARIOS),
        "seeds": [0] if mode == "smoke" else list(range(100)),
        "max_steps": 100, "expected_episodes": episodes,
        "expected_per_uav_rows": episodes * N_UAV,
        "source_hashes": hashes, "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "executable": str(Path(sys.executable).resolve()), "numpy": np.__version__,
    }


def execute(mode, run_root):
    config = load_config()
    root = Path(run_root).resolve()
    if root.exists():
        raise FileExistsError("a fresh run directory is required")
    root.mkdir(parents=True)
    hashes = source_hashes()
    manifest = _manifest(config, mode, hashes)
    atomic_json(root / "manifest.json", manifest)
    manifest_sha = file_sha256(root / "manifest.json")
    atomic_json(root / "status.json", {"status": "running", "completed_episodes": 0,
                                       "manifest_sha256": manifest_sha})
    rows = []
    try:
        for setting, scenario, seed in expected_episode_specs(config, mode):
            rows.extend(run_episode(scenario, seed, setting))
        if source_hashes() != hashes:
            raise RuntimeError("source changed during execution")
        summary = summarize(rows, config)
        _write_rows(root / "per_uav.csv", rows)
        atomic_json(root / "summary.json", summary)
        result_hashes = {
            "manifest_sha256": manifest_sha,
            "per_uav.csv": file_sha256(root / "per_uav.csv"),
            "summary.json": file_sha256(root / "summary.json"),
        }
        atomic_json(root / "result_hashes.json", result_hashes)
        atomic_json(root / "status.json", {
            "status": "complete", "completed_episodes": len(rows) // N_UAV,
            "completed_per_uav_rows": len(rows), "manifest_sha256": manifest_sha,
            "result_hashes_sha256": file_sha256(root / "result_hashes.json"),
        })
        validate(root)
    except Exception as error:
        atomic_json(root / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                           "error": str(error), "manifest_sha256": manifest_sha})
        raise
    return root


def validate(run_root):
    root = Path(run_root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    config = load_config()
    mode = manifest.get("mode")
    expected_manifest = _manifest(config, mode, manifest.get("source_hashes", {}))
    if manifest != expected_manifest:
        raise RuntimeError("manifest differs from the fixed design/runtime")
    if manifest["source_hashes"] != source_hashes():
        raise RuntimeError("source/config hashes differ from the manifest")
    result_hashes = json.loads((root / "result_hashes.json").read_text(encoding="utf-8"))
    if result_hashes != {
        "manifest_sha256": file_sha256(root / "manifest.json"),
        "per_uav.csv": file_sha256(root / "per_uav.csv"),
        "summary.json": file_sha256(root / "summary.json"),
    }:
        raise RuntimeError("result hashes differ")
    rows = _read_rows(root / "per_uav.csv")
    if len(rows) != manifest["expected_per_uav_rows"]:
        raise RuntimeError("per-UAV row count differs")
    expected_keys = {(setting["id"], scenario, seed, uav)
                     for setting, scenario, seed in expected_episode_specs(config, mode)
                     for uav in range(N_UAV)}
    actual_keys = {(row["setting_id"], row["scenario"], row["seed"], row["uav_id"])
                   for row in rows}
    if actual_keys != expected_keys or len(actual_keys) != len(rows):
        raise RuntimeError("missing, duplicate, or unexpected per-UAV keys")
    scene_cache = {}
    for row in rows:
        if row["contract"] != CONTRACT or row["outcome"] not in OUTCOMES:
            raise RuntimeError("row contract/outcome differs")
        if row["success"] != (row["outcome"] == "reached"):
            raise RuntimeError("success and outcome differ")
        if not 0 <= row["terminal_step"] <= 100:
            raise RuntimeError("terminal step outside contract")
        if row["outcome"] == "collision":
            if row["collision_kind"] not in {"obstacle", "peer", "obstacle_peer"}:
                raise RuntimeError("collision kind missing")
        elif row["collision_kind"]:
            raise RuntimeError("non-collision row has a collision kind")
        values = np.array([row["final_x"], row["final_y"], row["final_z"]])
        if not np.isfinite(values).all():
            raise RuntimeError("non-finite final position")
        identity = (row["scenario"], row["seed"])
        digest = scene_cache.setdefault(identity, make_scene(*identity).scene_sha256)
        if row["scene_sha256"] != digest or row["scenario_label"] != SCENARIO_LABELS[row["scenario"]]:
            raise RuntimeError("scene hash/label differs")
    if json.loads((root / "summary.json").read_text(encoding="utf-8")) != summarize(rows, config):
        raise RuntimeError("summary is not an exact recomputation of raw rows")
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if (status.get("status") != "complete" or
            status.get("completed_episodes") != manifest["expected_episodes"] or
            status.get("completed_per_uav_rows") != len(rows) or
            status.get("manifest_sha256") != file_sha256(root / "manifest.json") or
            status.get("result_hashes_sha256") != file_sha256(root / "result_hashes.json")):
        raise RuntimeError("completion status differs")
    return {"mode": mode, "episodes": manifest["expected_episodes"], "rows": len(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "full", "validate"))
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args(argv)
    result = validate(args.run_root) if args.command == "validate" else execute(args.command, args.run_root)
    print(json.dumps(result if isinstance(result, dict) else {"run_root": str(result)},
                     sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
