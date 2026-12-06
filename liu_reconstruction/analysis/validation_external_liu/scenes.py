"""Deterministic 3-D scene families for the Liu partial reconstruction.

Scenario 1 follows the published random-obstacle description. Scenario 2 is
explicitly an *inferred* structured family because the paper does not publish
its exact coordinates. Scene generation is independent of APF settings so
that every sensitivity setting sees the same scene for a given scenario/seed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np


WORLD_HALF = 1.0
UAV_RADIUS = 0.02
OBSTACLE_RADIUS = 0.12
GOAL_RADIUS = 0.13
N_UAV = 5
SCENARIO_OBSTACLES = {"S1": 25, "S2": 30}
SCENARIOS = tuple(SCENARIO_OBSTACLES)
SCENARIO_LABELS = {
    "S1": "published random-obstacle family",
    "S2": "inferred structured central-obstacle/opposite-side family",
}


@dataclass(frozen=True)
class Scene:
    scenario: str
    seed: int
    obstacles: np.ndarray
    starts: np.ndarray
    goal: np.ndarray
    scene_sha256: str


def _finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return np.ascontiguousarray(array, dtype=np.float64)


def _sample_centres(rng, n, radius, low, high, existing, existing_radii,
                    *, attempts=100_000):
    """Rejection-sample non-overlapping sphere centres without fallbacks."""
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    if low.shape == ():
        low = np.full(3, float(low))
    if high.shape == ():
        high = np.full(3, float(high))
    if low.shape != (3,) or high.shape != (3,) or np.any(low >= high):
        raise ValueError("invalid sampling box")
    fixed = [np.asarray(point, dtype=np.float64) for point in existing]
    fixed_radii = [float(value) for value in existing_radii]
    if len(fixed) != len(fixed_radii):
        raise ValueError("existing centres and radii differ in length")
    points = []
    for _ in range(n):
        for _attempt in range(attempts):
            candidate = rng.uniform(low, high)
            centres = fixed + points
            radii = fixed_radii + [radius] * len(points)
            if all(np.linalg.norm(candidate - centre) > radius + other_radius
                   for centre, other_radius in zip(centres, radii)):
                points.append(candidate)
                break
        else:
            raise RuntimeError("non-overlapping scene placement exhausted")
    return points


def scene_payload(scenario, seed, obstacles, starts, goal):
    """Canonical geometry payload used for the public scene hash."""
    return {
        "schema": 1,
        "scenario": scenario,
        "seed": int(seed),
        "world": [-WORLD_HALF, WORLD_HALF],
        "radii": {"uav": UAV_RADIUS, "obstacle": OBSTACLE_RADIUS,
                  "goal": GOAL_RADIUS},
        "obstacles": np.asarray(obstacles, dtype=np.float64).tolist(),
        "starts": np.asarray(starts, dtype=np.float64).tolist(),
        "goal": np.asarray(goal, dtype=np.float64).tolist(),
    }


def scene_hash(scenario, seed, obstacles, starts, goal):
    encoded = json.dumps(
        scene_payload(scenario, seed, obstacles, starts, goal),
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_scene(scenario: str, seed: int) -> Scene:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)

    if scenario == "S1":
        obstacles = _sample_centres(
            rng, 25, OBSTACLE_RADIUS,
            -WORLD_HALF + OBSTACLE_RADIUS,
            WORLD_HALF - OBSTACLE_RADIUS, [], [],
        )
        goal = _sample_centres(
            rng, 1, GOAL_RADIUS,
            -WORLD_HALF + GOAL_RADIUS,
            WORLD_HALF - GOAL_RADIUS,
            obstacles, [OBSTACLE_RADIUS] * len(obstacles),
        )[0]
        starts = _sample_centres(
            rng, N_UAV, UAV_RADIUS,
            -WORLD_HALF + UAV_RADIUS,
            WORLD_HALF - UAV_RADIUS,
            obstacles + [goal],
            [OBSTACLE_RADIUS] * len(obstacles) + [GOAL_RADIUS],
        )
    else:
        obstacles = _sample_centres(
            rng, 30, OBSTACLE_RADIUS,
            np.array([-0.70, -0.88, -0.88]),
            np.array([+0.70, +0.88, +0.88]), [], [],
        )
        starts = _sample_centres(
            rng, N_UAV, UAV_RADIUS,
            np.array([-0.98, -0.98, -0.98]),
            np.array([-0.76, +0.98, +0.98]),
            obstacles, [OBSTACLE_RADIUS] * len(obstacles),
        )
        goal = _sample_centres(
            rng, 1, GOAL_RADIUS,
            np.array([+0.76, -0.87, -0.87]),
            np.array([+0.87, +0.87, +0.87]),
            obstacles + starts,
            [OBSTACLE_RADIUS] * len(obstacles) + [UAV_RADIUS] * len(starts),
        )[0]

    obstacle_array = _finite_array(obstacles, (SCENARIO_OBSTACLES[scenario], 3), "obstacles")
    start_array = _finite_array(starts, (N_UAV, 3), "starts")
    goal_array = _finite_array(goal, (3,), "goal")
    digest = scene_hash(scenario, seed, obstacle_array, start_array, goal_array)
    for array in (obstacle_array, start_array, goal_array):
        array.flags.writeable = False
    return Scene(scenario, seed, obstacle_array, start_array, goal_array, digest)


def minimum_clearance(scene: Scene) -> float:
    """Minimum signed surface clearance among initially placed entities."""
    entries = ([(point, OBSTACLE_RADIUS) for point in scene.obstacles]
               + [(point, UAV_RADIUS) for point in scene.starts]
               + [(scene.goal, GOAL_RADIUS)])
    values = []
    for i, (left, left_radius) in enumerate(entries):
        for right, right_radius in entries[i + 1:]:
            values.append(float(np.linalg.norm(left - right) - left_radius - right_radius))
    return min(values)
