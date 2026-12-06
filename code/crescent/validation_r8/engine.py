"""Paired diagnostic episodes; with the option disabled the original runner is unchanged.

Clipped predictions are a consistency diagnostic, not a physically valid wall
response. Turn counters measure velocity direction, not clipped displacement.
"""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import exp_full_grid as original
from algorithms.kinodynamic_planner import KinodynamicPlanner

VARIANTS = ("legacy", "init_only", "boundary_only", "init_boundary", "corrected_combined")
METRICS = ("fraction", "strict", "col_rate", "dd_col")


class CountingRNG:
    """Count uniform calls without changing the underlying generator draws."""
    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.uniform_calls = 0

    def uniform(self, *args, **kwargs):
        self.uniform_calls += 1
        return self.generator.uniform(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.generator, name)


def make_scene(gamma, seed, include_sampling_audit=False):
    """Use the exact original RNG order and return fresh independent arrays."""
    rng = CountingRNG(seed)
    obstacles = original.p3d.generate_spheres_3d(gamma, rng)
    before = rng.uniform_calls
    pos = original.p3d.sample_positions_3d(rng, original.N_DRONES, obstacles=obstacles)
    start_draws = rng.uniform_calls - before
    before = rng.uniform_calls
    goals = original.p3d.sample_positions_3d(rng, original.N_DRONES, obstacles=obstacles)
    goal_draws = rng.uniform_calls - before
    vel = goals - pos
    vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * original.NH.V_MAX
    arrays = (obstacles, pos, goals, vel)
    if include_sampling_audit:
        return (*arrays, dict(scene_start_sampling_draws=start_draws,
                             scene_goal_sampling_draws=goal_draws,
                             scene_start_fallback_count=max(0, start_draws - 10000),
                             scene_goal_fallback_count=max(0, goal_draws - 10000)))
    return arrays


def project_initial_velocity(velocity, max_elevation_deg=15.0):
    """Preserve speed/azimuth; leave already feasible velocities bit-identical."""
    projected = velocity.copy()
    elevation = np.arctan2(velocity[:, 2], np.linalg.norm(velocity[:, :2], axis=1))
    limit = np.radians(max_elevation_deg)
    outside = np.abs(elevation) > limit
    for i in np.flatnonzero(outside):
        speed = np.linalg.norm(velocity[i])
        azimuth = np.arctan2(velocity[i, 1], velocity[i, 0])
        el = np.copysign(limit, elevation[i])
        projected[i] = speed * np.array([np.cos(el) * np.cos(azimuth),
                                         np.cos(el) * np.sin(azimuth), np.sin(el)])
    return projected, outside


def clip_position(position):
    clipped = position.copy()
    clipped[0] = np.clip(clipped[0], 0, original.WORLD_XY)
    clipped[1] = np.clip(clipped[1], 0, original.WORLD_XY)
    clipped[2] = np.clip(clipped[2], 0, original.WORLD_Z)
    return clipped


def update_reached(reached, frozen, arrival, failure_priority=False):
    return reached | (arrival & ~frozen if failure_priority else arrival)


def scene_diagnostics(gamma, obstacles, starts, goals):
    def minimum_pair(points):
        if len(points) < 2:
            return None
        d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        return float(d.min())

    def clearance(points):
        if len(obstacles) == 0:
            return None
        return float(np.linalg.norm(points[:, None, :] - obstacles[None, :, :], axis=2).min()
                     - original.R_OBS - original.R_DR)

    start_pair, goal_pair = minimum_pair(starts), minimum_pair(goals)
    start_clearance, goal_clearance = clearance(starts), clearance(goals)
    obstacle_pair = minimum_pair(obstacles)
    target_count = int(original.p3d.compute_n_obstacles_3d(gamma))
    valid = len(obstacles) == target_count and all(value is None or value >= bound - 1e-10 for value, bound in
                [(start_pair, 5.0), (goal_pair, 5.0), (start_clearance, 1.0),
                 (goal_clearance, 1.0), (obstacle_pair, 2 * original.R_OBS)])
    return dict(scene_target_obstacles=target_count,
                scene_actual_obstacles=int(len(obstacles)), scene_valid=bool(valid),
                scene_min_start_pair_m=start_pair, scene_min_goal_pair_m=goal_pair,
                scene_min_start_clearance_m=start_clearance,
                scene_min_goal_clearance_m=goal_clearance,
                scene_min_obstacle_pair_m=obstacle_pair)


class DiagnosticPlanner(KinodynamicPlanner):
    """Reuse original candidate generation, score, order and TTC-off default."""
    def __init__(self, dyn_key, clipped_prediction=False, corrected=False):
        super().__init__(original.R_OBS, original.R_DR, dyn_key=dyn_key)
        self.execution_step = self._rollout_step
        if corrected and dyn_key != "holo":
            from validation_r8.transition import corrected_step
            self.execution_step = corrected_step
        if clipped_prediction:
            def clipped_step(p, v, desired, prm):
                next_p, next_v = self.execution_step(p, v, desired, prm)
                return clip_position(next_p), next_v
            self._rollout_step = clipped_step
        else:
            self._rollout_step = self.execution_step


def episode(gamma, seed, dyn_key, method, variant, apf_cfg=None, max_steps=700):
    """Return original metrics and nonintervening episode-level diagnostics.

Methods: kmpl, reactive_tuned_fair (or apf). Fixed APF cfg is (beta,d_safe).
execution_clip_steps and violation_steps count active UAV updates, not frames.
elapsed_seconds is nondeterministic and excluded from scientific comparisons.
"""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    original._assert_dyn_key_valid(dyn_key)
    if method not in ("kmpl", "reactive_tuned_fair", "apf"):
        raise ValueError(f"Unknown method: {method}")
    if method != "kmpl" and (apf_cfg is None or len(apf_cfg) != 2):
        raise ValueError("APF requires an explicit fixed (beta,d_safe) configuration")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    started = time.perf_counter()
    corrected = variant == "corrected_combined"
    planner = DiagnosticPlanner(dyn_key, variant in ("boundary_only", "init_boundary", "corrected_combined"), corrected)
    obstacles, pos, goals, vel, sampling = make_scene(gamma, seed, include_sampling_audit=True)
    scene = scene_diagnostics(gamma, obstacles, pos, goals)
    scene.update(sampling)
    scene["scene_valid"] = (scene["scene_valid"] and sampling["scene_start_fallback_count"] == 0
                            and sampling["scene_goal_fallback_count"] == 0)
    if not scene["scene_valid"]:
        raise RuntimeError(f"Invalid generated scene gamma={gamma}, seed={seed}: {scene}")
    projected, outside = project_initial_velocity(vel, planner.prm["gamma_climb_deg"])
    if dyn_key != "holo" and variant in ("init_only", "init_boundary", "corrected_combined"):
        vel = projected
    reached = np.zeros(original.N_DRONES, dtype=bool)
    frozen = np.zeros(original.N_DRONES, dtype=bool)
    col_count = np.zeros(original.N_DRONES, dtype=int)
    total_col = dd_total = clip_steps = violation_steps = simultaneous = updates = 0
    max_excess = 0.0
    steps = 0
    for t in range(max_steps):
        steps = t + 1
        active = ~(reached | frozen)
        if not active.any():
            break
        if method != "kmpl":
            des = original.NH.apf_dir(pos, goals, obstacles, *apf_cfg)
        for i in range(original.N_DRONES):
            if not active[i]:
                continue
            previous_v = vel[i].copy()
            if method == "kmpl":
                desired = planner.plan(pos[i], vel[i], goals[i], obstacles)
                pos[i], vel[i] = planner.execution_step(pos[i], vel[i], desired, planner.prm)
            elif corrected and dyn_key != "holo":
                pos[i], vel[i] = planner.execution_step(pos[i], vel[i], des[i], planner.prm)
            else:
                pos[i], vel[i] = original.dyn_mod.step(pos[i], vel[i], des[i], dyn_key)
            clipped = clip_position(pos[i])
            clip_steps += int(not np.array_equal(pos[i], clipped))
            pos[i] = clipped
            updates += 1
            if corrected:
                if not (np.all(np.isfinite(pos[i])) and np.all(np.isfinite(vel[i]))):
                    raise RuntimeError(f"Nonfinite corrected state at step={t}, UAV={i}")
                speed_now = np.linalg.norm(vel[i])
                if speed_now > planner.prm["v_max"] + 1e-8:
                    raise RuntimeError(f"Corrected speed exceeds maximum: {speed_now}")
                if dyn_key != "holo":
                    elevation_now = np.degrees(np.arctan2(vel[i, 2], np.linalg.norm(vel[i, :2])))
                    if speed_now < planner.prm["v_min"] - 1e-8 or abs(elevation_now) > planner.prm["gamma_climb_deg"] + 1e-7:
                        raise RuntimeError(f"Corrected state outside speed/elevation envelope at step={t}, UAV={i}")
            if dyn_key != "holo":
                old_speed = np.linalg.norm(previous_v)
                new_speed = np.linalg.norm(vel[i])
                if old_speed > 1e-6 and new_speed > 1e-6:
                    angle = np.arccos(np.clip(np.dot(previous_v, vel[i]) / (old_speed * new_speed), -1, 1))
                    limit = 9.81 * np.tan(np.radians(planner.prm["phi_max_deg"])) / max(old_speed, planner.prm["v_min"]) * planner.prm["dt"]
                    excess = float(np.degrees(angle - limit))
                    max_excess = max(max_excess, excess)
                    violation_steps += int(excess > 1e-6)
                    if corrected and excess > 1e-6:
                        raise RuntimeError(f"Corrected transition exceeded turn cap: {excess}deg at step={t}, UAV={i}")
        previously_frozen = frozen.copy()
        if len(obstacles) > 0:
            for i in range(original.N_DRONES):
                if reached[i] or frozen[i]:
                    continue
                if np.linalg.norm(obstacles - pos[i], axis=1).min() < original.R_OBS + original.R_DR:
                    col_count[i] += 1
                    total_col += 1
                    if col_count[i] > original.COLLISION_BUDGET:
                        frozen[i] = True
        act = np.where(~(reached | frozen))[0]
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                if np.linalg.norm(pos[act[a]] - pos[act[b]]) < original.DD_THRESH:
                    dd_total += 1
        arrival = np.linalg.norm(goals - pos, axis=1) < original.GOAL_RADIUS
        simultaneous += int(np.count_nonzero(frozen & ~previously_frozen & arrival & ~reached))
        reached = update_reached(reached, frozen, arrival, corrected)
    return dict(fraction=float(reached.mean()),
                strict=float((reached & (col_count == 0)).mean()),
                col_rate=total_col / (steps * original.N_DRONES) * 100,
                dd_col=dd_total, initial_outside=int(outside.sum()),
                execution_clip_steps=clip_steps, actual_turn_violation_steps=violation_steps,
                max_turn_excess_deg=max_excess, simultaneous_freeze_goal=simultaneous,
                active_uav_updates=updates, episode_steps=steps,
                elapsed_seconds=time.perf_counter() - started, **scene)
