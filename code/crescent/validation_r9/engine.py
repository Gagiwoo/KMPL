"""Paired episodes with center-geofence mission failure (validation_r9).

Full endpoint updates are never position-clipped or stopped physically. An
outside center terminates its mission and is excluded from later updates.
Rollouts penalize/stop at the FIRST obstacle contact or workspace exit, whereas
execution keeps the original FOURTH-obstacle-contact failure rule. APF uses
its original direction formula without an added wall repulsion term. All-failed
KMPL candidate sets retain the original deterministic highest-score fallback.
Contact occupancy uses executed frames (without a trailing empty-loop frame).
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from algorithms.kinodynamic_planner import KinodynamicPlanner
from validation_r8.engine import (original, make_scene, project_initial_velocity,
                                  scene_diagnostics)
from validation_r8.transition import corrected_step

CONTRACT_VERSION = "r9-center-geofence-v1"


def outside_workspace(position):
    """Closed CENTER workspace; reject nonfinite states rather than hide errors."""
    p = np.asarray(position, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("position must be a finite (3,) vector")
    upper = np.array([original.WORLD_XY, original.WORLD_XY, original.WORLD_Z])
    return bool(np.any(p < 0) or np.any(p > upper))


def scene_sha256(obstacles, starts, goals, velocities):
    """SHA-256 of named shapes and little-endian float64 C-order array bytes."""
    digest = hashlib.sha256()
    for name, value in zip(("obstacles", "starts", "goals", "velocities"),
                           (obstacles, starts, goals, velocities)):
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(json.dumps([name, list(array.shape)], separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def validate_transition(p, v, next_p, next_v, prm, dyn_key):
    """Validate an executed endpoint including displacement, speed and direction."""
    if not all(np.shape(a) == (3,) and np.all(np.isfinite(a)) for a in (p, v, next_p, next_v)):
        raise RuntimeError("Nonfinite or malformed transition")
    residual = float(np.max(np.abs(next_p - (p + next_v * prm["dt"]))))
    if residual > 1e-10:
        raise RuntimeError("Position update differs from full velocity endpoint (clipping?)")
    speed, old_speed = np.linalg.norm(next_v), np.linalg.norm(v)
    if speed > prm["v_max"] + 1e-8:
        raise RuntimeError("Maximum speed exceeded")
    excess = 0.0
    elevation = float(np.degrees(np.arctan2(next_v[2], np.linalg.norm(next_v[:2]))))
    if dyn_key == "holo":
        if np.linalg.norm(next_v - v) > 5.0 * prm["dt"] + 1e-8:
            raise RuntimeError("Holonomic acceleration exceeded")
    else:
        if old_speed <= 0 or speed < prm["v_min"] - 1e-8:
            raise RuntimeError("Nonholonomic minimum speed violated")
        if abs(elevation) > prm["gamma_climb_deg"] + 1e-7:
            raise RuntimeError("Climb envelope exceeded")
        if abs(speed - old_speed) > prm["a_long"] * prm["dt"] + 1e-8:
            raise RuntimeError("Longitudinal acceleration exceeded")
        angle = np.arctan2(np.linalg.norm(np.cross(v, next_v)), np.dot(v, next_v))
        limit = 9.81 * np.tan(np.radians(prm["phi_max_deg"])) / max(old_speed, prm["v_min"]) * prm["dt"]
        excess = float(np.degrees(angle - limit))
        if excess > 1e-6:
            raise RuntimeError(f"Turn bound exceeded by {excess} degrees")
    return dict(turn_excess_deg=max(0.0, excess), displacement_residual_m=residual,
                speed=float(speed), elevation_deg=abs(elevation))


def update_reached(reached, failed, arrival):
    """Failure dominates arrival and never revives a terminal vehicle."""
    return (reached | arrival) & ~failed


class GeofencePlanner(KinodynamicPlanner):
    """Original candidates, progress/penalty/tie order; additional exit event."""
    def __init__(self, dyn_key):
        super().__init__(original.R_OBS, original.R_DR, dyn_key=dyn_key)
        if dyn_key != "holo":
            self._rollout_step = corrected_step
        self.execution_step = self._rollout_step
        self.last_diagnostics = {}

    def plan(self, p, v, goal, obstacles):
        horizon, penalty = self.prm["horizon"], self.prm["collision_penalty"]
        if self.ttc_weight != 0:
            raise ValueError("R9 primary planner requires TTC off")
        r_sense = self.prm["r_sense"]
        if r_sense is not None and len(obstacles):
            obstacles = obstacles[np.linalg.norm(obstacles - p, axis=1) < r_sense]
        g_hat = (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
        best_score, best_dir = -np.inf, g_hat
        boundary_count = failure_count = count = evaluations = 0
        selected_boundary = False
        for direction in self._candidates(g_hat):
            count += 1
            sp, sv = p.copy(), v.copy()
            boundary = collided = False
            for _ in range(horizon):
                sp, sv = self._rollout_step(sp, sv, direction, self.prm)
                evaluations += 1
                boundary = outside_workspace(sp)
                obstacle = bool(len(obstacles) and np.linalg.norm(obstacles - sp, axis=1).min() < self.r_sum)
                if boundary or obstacle:
                    collided = True
                    break
            boundary_count += int(boundary)
            failure_count += int(collided)
            progress = np.linalg.norm(goal - p) - np.linalg.norm(goal - sp)
            score = progress - (penalty if collided else 0.0)
            if score > best_score:
                best_score, best_dir = score, direction
                selected_boundary = boundary
        self.last_diagnostics = dict(prediction_candidates=count,
            prediction_boundary_candidates=boundary_count,
            prediction_failure_candidates=failure_count,
            selected_prediction_boundary=int(selected_boundary),
            all_prediction_failure=int(failure_count == count),
            prediction_state_evaluations=evaluations)
        return best_dir


def episode(gamma, seed, dyn_key, method, apf_cfg=None, max_steps=700, trace_path=None):
    """Primary API; optional exclusive-create JSONL records initial and every frame."""
    original._assert_dyn_key_valid(dyn_key)
    if method not in ("kmpl", "reactive_tuned_fair"):
        raise ValueError("R9 primary supports kmpl and reactive_tuned_fair")
    if method != "kmpl" and (apf_cfg is None or len(apf_cfg) != 2 or not np.all(np.isfinite(apf_cfg))):
        raise ValueError("APF requires finite (beta, d_safe)")
    if not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    started = time.perf_counter()
    planner = GeofencePlanner(dyn_key)
    obstacles, pos, goals, vel, sampling = make_scene(gamma, seed, include_sampling_audit=True)
    scene = scene_diagnostics(gamma, obstacles, pos, goals)
    scene.update(sampling)
    scene["scene_valid"] = bool(scene["scene_valid"] and sampling["scene_start_fallback_count"] == 0
                                and sampling["scene_goal_fallback_count"] == 0)
    if not scene["scene_valid"] or any(outside_workspace(p) for p in np.concatenate((pos, goals))):
        raise RuntimeError(f"Invalid initial scene: {scene}")
    raw_scene_sha = scene_sha256(obstacles, pos, goals, vel)
    geometry_sha = scene_sha256(obstacles, pos, goals, np.empty((0, 3)))
    projected, outside = project_initial_velocity(vel, planner.prm["gamma_climb_deg"])
    if dyn_key != "holo":
        vel = projected
    initial_scene_sha = scene_sha256(obstacles, pos, goals, vel)
    velocity_sha = hashlib.sha256(np.ascontiguousarray(vel, dtype="<f8").tobytes()).hexdigest()
    n = len(pos)
    reached = np.zeros(n, dtype=bool)
    failed_boundary = np.zeros(n, dtype=bool)
    failed_contact = np.zeros(n, dtype=bool)
    col_count = np.zeros(n, dtype=int)
    terminal_step = np.full(n, -1, dtype=int)
    total_col = dd_total = updates = steps = suppressed_goal = 0
    simultaneous_boundary_goal = simultaneous_contact_goal = 0
    max_excess = max_displacement = max_elevation = 0.0
    min_speed, max_speed = np.inf, 0.0
    counters = dict(prediction_candidates=0, prediction_boundary_candidates=0,
        prediction_failure_candidates=0, selected_prediction_boundary=0,
        all_prediction_failure=0, prediction_state_evaluations=0)
    trace = None
    if trace_path is not None:
        trace = Path(trace_path).open("x", encoding="utf-8")
    def write_trace(kind, **extra):
        if trace is not None:
            row = dict(kind=kind, step=steps, pos=pos.tolist(), vel=vel.tolist(),
                       reached=reached.tolist(), failed_boundary=failed_boundary.tolist(),
                       failed_contact=failed_contact.tolist(), contacts=col_count.tolist(), **extra)
            trace.write(json.dumps(row, allow_nan=False) + "\n")
    try:
        write_trace("initial", obstacles=obstacles.tolist(), goals=goals.tolist(),
                    initial_scene_sha256=initial_scene_sha)
        for t in range(max_steps):
            failed = failed_boundary | failed_contact
            active = ~(reached | failed)
            if not active.any():
                break
            steps += 1
            desired_all = None if method == "kmpl" else original.NH.apf_dir(pos, goals, obstacles, *apf_cfg)
            commands = np.zeros_like(pos)
            for i in np.flatnonzero(active):
                old_p, old_v = pos[i].copy(), vel[i].copy()
                if method == "kmpl":
                    direction = planner.plan(old_p, old_v, goals[i], obstacles)
                    for key in counters:
                        counters[key] += planner.last_diagnostics[key]
                else:
                    direction = desired_all[i]
                commands[i] = direction
                pos[i], vel[i] = planner.execution_step(old_p, old_v, direction, planner.prm)
                diagnostic = validate_transition(old_p, old_v, pos[i], vel[i], planner.prm, dyn_key)
                max_excess = max(max_excess, diagnostic["turn_excess_deg"])
                max_displacement = max(max_displacement, diagnostic["displacement_residual_m"])
                max_elevation = max(max_elevation, diagnostic["elevation_deg"])
                min_speed, max_speed = min(min_speed, diagnostic["speed"]), max(max_speed, diagnostic["speed"])
                updates += 1
                failed_boundary[i] = outside_workspace(pos[i])
            for i in np.flatnonzero(active & ~failed_boundary):
                if len(obstacles) and np.linalg.norm(obstacles - pos[i], axis=1).min() < original.R_OBS + original.R_DR:
                    col_count[i] += 1
                    total_col += 1
                    failed_contact[i] = col_count[i] > original.COLLISION_BUDGET
            failed = failed_boundary | failed_contact
            peer_active = np.flatnonzero(~(reached | failed))
            for a, i in enumerate(peer_active):
                for j in peer_active[a + 1:]:
                    dd_total += int(np.linalg.norm(pos[i] - pos[j]) < original.DD_THRESH)
            arrival = np.linalg.norm(goals - pos, axis=1) < original.GOAL_RADIUS
            suppressed_goal += int(np.count_nonzero(active & failed & arrival))
            simultaneous_boundary_goal += int(np.count_nonzero(active & failed_boundary & arrival))
            simultaneous_contact_goal += int(np.count_nonzero(active & failed_contact & arrival))
            reached = update_reached(reached, failed, arrival)
            new_terminal = active & (reached | failed)
            terminal_step[new_terminal] = steps
            write_trace("step", active=active.tolist(), commands=commands.tolist())
    finally:
        if trace is not None:
            trace.close()
    strict = reached & (col_count == 0)
    outcomes = []
    for i in range(n):
        reason = ("boundary_failure" if failed_boundary[i] else "obstacle_budget_failure" if failed_contact[i]
                  else "reached" if reached[i] else "timeout")
        outcomes.append(dict(uav=i, outcome=reason, reached=bool(reached[i]),
            strict=bool(strict[i]), obstacle_contacts=int(col_count[i]),
            terminal_step=int(terminal_step[i]), final_position=pos[i].tolist(), final_velocity=vel[i].tolist()))
    return dict(contract_version=CONTRACT_VERSION, fraction=float(reached.mean()), strict=float(strict.mean()),
        reached_count=int(reached.sum()), strict_count=int(strict.sum()),
        boundary_failure_count=int(failed_boundary.sum()), obstacle_budget_failure_count=int(failed_contact.sum()),
        timeout_count=int((~(reached | failed_boundary | failed_contact)).sum()),
        col_rate=100.0 * total_col / (steps * n), obstacle_contact_steps=total_col, dd_col=dd_total,
        initial_outside=int(outside.sum()), initial_projected=int(outside.sum()) if dyn_key != "holo" else 0,
        execution_clip_steps=0, actual_turn_violation_steps=0, max_turn_excess_deg=max_excess,
        max_displacement_residual_m=max_displacement, min_executed_speed=min_speed,
        max_executed_speed=max_speed, max_executed_elevation_deg=max_elevation,
        simultaneous_failure_goal=suppressed_goal, active_uav_updates=updates, episode_steps=steps,
        simultaneous_boundary_goal=simultaneous_boundary_goal,
        simultaneous_contact_budget_goal=simultaneous_contact_goal,
        raw_scene_sha256=raw_scene_sha, initial_scene_sha256=initial_scene_sha,
        scene_geometry_sha256=geometry_sha, initial_velocity_sha256=velocity_sha,
        outcomes=outcomes, elapsed_seconds=time.perf_counter() - started, **counters, **scene)
