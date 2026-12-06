"""Episode engine of validation_r10: per-UAV policies with a common sensing radius and per-obstacle radii.

Transitions, diagnostics, geofence, goal radius, frame ordering and peer-contact counting are
reused from validation_r9.engine (GeofencePlanner.execution_step, validate_transition,
outside_workspace, update_reached). Only the command source (a Policy object called per UAV)
and the obstacle information handed to it (visibility filter) are added here.

Policy interface (implemented in validation_r10.policies):
    policy.reset(n_uav, goals, prm, workspace)
    policy.act(i, pos, vel, goal, obstacles, radii) -> unit direction (3,)
    optional attribute uses_all_obstacles = True: engine passes all obstacles unfiltered.
    optional method speed_request(i) -> float or None (used by the DWA arms): a float
    drives the longitudinal speed toward that value (speed_step) instead of v_max; the direction
    update is the unchanged transition. Policies without the method keep the v_max speed path unchanged.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from validation_r8.engine import original, project_initial_velocity
from validation_r9.engine import (GeofencePlanner, outside_workspace, scene_sha256,
                                  update_reached, validate_transition)
from validation_r10.scenes import elevation_deg

CONTRACT_VERSION = "r10-per-uav-policy-v1"
WORKSPACE = (original.WORLD_XY, original.WORLD_XY, original.WORLD_Z)


def speed_step(step, p, v, direction, v_req, prm):
    """Non-holonomic transition with a speed target: the direction is exactly what step (the engine
    transition) produces; the speed moves toward v_req by at most a_long*dt and stays in
    [v_min, v_max] (step itself always drives toward v_max). A request of exactly v_max returns
    step's own result, so a speed-fixed policy reproduces the plain transition bit for bit."""
    if float(v_req) == float(prm["v_max"]):
        return step(p, v, direction, prm)
    _, v1 = step(p, v, direction, prm)
    nd = v1 / np.linalg.norm(v1)
    speed = float(np.linalg.norm(v))
    dt, a_long = float(prm["dt"]), float(prm["a_long"])
    target = float(v_req)
    if not np.isfinite(target):
        raise ValueError("speed request must be finite")
    ns = float(np.clip(speed + np.clip(target - speed, -a_long * dt, a_long * dt), prm["v_min"], prm["v_max"]))
    nv = nd * ns
    return p + nv * dt, nv


def visible_mask(p, obstacles, radii, sense_radius):
    """Obstacle visible iff ||c - p|| - r_c < sense_radius - R_OBS (center distance < 30 m for r=8)."""
    if len(obstacles) == 0:
        return np.zeros(0, dtype=bool)
    return (np.linalg.norm(obstacles - p, axis=1) - radii) < (sense_radius - original.R_OBS)


def _check_direction(direction, i, t):
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.all(np.isfinite(d)):
        raise RuntimeError(f"policy returned a malformed direction for UAV {i} at frame {t}: {direction!r}")
    return d


def episode_r10(scene, dyn_key, policy, max_steps=700, sense_radius=30.0, trace_path=None):
    original._assert_dyn_key_valid(dyn_key)
    if not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if not (np.isfinite(sense_radius) and sense_radius > 0):
        raise ValueError("sense_radius must be positive and finite")
    started = time.perf_counter()
    planner = GeofencePlanner(dyn_key)
    obstacles = np.asarray(scene.obstacles, dtype=float).reshape(-1, 3).copy()
    radii = np.asarray(scene.radii, dtype=float).copy()
    if radii.shape != (len(obstacles),):
        raise ValueError("radii must have one entry per obstacle")
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError("radii must be finite and positive")
    pos, goals = np.array(scene.starts, dtype=float), np.array(scene.goals, dtype=float)
    vel = np.array(scene.velocities, dtype=float)
    if any(outside_workspace(p) for p in np.concatenate((pos, goals))):
        raise RuntimeError("Invalid initial scene: start or goal outside workspace")
    raw_sha = scene_sha256(obstacles, pos, goals, vel)
    projected, outside = project_initial_velocity(vel, planner.prm["gamma_climb_deg"])
    if dyn_key != "holo":
        vel = projected
    initial_sha = scene_sha256(obstacles, pos, goals, vel)
    radii_sha = hashlib.sha256(np.ascontiguousarray(radii, dtype="<f8").tobytes()).hexdigest()
    n = len(pos)
    start_pos = pos.copy()
    mission_elevation = elevation_deg(start_pos, goals)
    mission_distance = np.linalg.norm(goals - start_pos, axis=1)
    reached = np.zeros(n, dtype=bool)
    failed_boundary = np.zeros(n, dtype=bool)
    failed_contact = np.zeros(n, dtype=bool)
    col_count = np.zeros(n, dtype=int)
    first_contact = np.full(n, -1, dtype=int)
    terminal_step = np.full(n, -1, dtype=int)
    path_length = np.zeros(n)
    total_col = dd_total = updates = steps = suppressed_goal = 0
    max_excess = max_displacement = max_elevation = 0.0
    min_speed, max_speed = np.inf, 0.0
    uses_all = bool(getattr(policy, "uses_all_obstacles", False))
    speed_fn = getattr(policy, "speed_request", None)
    policy.reset(n, goals.copy(), planner.prm, WORKSPACE)
    trace = Path(trace_path).open("x", encoding="utf-8") if trace_path is not None else None

    def write_trace(kind, **extra):
        if trace is not None:
            row = dict(kind=kind, step=steps, pos=pos.tolist(), vel=vel.tolist(),
                       reached=reached.tolist(), failed_boundary=failed_boundary.tolist(),
                       failed_contact=failed_contact.tolist(), contacts=col_count.tolist(), **extra)
            trace.write(json.dumps(row, allow_nan=False) + "\n")
    try:
        write_trace("initial", obstacles=obstacles.tolist(), radii=radii.tolist(), goals=goals.tolist(),
                    initial_scene_sha256=initial_sha)
        for t in range(max_steps):
            failed = failed_boundary | failed_contact
            active = ~(reached | failed)
            if not active.any():
                break
            steps += 1
            commands = np.zeros_like(pos)
            for i in np.flatnonzero(active):
                old_p, old_v = pos[i].copy(), vel[i].copy()
                if uses_all:
                    vis_o, vis_r = obstacles, radii
                else:
                    mask = visible_mask(old_p, obstacles, radii, sense_radius)
                    vis_o, vis_r = obstacles[mask], radii[mask]
                direction = _check_direction(policy.act(int(i), old_p, old_v, goals[i].copy(), vis_o, vis_r), i, t)
                commands[i] = direction
                v_req = speed_fn(int(i)) if speed_fn is not None else None
                if v_req is None:
                    pos[i], vel[i] = planner.execution_step(old_p, old_v, direction, planner.prm)
                else:
                    if dyn_key == "holo":
                        raise RuntimeError("speed_request is defined for non-holonomic vehicles only")
                    pos[i], vel[i] = speed_step(planner.execution_step, old_p, old_v, direction, v_req, planner.prm)
                diagnostic = validate_transition(old_p, old_v, pos[i], vel[i], planner.prm, dyn_key)
                max_excess = max(max_excess, diagnostic["turn_excess_deg"])
                max_displacement = max(max_displacement, diagnostic["displacement_residual_m"])
                max_elevation = max(max_elevation, diagnostic["elevation_deg"])
                min_speed, max_speed = min(min_speed, diagnostic["speed"]), max(max_speed, diagnostic["speed"])
                path_length[i] += float(np.linalg.norm(pos[i] - old_p))
                updates += 1
                failed_boundary[i] = outside_workspace(pos[i])
            for i in np.flatnonzero(active & ~failed_boundary):
                if len(obstacles) and bool((np.linalg.norm(obstacles - pos[i], axis=1)
                                            < radii + original.R_DR).any()):
                    col_count[i] += 1
                    total_col += 1
                    if first_contact[i] < 0:
                        first_contact[i] = steps
                    failed_contact[i] = col_count[i] > original.COLLISION_BUDGET
            failed = failed_boundary | failed_contact
            peer_active = np.flatnonzero(~(reached | failed))
            for a, i in enumerate(peer_active):
                for j in peer_active[a + 1:]:
                    dd_total += int(np.linalg.norm(pos[i] - pos[j]) < original.DD_THRESH)
            arrival = np.linalg.norm(goals - pos, axis=1) < original.GOAL_RADIUS
            suppressed_goal += int(np.count_nonzero(active & failed & arrival))
            reached = update_reached(reached, failed, arrival)
            terminal_step[active & (reached | failed)] = steps
            write_trace("step", active=active.tolist(), commands=commands.tolist())
    finally:
        if trace is not None:
            trace.close()
    first_contact_reached = reached & (col_count == 0)
    final_distance = np.linalg.norm(goals - pos, axis=1)
    outcomes = []
    for i in range(n):
        reason = ("boundary_failure" if failed_boundary[i] else "obstacle_budget_failure" if failed_contact[i]
                  else "reached" if reached[i] else "timeout")
        outcomes.append(dict(uav=i, outcome=reason, reached=bool(reached[i]),
            reached_first_contact=bool(first_contact_reached[i]), strict=bool(first_contact_reached[i]),
            obstacle_contacts=int(col_count[i]), first_contact_step=int(first_contact[i]),
            terminal_step=int(terminal_step[i]), final_distance_to_goal=float(final_distance[i]),
            path_length=float(path_length[i]), mission_elevation_deg=float(mission_elevation[i]),
            mission_straight_distance=float(mission_distance[i]),
            final_position=pos[i].tolist(), final_velocity=vel[i].tolist()))
    return dict(contract_version=CONTRACT_VERSION, policy=getattr(policy, "name", type(policy).__name__),
        dyn=dyn_key, sense_radius=float(sense_radius), n_uav=n, n_obstacles=int(len(obstacles)),
        fraction=float(reached.mean()), strict=float(first_contact_reached.mean()),
        reached_count=int(reached.sum()), strict_count=int(first_contact_reached.sum()),
        reached_first_contact_count=int(first_contact_reached.sum()),
        boundary_failure_count=int(failed_boundary.sum()),
        obstacle_budget_failure_count=int(failed_contact.sum()),
        timeout_count=int((~(reached | failed_boundary | failed_contact)).sum()),
        col_rate=100.0 * total_col / (steps * n) if steps else 0.0, obstacle_contact_steps=total_col,
        final_distance_sum=float(final_distance.sum()), path_length_sum=float(path_length.sum()),
        dd_col=dd_total, initial_outside=int(outside.sum()),
        initial_projected=int(outside.sum()) if dyn_key != "holo" else 0,
        max_turn_excess_deg=max_excess, max_displacement_residual_m=max_displacement,
        min_executed_speed=min_speed, max_executed_speed=max_speed, max_executed_elevation_deg=max_elevation,
        simultaneous_failure_goal=suppressed_goal, active_uav_updates=updates, episode_steps=steps,
        raw_scene_sha256=raw_sha, initial_scene_sha256=initial_sha, radii_sha256=radii_sha,
        scene_audit=dict(getattr(scene, "audit", {}) or {}), gamma=getattr(scene, "gamma", None),
        seed=getattr(scene, "seed", None), mission_set=getattr(scene, "mission_set", None),
        outcomes=outcomes, elapsed_seconds=time.perf_counter() - started)
