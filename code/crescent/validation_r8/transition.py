"""Constrained transition of validation_r8; the original transition (kinodynamic_planner.nonholo_step) is not changed.

This is the same speed-directed kinematic model, with explicit feasible-input
validation and numerically stable direction limiting. It is not a flight model.
Workspace boundary handling belongs to the episode runner, not this module.
"""

import numpy as np

from algorithms.kinodynamic_planner import nonholo_step as legacy_step


def _vector(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite vector of shape (3,)")
    return value


def _elevation(direction):
    return np.arctan2(direction[2], np.linalg.norm(direction[:2]))


def _from_angles(yaw, elevation):
    return np.array([np.cos(elevation) * np.cos(yaw),
                     np.cos(elevation) * np.sin(yaw), np.sin(elevation)])


def _angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))


def _project_direction(direction, limit):
    elevation = _elevation(direction)
    if abs(elevation) <= limit:
        return direction.copy()
    return _from_angles(np.arctan2(direction[1], direction[0]),
                        np.clip(elevation, -limit, limit))


def project_initial_velocity(velocity, prm):
    """Project (..., 3) initial velocity elevation, preserving speed and azimuth.

    This explicit initialization operation is separate from corrected_step:
    the transition itself refuses an infeasible initial state. Zero-speed
    initialization is rejected; an exactly vertical vector uses azimuth zero.
    """
    velocity = np.asarray(velocity, dtype=float)
    if velocity.ndim < 1 or velocity.shape[-1] != 3 or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity must be finite with last dimension 3")
    limit = np.radians(float(prm["gamma_climb_deg"]))
    if not 0 <= limit < np.pi / 2:
        raise ValueError("gamma_climb_deg must be in [0, 90)")
    flat = velocity.reshape(-1, 3)
    speeds = np.linalg.norm(flat, axis=1)
    if np.any(speeds <= 0):
        raise ValueError("initial velocity must have positive speed")
    projected = np.array([_project_direction(v / s, limit) * s
                          for v, s in zip(flat, speeds)])
    return projected.reshape(velocity.shape)


def corrected_step(p, v, des_dir, prm):
    """Return unbounded (p + v_new*dt, v_new) for a feasible nonholo state.

    Direction rotation uses a stable orthogonal tangent rather than division by
    sin(angle). For an exact antipode the horizontal positive-yaw tangent is
    chosen deterministically. If elevation projection would exceed the angular
    budget, yaw/elevation interpolation is shortened until both constraints
    hold. This fallback is an explicit numerical convention, not added physics.
    """
    p = _vector(p, "p")
    v = _vector(v, "v")
    desired = _vector(des_dir, "des_dir")
    dt, v_min, v_max = (float(prm[k]) for k in ("dt", "v_min", "v_max"))
    a_long = float(prm["a_long"])
    pitch_limit = np.radians(float(prm["gamma_climb_deg"]))
    bank = np.radians(float(prm["phi_max_deg"]))
    if not (np.all(np.isfinite([dt, v_min, v_max, a_long, pitch_limit, bank]))
            and dt > 0 and 0 < v_min <= v_max and a_long >= 0
            and 0 <= pitch_limit < np.pi / 2 and 0 <= bank < np.pi / 2):
        raise ValueError("invalid kinematic parameters")
    speed = np.linalg.norm(v)
    if not v_min - 1e-9 <= speed <= v_max + 1e-9:
        raise ValueError("initial speed is outside the feasible interval")
    cur = v / speed
    if abs(_elevation(cur)) > pitch_limit + 1e-10:
        raise ValueError("initial elevation is infeasible; project initialization explicitly")
    desired_norm = np.linalg.norm(desired)
    if desired_norm <= 0:
        raise ValueError("des_dir must be nonzero")
    desired = desired / desired_norm
    max_turn = min(np.pi, 9.81 * np.tan(bank) / max(speed, v_min) * dt)
    dot = np.clip(np.dot(cur, desired), -1.0, 1.0)
    tangent = desired - dot * cur
    tangent_norm = np.linalg.norm(tangent)
    angle = np.arctan2(tangent_norm, dot)
    if angle <= max_turn:
        nd = desired.copy()
    elif tangent_norm > 1e-12:
        tangent /= tangent_norm
        nd = cur * np.cos(max_turn) + tangent * np.sin(max_turn)
    else:
        tangent = np.array([-cur[1], cur[0], 0.0])
        tangent /= np.linalg.norm(tangent)
        nd = cur * np.cos(max_turn) + tangent * np.sin(max_turn)
    nd /= np.linalg.norm(nd)
    nd = _project_direction(nd, pitch_limit)

    if _angle(cur, nd) > max_turn + 1e-13:
        yaw0, yaw1 = np.arctan2(cur[1], cur[0]), np.arctan2(nd[1], nd[0])
        dyaw = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
        el0 = np.clip(_elevation(cur), -pitch_limit, pitch_limit)
        del_el = _elevation(nd) - el0
        low, high = 0.0, 1.0
        for _ in range(55):
            fraction = (low + high) / 2
            candidate = _from_angles(yaw0 + fraction * dyaw, el0 + fraction * del_el)
            if _angle(cur, candidate) <= max_turn:
                low = fraction
            else:
                high = fraction
        nd = _from_angles(yaw0 + low * dyaw, el0 + low * del_el)
    new_speed = np.clip(speed + np.clip(v_max - speed, -a_long * dt, a_long * dt),
                        v_min, v_max)
    new_velocity = nd * new_speed
    return p + new_velocity * dt, new_velocity
