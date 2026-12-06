"""Motion models for the simulator.

update_kinematic: 2D unicycle update from a force vector (speed from |F|, heading from atan2, turn-rate and
acceleration limits, reflection at the world boundary).
DYN_KEYS and DYN_SPEC: the 3D dynamics models "holo", "R7.5", "R15" and "R30"; each turn-constrained model has a
maximum bank angle phi_max_deg that gives the minimum turn radius v^2 / (g tan phi_max) at 10 m/s (7.5, 14.6
and 30 m), checked at import.
nonholo_step_3d: coordinated-turn step (turn rate g tan phi_max / v, climb angle limited to 15 deg, speed
6 to 10 m/s with 3 m/s^2 longitudinal acceleration, dt 0.1 s).
holo_step_3d: velocity tracking with an acceleration limit (A_MAX) and speed cap 10 m/s.
step(p, v, des_dir, dyn_key): dispatches to the step function of the model.
"""

import numpy as np
from .spaces import V_MAX, A_MAX, OMEGA_MAX, F_MAX, DT, WORLD_SIZE


def update_kinematic(
    positions: np.ndarray,
    headings: np.ndarray,
    velocities: np.ndarray,
    forces: np.ndarray,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """

    - |F| → desired speed (scale to [0, V_MAX])
    - atan2(Fy, Fx) → desired heading
    """
    n = positions.shape[0]
    forces = np.clip(forces, -F_MAX, F_MAX)

    f_magnitude = np.linalg.norm(forces, axis=1)
    desired_speed = np.clip(f_magnitude / F_MAX * V_MAX, 0, V_MAX)
    desired_heading = np.arctan2(forces[:, 1], forces[:, 0])
    zero_force_mask = f_magnitude < 1e-6
    desired_heading = np.where(zero_force_mask, headings, desired_heading)

    heading_diff = _wrap_angle(desired_heading - headings)
    omega = np.clip(heading_diff / dt, -OMEGA_MAX, OMEGA_MAX)
    new_headings = _wrap_angle(headings + omega * dt)

    speed_diff = desired_speed - velocities
    accel = np.clip(speed_diff / dt, -A_MAX, A_MAX)
    new_velocities = np.clip(velocities + accel * dt, 0, V_MAX)

    new_positions = positions.copy()
    new_positions[:, 0] += new_velocities * np.cos(new_headings) * dt
    new_positions[:, 1] += new_velocities * np.sin(new_headings) * dt

    new_positions, new_headings = _reflect_boundary(new_positions, new_headings)

    return new_positions, new_headings, new_velocities


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle to [-π, π]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _reflect_boundary(
    positions: np.ndarray, headings: np.ndarray, world_size: float = WORLD_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Documentation omitted."""
    mask_xlo = positions[:, 0] < 0
    mask_xhi = positions[:, 0] > world_size
    positions[mask_xlo, 0] = -positions[mask_xlo, 0]
    positions[mask_xhi, 0] = 2 * world_size - positions[mask_xhi, 0]
    headings[mask_xlo | mask_xhi] = np.pi - headings[mask_xlo | mask_xhi]
    headings = _wrap_angle(headings)

    mask_ylo = positions[:, 1] < 0
    mask_yhi = positions[:, 1] > world_size
    positions[mask_ylo, 1] = -positions[mask_ylo, 1]
    positions[mask_yhi, 1] = 2 * world_size - positions[mask_yhi, 1]
    headings[mask_ylo | mask_yhi] = -headings[mask_ylo | mask_yhi]
    headings = _wrap_angle(headings)

    return positions, headings


DYN_KEYS = ["holo", "R7.5", "R15", "R30"]

DYN_SPEC = {
    "holo":  {"phi_max_deg": None},
    "R7.5":  {"phi_max_deg": 53.66},
    "R15":   {"phi_max_deg": 35.0},
    "R30":   {"phi_max_deg": 18.79},
}

_G = 9.81
_V_MIN = 6.0
_V_MAX_3D = 10.0
_GAMMA_CLIMB = np.radians(15.0)
_A_LONG = 3.0
_DT_3D = 0.1


def _r_min(phi_max_deg: float, v: float = _V_MAX_3D) -> float:
    """Documentation omitted."""
    return v ** 2 / (_G * np.tan(np.radians(phi_max_deg)))


def _validate_dyn_spec() -> None:
    """Documentation omitted."""
    expected_r = {"R7.5": 7.5, "R15": 14.6, "R30": 30.0}
    for key, target_r in expected_r.items():
        phi = DYN_SPEC[key]["phi_max_deg"]
        r = _r_min(phi)
        assert abs(r - target_r) < 0.15, (
            f"DYN_SPEC['{key}'] phi_max_deg={phi} → R_min={r:.2f}m, "
            f" expected {target_r}m (mismatch)"
        )


_validate_dyn_spec()


def nonholo_step_3d(p: np.ndarray, v: np.ndarray, des_dir: np.ndarray,
                     phi_max_deg: float) -> tuple:
    """

    returns: (p_new, v_new)
    """
    tanphi = np.tan(np.radians(phi_max_deg))
    speed = np.linalg.norm(v)
    if speed < 1e-6:
        cur = des_dir.copy()
        speed = _V_MIN
    else:
        cur = v / speed
    omega_max = _G * tanphi / max(speed, _V_MIN)
    max_turn = omega_max * _DT_3D
    dot = np.clip(np.dot(cur, des_dir), -1, 1)
    angle = np.arccos(dot)
    if angle < 1e-6:
        nd = des_dir.copy()
    elif angle <= max_turn:
        nd = des_dir.copy()
    else:
        f = max_turn / angle
        nd = (np.sin((1 - f) * angle) * cur + np.sin(f * angle) * des_dir) / np.sin(angle)
    nd = nd / (np.linalg.norm(nd) + 1e-9)
    el = np.arcsin(np.clip(nd[2], -1, 1))
    if abs(el) > _GAMMA_CLIMB:
        hz = nd[:2]
        hn = np.linalg.norm(hz) + 1e-9
        nd = np.array([hz[0] / hn * np.cos(_GAMMA_CLIMB), hz[1] / hn * np.cos(_GAMMA_CLIMB),
                       np.sign(el) * np.sin(_GAMMA_CLIMB)])
        nd = nd / (np.linalg.norm(nd) + 1e-9)
    ns = np.clip(speed + np.clip(_V_MAX_3D - speed, -_A_LONG * _DT_3D, _A_LONG * _DT_3D),
                 _V_MIN, _V_MAX_3D)
    nv = nd * ns
    return p + nv * _DT_3D, nv


def holo_step_3d(p: np.ndarray, v: np.ndarray, des_dir: np.ndarray,
                  a_max: float = A_MAX, v_max: float = _V_MAX_3D) -> tuple:
    """Documentation omitted."""
    desired_v = des_dir * v_max
    dv = desired_v - v
    dvm = np.linalg.norm(dv) + 1e-9
    nv = v + dv * min(1.0, (a_max * _DT_3D) / dvm)
    sp = np.linalg.norm(nv) + 1e-9
    nv = nv * min(1.0, v_max / sp)
    return p + nv * _DT_3D, nv


def step(p: np.ndarray, v: np.ndarray, des_dir: np.ndarray, dyn_key: str) -> tuple:
    """Documentation omitted."""
    if dyn_key not in DYN_KEYS:
        raise ValueError(f"   dyn_key='{dyn_key}'. : {DYN_KEYS}")
    if dyn_key == "holo":
        return holo_step_3d(p, v, des_dir)
    phi_max_deg = DYN_SPEC[dyn_key]["phi_max_deg"]
    return nonholo_step_3d(p, v, des_dir, phi_max_deg)
