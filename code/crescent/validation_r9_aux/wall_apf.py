"""Reactive APF with a six-face workspace repulsion term (auxiliary comparator).

The tuned APF of validation_r9 has no boundary information. This policy adds, to the unchanged
obstacle-based steering vector of scripts/nonholo_gate_N1.apf_dir, one
repulsive term per workspace face with the same functional form and the same
BETA*beta_mult weight as the obstacle term. Nothing else
changes: scene generation, center-geofence failure, transition, event priority
and the 18-setting bank are those of validation_r9.

Face k acts only inside the band rho_k = min(d_safe, distance of the goal to
face k): the term vanishes at the goal, so a goal sampled close to a face stays
reachable (goals are sampled down to 1.5 m from every face; a band equal to
d_safe would have blocked them). A vehicle farther from every face than its
band, or wall_gain = 0, yields a direction bit-identical to apf_dir; the
obstacle part below reproduces apf_dir line by line for that reason.
"""
import numpy as np

from validation_r9.engine import original

WALL_CONTRACT = "r9-apf-wall-sixface-v2"
WALL_GAIN = 1.0
WALL_BAND = "min(d_safe, goal_face_distance)"
BOUNDS = (float(original.WORLD_XY), float(original.WORLD_XY), float(original.WORLD_Z))
ZERO_DIAGNOSTICS = dict(prediction_candidates=0, prediction_boundary_candidates=0,
                        prediction_failure_candidates=0, selected_prediction_boundary=0,
                        all_prediction_failure=0, prediction_state_evaluations=0)


def face_bands(p, goal, d_safe, bounds=BOUNDS):
    """Yield (vehicle distance, band, inward sign, axis) for the six faces."""
    upper = np.asarray(bounds, dtype=float)
    for axis in range(3):
        for distance, goal_distance, sign in ((p[axis], goal[axis], 1.0),
                                              (upper[axis] - p[axis], upper[axis] - goal[axis], -1.0)):
            yield float(distance), float(min(d_safe, max(goal_distance, 0.0))), sign, axis


def apf_dir_walls(pos, goals, obstacles, beta_mult, d_safe, wall_gain=WALL_GAIN, bounds=BOUNDS):
    """Unit steering direction: original attraction, obstacle and rotation terms plus walls.

    Face k adds BETA*beta_mult*wall_gain*(1/d_k - 1/rho_k) along the inward normal when
    the vehicle center is closer to the face than rho_k = min(d_safe, goal-to-face distance).
    The distance is taken from the vehicle center because the validation_r9 geofence fails on the
    center. Faces receive no rotation term.
    """
    NH = original.NH
    pos = np.asarray(pos, dtype=float)
    goals = np.asarray(goals, dtype=float)
    obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
    if pos.ndim != 2 or pos.shape[1] != 3 or goals.shape != pos.shape:
        raise ValueError("pos and goals must be (n,3) arrays of equal shape")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(goals)) and np.all(np.isfinite(obstacles))):
        raise ValueError("positions, goals and obstacles must be finite")
    if not (np.isfinite(beta_mult) and beta_mult > 0 and np.isfinite(d_safe) and d_safe > 0):
        raise ValueError("beta_mult and d_safe must be positive finite")
    if not (np.isfinite(wall_gain) and wall_gain >= 0):
        raise ValueError("wall_gain must be nonnegative finite")
    upper = np.asarray(bounds, dtype=float)
    if upper.shape != (3,) or not np.all(np.isfinite(upper)) or np.any(upper <= 0):
        raise ValueError("bounds must be three positive finite extents")
    n = pos.shape[0]
    to_goal = goals - pos
    g_hat = to_goal / (np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-9)
    f = NH.ALPHA * g_hat.copy()
    if len(obstacles) > 0:
        for i in range(n):
            dv = pos[i] - obstacles; d = np.linalg.norm(dv, axis=1)
            near = d < d_safe
            for j in np.where(near)[0]:
                dj = d[j] + 1e-9; dh = dv[j] / dj
                w = (1.0 / dj - 1.0 / d_safe)
                f[i] += NH.BETA * beta_mult * w * dh
                omega = np.cross(dh, g_hat[i]); on = np.linalg.norm(omega)
                if on < 1e-6:
                    omega = np.array([0.0, 0.0, 1.0]); on = 1.0
                f[i] += NH.THETA * w * np.cross(omega / on, dh)
    for i in range(n):
        for distance, band, sign, axis in face_bands(pos[i], goals[i], d_safe, upper):
            if band > 0.0 and distance < band:
                dk = max(distance, 0.0) + 1e-9
                w = (1.0 / dk - 1.0 / band)
                normal = np.zeros(3); normal[axis] = sign
                f[i] += NH.BETA * beta_mult * wall_gain * w * normal
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


class WallAPFPolicy:
    """Per-vehicle reactive policy for validation_r9_aux.driver.episode(policy_factory=...).

    plan() returns a finite unit direction and reports the six validation_r9 prediction counters
    as zeros, because the policy predicts nothing. Inputs are never mutated.
    """
    def __init__(self, physics, beta_mult, d_safe, wall_gain=WALL_GAIN):
        self.prm = dict(physics.prm)
        cfg = np.asarray([beta_mult, d_safe], dtype=float)
        if cfg.shape != (2,) or not np.all(np.isfinite(cfg)) or np.any(cfg <= 0):
            raise ValueError("APF configuration must be positive finite (beta_mult, d_safe)")
        if not (np.isfinite(wall_gain) and wall_gain >= 0):
            raise ValueError("wall_gain must be nonnegative finite")
        self.beta_mult, self.d_safe, self.wall_gain = float(cfg[0]), float(cfg[1]), float(wall_gain)
        self.last_diagnostics = dict(ZERO_DIAGNOSTICS)
        self.wall_active_decisions = 0
        self.decisions = 0

    def plan(self, p, v, goal, obstacles):
        p = np.asarray(p, dtype=float); goal = np.asarray(goal, dtype=float)
        if p.shape != (3,) or goal.shape != (3,):
            raise ValueError("p and goal must be (3,) vectors")
        direction = apf_dir_walls(p[None, :], goal[None, :], obstacles,
                                  self.beta_mult, self.d_safe, self.wall_gain)[0]
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise RuntimeError("Wall-APF produced a nonfinite direction")
        self.wall_active_decisions += int(any(band > 0.0 and distance < band
                                              for distance, band, _, _ in face_bands(p, goal, self.d_safe)))
        self.decisions += 1
        self.last_diagnostics = dict(ZERO_DIAGNOSTICS)
        return direction
