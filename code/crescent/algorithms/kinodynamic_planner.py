
import numpy as np

G = 9.81
DEFAULT = dict(
    v_min=6.0, v_max=10.0, phi_max_deg=35.0,
    gamma_climb_deg=15.0, a_long=3.0, dt=0.1,
    yaw_offsets_deg=(-60, -30, 0, 30, 60),
    pitch_offsets_deg=(-15, 0, 15),
    horizon=20,
    collision_penalty=1e4,
    r_sense=None,
)

PLANNER_DYN_KEYS = ("holo", "R7.5", "R15", "R30")
_NONHOLO_DYN_KEYS = ("R7.5", "R15", "R30")
_DYN_PHI_MAX_DEG = {"R7.5": 53.66, "R15": 35.0, "R30": 18.79}
_TTC_WEIGHT = 1000.0

_HOLO_A_MAX = 5.0


def _r_min(phi_max_deg, v=10.0, g=G):
    return v ** 2 / (g * np.tan(np.radians(phi_max_deg)))


def _validate_planner_dyn_keys():
    expected_r = {"R7.5": 7.5, "R15": 14.6, "R30": 30.0}
    for key, target_r in expected_r.items():
        r = _r_min(_DYN_PHI_MAX_DEG[key])
        assert abs(r - target_r) < 0.15, (
            f"PLANNER dyn_key='{key}' phi_max_deg={_DYN_PHI_MAX_DEG[key]} → "
            f"R_min={r:.2f}m,  {target_r}m "
        )


_validate_planner_dyn_keys()


def nonholo_step(p, v, des_dir, prm):
    """P,v (3,), des_dir (3,) unit → new p, new v."""
    dt = prm["dt"]; v_min = prm["v_min"]; v_max = prm["v_max"]
    tanphi = np.tan(np.radians(prm["phi_max_deg"]))
    gamma_climb = np.radians(prm["gamma_climb_deg"]); a_long = prm["a_long"]
    speed = np.linalg.norm(v)
    cur = (v / speed) if speed > 1e-6 else des_dir.copy()
    if speed < 1e-6:
        speed = v_min
    omega_max = G * tanphi / max(speed, v_min)
    max_turn = omega_max * dt
    dot = np.clip(np.dot(cur, des_dir), -1, 1)
    angle = np.arccos(dot)
    if angle <= max_turn or angle < 1e-6:
        nd = des_dir.copy()
    else:
        f = max_turn / angle
        nd = (np.sin((1 - f) * angle) * cur + np.sin(f * angle) * des_dir) / np.sin(angle)
    nd = nd / (np.linalg.norm(nd) + 1e-9)
    el = np.arcsin(np.clip(nd[2], -1, 1))
    if abs(el) > gamma_climb:
        hz = nd[:2]; hn = np.linalg.norm(hz) + 1e-9
        nd = np.array([hz[0] / hn * np.cos(gamma_climb), hz[1] / hn * np.cos(gamma_climb),
                       np.sign(el) * np.sin(gamma_climb)])
        nd = nd / (np.linalg.norm(nd) + 1e-9)
    ns = np.clip(speed + np.clip(v_max - speed, -a_long * dt, a_long * dt), v_min, v_max)
    nv = nd * ns
    return p + nv * dt, nv


def _holo_step(p, v, des_dir, prm):
    """Documentation omitted."""
    dt = prm["dt"]; v_max = prm["v_max"]
    desired_v = des_dir * v_max
    dv = desired_v - v
    dvm = np.linalg.norm(dv) + 1e-9
    nv = v + dv * min(1.0, (_HOLO_A_MAX * dt) / dvm)
    sp = np.linalg.norm(nv) + 1e-9
    nv = nv * min(1.0, v_max / sp)
    return p + nv * dt, nv


class KinodynamicPlanner:
    """Documentation omitted."""

    def __init__(self, r_obs, r_drone, dyn_key=None, **overrides):
        if dyn_key is not None:
            assert dyn_key in PLANNER_DYN_KEYS, (
                f"dyn_key='{dyn_key}' invalid. : {PLANNER_DYN_KEYS}"
            )
            assert "phi_max_deg" not in overrides, (
                'dyn_key and phi_max_deg cannot both be given'
            )
            if dyn_key in _NONHOLO_DYN_KEYS:
                overrides = dict(overrides)
                overrides["phi_max_deg"] = _DYN_PHI_MAX_DEG[dyn_key]
        self.dyn_key = dyn_key if dyn_key is not None else "R15"
        self.prm = dict(DEFAULT); self.prm.update(overrides)
        self.ttc_weight = float(self.prm.get("ttc_weight", 0.0))
        self.r_sum = r_obs + r_drone
        self.yaws = np.radians(self.prm["yaw_offsets_deg"])
        self.pitches = np.radians(self.prm["pitch_offsets_deg"])
        self._rollout_step = _holo_step if self.dyn_key == "holo" else nonholo_step

    def _candidates(self, g_hat):
        """Documentation omitted."""
        cands = []
        for yaw in self.yaws:
            cz, sz = np.cos(yaw), np.sin(yaw)
            gh = np.array([g_hat[0] * cz - g_hat[1] * sz, g_hat[0] * sz + g_hat[1] * cz, g_hat[2]])
            for pitch in self.pitches:
                d = gh.copy(); d[2] += np.tan(pitch)
                cands.append(d / (np.linalg.norm(d) + 1e-9))
        return cands

    def plan(self, p, v, goal, obstacles):
        """Documentation omitted."""
        H = self.prm["horizon"]; C = self.prm["collision_penalty"]
        r_sense = self.prm["r_sense"]
        if r_sense is not None and len(obstacles) > 0:
            obstacles = obstacles[np.linalg.norm(obstacles - p, axis=1) < r_sense]
        g_hat = (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
        best_score, best_dir = -1e18, g_hat
        for d in self._candidates(g_hat):
            sp, sv = p.copy(), v.copy(); collided = False; h_surv = H
            for h in range(H):
                sp, sv = self._rollout_step(sp, sv, d, self.prm)
                if len(obstacles) > 0 and np.linalg.norm(obstacles - sp, axis=1).min() < self.r_sum:
                    collided = True; h_surv = h + 1; break
            progress = np.linalg.norm(goal - p) - np.linalg.norm(goal - sp)
            score = progress - (C if collided else 0.0) + self.ttc_weight * h_surv
            if score > best_score:
                best_score, best_dir = score, d
        return best_dir
