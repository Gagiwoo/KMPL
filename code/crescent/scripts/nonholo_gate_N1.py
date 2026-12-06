"""



Arms: (a) reactive APF oracle (β×D_SAFE sweep) (b) scripted kinodynamic lookahead (best-of-K arc)
"""
import os, sys, csv
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CRESCENT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE); sys.path.insert(0, _CRESCENT)
import pilot_3d_solvability as p3d

WORLD_XY = p3d.WORLD_XY; WORLD_Z = p3d.WORLD_Z
R_OBS = p3d.OBSTACLE_RADIUS; R_DR = p3d.DRONE_RADIUS
DT = p3d.DT; GOAL_RADIUS = p3d.GOAL_RADIUS; N_DRONES = p3d.N_DRONES
D_SAFE0 = p3d.D_SAFE; ALPHA = p3d.ALPHA; BETA = p3d.BETA; THETA = p3d.THETA
COLLISION_BUDGET = p3d.COLLISION_BUDGET
MAX_STEPS = 700

G = 9.81; PHI_MAX = np.radians(35.0); TANPHI = np.tan(PHI_MAX)
V_MIN = 6.0; V_MAX = 10.0; GAMMA_CLIMB = np.radians(15.0); A_LONG = 3.0


def apf_dir(pos, goals, obstacles, beta_mult, d_safe):
    """Documentation omitted."""
    n = pos.shape[0]
    to_goal = goals - pos
    g_hat = to_goal / (np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-9)
    f = ALPHA * g_hat.copy()
    if len(obstacles) > 0:
        for i in range(n):
            dv = pos[i] - obstacles; d = np.linalg.norm(dv, axis=1)
            near = d < d_safe
            for j in np.where(near)[0]:
                dj = d[j] + 1e-9; dh = dv[j] / dj
                w = (1.0 / dj - 1.0 / d_safe)
                f[i] += BETA * beta_mult * w * dh
                omega = np.cross(dh, g_hat[i]); on = np.linalg.norm(omega)
                if on < 1e-6:
                    omega = np.array([0.0, 0.0, 1.0]); on = 1.0
                f[i] += THETA * w * np.cross(omega / on, dh)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


def nonholo_step_single(p, v, des_dir):
    """Documentation omitted."""
    speed = np.linalg.norm(v)
    if speed < 1e-6:
        cur = des_dir.copy(); speed = V_MIN
    else:
        cur = v / speed
    omega_max = G * TANPHI / max(speed, V_MIN)
    max_turn = omega_max * DT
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
    if abs(el) > GAMMA_CLIMB:
        hz = nd[:2]; hn = np.linalg.norm(hz) + 1e-9
        nd = np.array([hz[0] / hn * np.cos(GAMMA_CLIMB), hz[1] / hn * np.cos(GAMMA_CLIMB),
                       np.sign(el) * np.sin(GAMMA_CLIMB)])
        nd = nd / (np.linalg.norm(nd) + 1e-9)
    ns = np.clip(speed + np.clip(V_MAX - speed, -A_LONG * DT, A_LONG * DT), V_MIN, V_MAX)
    nv = nd * ns
    return p + nv * DT, nv


def holo_step_single(p, v, des_dir):
    """Documentation omitted."""
    desired_v = des_dir * V_MAX
    dv = desired_v - v
    dvm = np.linalg.norm(dv) + 1e-9
    nv = v + dv * min(1.0, (p3d.A_MAX * DT) / dvm)
    sp = np.linalg.norm(nv) + 1e-9
    nv = nv * min(1.0, V_MAX / sp)
    return p + nv * DT, nv


def lookahead_dir(p, v, goal, obstacles, horizon_steps):
    """Documentation omitted."""
    speed = max(np.linalg.norm(v), V_MIN)
    cur = v / (np.linalg.norm(v) + 1e-9) if np.linalg.norm(v) > 1e-6 else (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
    g_hat = (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
    yaws = np.radians([-60, -30, 0, 30, 60]); pitches = np.radians([-15, 0, 15])
    best_score, best_dir = -1e18, g_hat
    for yaw in yaws:
        cz, sz = np.cos(yaw), np.sin(yaw)
        gh = np.array([g_hat[0] * cz - g_hat[1] * sz, g_hat[0] * sz + g_hat[1] * cz, g_hat[2]])
        for pitch in pitches:
            d = gh.copy(); d[2] += np.tan(pitch); d = d / (np.linalg.norm(d) + 1e-9)
            sp, sv = p.copy(), v.copy(); collided = False
            for h in range(horizon_steps):
                sp, sv = nonholo_step_single(sp, sv, d)
                if len(obstacles) > 0 and np.linalg.norm(obstacles - sp, axis=1).min() < R_OBS + R_DR:
                    collided = True; break
            progress = np.linalg.norm(goal - p) - np.linalg.norm(goal - sp)
            score = progress - (1e4 if collided else 0)
            if score > best_score:
                best_score, best_dir = score, d
    return best_dir


def run_episode(gamma, seed, policy, beta_mult=1.0, d_safe=D_SAFE0, horizon_steps=20, dyn="nonholo"):
    rng = np.random.default_rng(seed)
    obstacles = p3d.generate_spheres_3d(gamma, rng)
    pos = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    goals = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    vel = (goals - pos); vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * V_MAX
    reached = np.zeros(N_DRONES, dtype=bool); frozen = np.zeros(N_DRONES, dtype=bool)
    col_count = np.zeros(N_DRONES, dtype=int); total_col = 0
    step_fn = holo_step_single if dyn == "holo" else nonholo_step_single

    for t in range(MAX_STEPS):
        steps = t + 1
        active = ~(reached | frozen)
        if not active.any():
            break
        if policy == "reactive":
            des = apf_dir(pos, goals, obstacles, beta_mult, d_safe)
        for i in range(N_DRONES):
            if not active[i]:
                continue
            if policy == "lookahead":
                d_i = lookahead_dir(pos[i], vel[i], goals[i], obstacles, horizon_steps)
            else:
                d_i = des[i]
            pos[i], vel[i] = step_fn(pos[i], vel[i], d_i)
            pos[i, 0] = np.clip(pos[i, 0], 0, WORLD_XY); pos[i, 1] = np.clip(pos[i, 1], 0, WORLD_XY)
            pos[i, 2] = np.clip(pos[i, 2], 0, WORLD_Z)
        if len(obstacles) > 0:
            for i in range(N_DRONES):
                if reached[i] or frozen[i]:
                    continue
                if np.linalg.norm(obstacles - pos[i], axis=1).min() < R_OBS + R_DR:
                    col_count[i] += 1; total_col += 1
                    if col_count[i] > COLLISION_BUDGET:
                        frozen[i] = True
        reached = reached | (np.linalg.norm(goals - pos, axis=1) < GOAL_RADIUS)
    return {"gamma": gamma, "seed": seed, "policy": policy, "dyn": dyn,
            "beta_mult": beta_mult, "d_safe": d_safe, "horizon": horizon_steps,
            "fraction": float(reached.mean()), "col_rate_pct": total_col / (steps * N_DRONES) * 100,
            "steps": steps}


def main():
    seeds = [42, 123, 7, 2024, 99]
    gammas = [0.03, 0.06, 0.10]
    rows = []
    summary = {}

    def run_cfg(gamma, policy, **kw):
        rs = [run_episode(gamma, s, policy, **kw) for s in seeds]
        rows.extend(rs)
        return float(np.mean([r["fraction"] for r in rs]))

    for gamma in gammas:
        r_best, r_arg = -1, None
        for bm in [1.0, 2.0, 4.0]:
            for ds in [12.0, 25.0, 40.0]:
                fr = run_cfg(gamma, "reactive", beta_mult=bm, d_safe=ds, dyn="nonholo")
                if fr > r_best:
                    r_best, r_arg = fr, (bm, ds)
        l_best, l_arg = -1, 20
        for hz in [20]:
            fr = run_cfg(gamma, "lookahead", horizon_steps=hz, dyn="nonholo")
            if fr > l_best:
                l_best, l_arg = fr, hz
        h_fr = run_cfg(gamma, "reactive", beta_mult=r_arg[0], d_safe=r_arg[1], dyn="holo")
        summary[gamma] = (r_best, r_arg, l_best, l_arg, h_fr)
        print(f"gamma={gamma}: reactive_best={r_best:.3f}@{r_arg}  lookahead_best={l_best:.3f}@h{l_arg}  "
              f"holo_anchor={h_fr:.3f}  headroom={l_best-r_best:+.3f}", flush=True)

    out = os.path.join(_CRESCENT, "08_results", "nonholo_gate_N1_2026-07-03.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n_pass = sum(1 for g in gammas if (summary[g][2] - summary[g][0]) >= 0.10)
    solvable = any(summary[g][2] >= 0.5 for g in gammas)
    go = (n_pass >= 2) and solvable
    print(f"\n=== N1 GATE ===")
    print(f" headroom>=+0.10: {n_pass}/3 (need 2)")
    print(f"  lookahead≥0.5 solvability: {solvable}")
    print(f" VERDICT: {'GO: non-holo headroom' if go else 'NO-GO'}")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
