"""


  - obs 29dim / action 3dim (implementer-2)

"""

import numpy as np
import csv
from pathlib import Path

WORLD_XY = 250.0
WORLD_Z = 80.0
DRONE_RADIUS = 1.5
OBSTACLE_RADIUS = 8.0
V_MAX = 10.0
A_MAX = 5.0
F_MAX = 5.0
DT = 0.1
MAX_STEPS = 500
GOAL_RADIUS = 5.0
SENSOR_RANGE = 30.0
COLLISION_BUDGET = 3
N_DRONES = 15
D_SAFE = 12.0
PASS_THRESHOLD = 2 * OBSTACLE_RADIUS + 2 * DRONE_RADIUS

ALPHA = 1.0
BETA = 2.0
THETA = 0.5

OBSTACLE_TYPE = "sphere"
CYL_HEIGHT = 40.0


def sphere_volume(r):
    return (4.0 / 3.0) * np.pi * r ** 3


def compute_n_obstacles_3d(gamma_vol, world_xy=WORLD_XY, world_z=WORLD_Z,
                           r_obs=OBSTACLE_RADIUS):
    """γ_3D (volume occupancy) → n_obs."""
    total_vol = world_xy * world_xy * world_z
    n = int(round(gamma_vol * total_vol / sphere_volume(r_obs)))
    return max(1, n)


def generate_spheres_3d(gamma_vol, rng, world_xy=WORLD_XY, world_z=WORLD_Z,
                        r_obs=OBSTACLE_RADIUS, max_tries=5000):
    """Documentation omitted."""
    n_target = compute_n_obstacles_3d(gamma_vol, world_xy, world_z, r_obs)
    min_dist = 2.0 * r_obs
    lo = np.array([r_obs, r_obs, r_obs])
    hi = np.array([world_xy - r_obs, world_xy - r_obs, world_z - r_obs])
    pts = []
    tries = 0
    while len(pts) < n_target and tries < max_tries:
        cand = rng.uniform(lo, hi)
        if not pts:
            pts.append(cand)
        else:
            arr = np.array(pts)
            d = np.linalg.norm(arr - cand, axis=1)
            if d.min() >= min_dist:
                pts.append(cand)
        tries += 1
    return np.array(pts) if pts else np.zeros((0, 3))


def generate_cylinders_3d(gamma_area, rng, world_xy=WORLD_XY,
                          r_obs=OBSTACLE_RADIUS, max_tries=5000):
    """Documentation omitted."""
    n_target = int(round(gamma_area * world_xy * world_xy / (np.pi * r_obs ** 2)))
    n_target = max(1, n_target)
    min_dist = 2.0 * r_obs
    lo = np.array([r_obs, r_obs])
    hi = np.array([world_xy - r_obs, world_xy - r_obs])
    pts = []
    tries = 0
    while len(pts) < n_target and tries < max_tries:
        cand = rng.uniform(lo, hi)
        if not pts:
            pts.append(cand)
        else:
            arr = np.array(pts)
            if np.linalg.norm(arr - cand, axis=1).min() >= min_dist:
                pts.append(cand)
        tries += 1
    if not pts:
        return np.zeros((0, 3))
    arr = np.array(pts)
    h_col = np.full((len(arr), 1), CYL_HEIGHT)
    return np.hstack([arr, h_col])


def apf_forces_3d_cyl(positions, goals, obstacles):
    """Documentation omitted."""
    n = positions.shape[0]
    to_goal = goals - positions
    dist_goal = np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-9
    g_hat = to_goal / dist_goal
    f_att = ALPHA * g_hat
    f_rep = np.zeros((n, 3))
    f_rot = np.zeros((n, 3))
    if len(obstacles) > 0:
        obs_xy = obstacles[:, :2]
        obs_h = obstacles[:, 2]
        for i in range(n):
            dxy = positions[i, :2] - obs_xy
            dh = np.linalg.norm(dxy, axis=1)
            below_top = positions[i, 2] < obs_h
            near = (dh < D_SAFE) & below_top
            if not near.any():
                continue
            for j in np.where(near)[0]:
                dj = dh[j] + 1e-9
                d_hat = np.array([dxy[j, 0] / dj, dxy[j, 1] / dj, 0.0])
                w = (1.0 / dj - 1.0 / D_SAFE)
                f_rep[i] += BETA * w * d_hat
                tangent = np.array([d_hat[1], -d_hat[0], 0.0])
                if np.dot(tangent[:2], g_hat[i, :2]) < 0:
                    tangent = -tangent
                f_rot[i] += THETA * w * tangent
    forces = f_att + f_rep + f_rot
    mag = np.linalg.norm(forces, axis=1, keepdims=True)
    unit = np.where(mag > 1e-9, forces / (mag + 1e-9), 0.0)
    return (unit * F_MAX).astype(np.float64)


def cyl_collision_mask(pos, obstacles):
    """Documentation omitted."""
    n = pos.shape[0]
    mask = np.zeros(n, dtype=bool)
    if len(obstacles) == 0:
        return mask
    obs_xy = obstacles[:, :2]
    obs_h = obstacles[:, 2]
    for i in range(n):
        dxy = np.linalg.norm(obs_xy - pos[i, :2], axis=1)
        hit = (dxy < OBSTACLE_RADIUS + DRONE_RADIUS) & (pos[i, 2] < obs_h)
        mask[i] = hit.any()
    return mask


def mean_nn_distance(points):
    """Documentation omitted."""
    if len(points) < 2:
        return np.inf
    dists = []
    for i in range(len(points)):
        d = np.linalg.norm(points - points[i], axis=1)
        d[i] = np.inf
        dists.append(d.min())
    return float(np.mean(dists))


def apf_forces_3d(positions, goals, obstacles):
    """

    positions: (N,3), goals: (N,3), obstacles: (M,3)
    """
    n = positions.shape[0]
    forces = np.zeros((n, 3), dtype=np.float64)

    to_goal = goals - positions
    dist_goal = np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-9
    g_hat = to_goal / dist_goal
    f_att = ALPHA * g_hat

    f_rep = np.zeros((n, 3))
    f_rot = np.zeros((n, 3))

    if len(obstacles) > 0:
        for i in range(n):
            d_vec = positions[i] - obstacles
            d = np.linalg.norm(d_vec, axis=1)
            near = d < D_SAFE
            if not near.any():
                continue
            idx = np.where(near)[0]
            for j in idx:
                dj = d[j] + 1e-9
                d_hat = d_vec[j] / dj
                w = (1.0 / dj - 1.0 / D_SAFE)
                f_rep[i] += BETA * w * d_hat
                omega = np.cross(d_hat, g_hat[i])
                on = np.linalg.norm(omega)
                if on < 1e-6:
                    omega = np.array([0.0, 0.0, 1.0])
                    on = 1.0
                omega_hat = omega / on
                tangent = np.cross(omega_hat, d_hat)
                f_rot[i] += THETA * w * tangent

    forces = f_att + f_rep + f_rot
    mag = np.linalg.norm(forces, axis=1, keepdims=True)
    active = mag > 1e-9
    unit = np.where(active, forces / (mag + 1e-9), 0.0)
    return (unit * F_MAX).astype(np.float64)


def sample_positions_3d(rng, n, world_xy=WORLD_XY, world_z=WORLD_Z,
                        min_sep=5.0, obstacles=None, r_obs=OBSTACLE_RADIUS):
    """Documentation omitted."""
    lo = np.array([DRONE_RADIUS, DRONE_RADIUS, DRONE_RADIUS])
    hi = np.array([world_xy - DRONE_RADIUS, world_xy - DRONE_RADIUS,
                   world_z - DRONE_RADIUS])
    pts = []
    tries = 0
    while len(pts) < n and tries < 10000:
        cand = rng.uniform(lo, hi)
        ok = True
        if pts:
            arr = np.array(pts)
            if np.linalg.norm(arr - cand, axis=1).min() < min_sep:
                ok = False
        if ok and obstacles is not None and len(obstacles) > 0:
            if np.linalg.norm(obstacles - cand, axis=1).min() < r_obs + DRONE_RADIUS + 1.0:
                ok = False
        if ok:
            pts.append(cand)
        tries += 1
    while len(pts) < n:
        pts.append(rng.uniform(lo, hi))
    return np.array(pts)


def run_episode(gamma_vol, seed):
    """Documentation omitted."""
    rng = np.random.default_rng(seed)
    is_cyl = (OBSTACLE_TYPE == "cylinder")
    if is_cyl:
        obstacles = generate_cylinders_3d(gamma_vol, rng)
        starts = sample_positions_3d(rng, N_DRONES, obstacles=None)
        goals = sample_positions_3d(rng, N_DRONES, obstacles=None)
    else:
        obstacles = generate_spheres_3d(gamma_vol, rng)
        starts = sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
        goals = sample_positions_3d(rng, N_DRONES, obstacles=obstacles)

    pos = starts.copy()
    vel = np.zeros((N_DRONES, 3))
    reached = np.zeros(N_DRONES, dtype=bool)
    frozen = np.zeros(N_DRONES, dtype=bool)
    col_count = np.zeros(N_DRONES, dtype=int)
    total_collisions = 0
    obs_collisions = 0
    drone_collisions = 0
    steps = 0

    for t in range(MAX_STEPS):
        steps = t + 1
        active = ~(reached | frozen)
        if not active.any():
            break

        if is_cyl:
            forces = apf_forces_3d_cyl(pos, goals, obstacles)
        else:
            forces = apf_forces_3d(pos, goals, obstacles)
        forces[~active] = 0.0

        desired_v = forces / F_MAX * V_MAX
        dv = desired_v - vel
        dv_mag = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-9
        dv_clipped = dv * np.minimum(1.0, (A_MAX * DT) / dv_mag)
        vel = vel + dv_clipped
        vspeed = np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9
        vel = vel * np.minimum(1.0, V_MAX / vspeed)
        vel[~active] = 0.0
        pos = pos + vel * DT

        pos[:, 0] = np.clip(pos[:, 0], 0, WORLD_XY)
        pos[:, 1] = np.clip(pos[:, 1], 0, WORLD_XY)
        pos[:, 2] = np.clip(pos[:, 2], 0, WORLD_Z)

        if len(obstacles) > 0:
            for i in range(N_DRONES):
                if reached[i] or frozen[i]:
                    continue
                d = np.linalg.norm(obstacles - pos[i], axis=1)
                if d.min() < OBSTACLE_RADIUS + DRONE_RADIUS:
                    col_count[i] += 1
                    total_collisions += 1
                    obs_collisions += 1
                    if col_count[i] > COLLISION_BUDGET:
                        frozen[i] = True

        for i in range(N_DRONES):
            if reached[i] or frozen[i]:
                continue
            d = np.linalg.norm(pos - pos[i], axis=1)
            d[i] = np.inf
            if d.min() < 2 * DRONE_RADIUS:
                col_count[i] += 1
                total_collisions += 1
                drone_collisions += 1
                if col_count[i] > COLLISION_BUDGET:
                    frozen[i] = True

        dg = np.linalg.norm(goals - pos, axis=1)
        reached = reached | (dg < GOAL_RADIUS)

    frac = reached.mean()
    col_rate_pct = total_collisions / (steps * N_DRONES) * 100
    return {
        "gamma_vol": gamma_vol,
        "seed": seed,
        "n_obs": len(obstacles),
        "mean_nn": mean_nn_distance(obstacles),
        "fraction": frac,
        "n_reached": int(reached.sum()),
        "n_frozen": int(frozen.sum()),
        "total_collisions": total_collisions,
        "obs_collisions": obs_collisions,
        "drone_collisions": drone_collisions,
        "steps": steps,
        "col_rate_pct": col_rate_pct,
    }


def main():
    gamma_levels = [0.01, 0.02, 0.04, 0.06, 0.08]
    seeds = [42, 123, 7, 2024, 99]

    out_dir = Path(__file__).resolve().parents[1] / "08_results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "pilot_3d_apf_raw.csv"

    rows = []
    print(f"{'gamma':>6} {'seed':>5} {'n_obs':>5} {'meanNN':>7} "
          f"{'frac':>5} {'reach':>5} {'froz':>4} {'col%':>6}")
    print("-" * 60)
    for g in gamma_levels:
        for s in seeds:
            r = run_episode(g, s)
            rows.append(r)
            print(f"{g:>6.2f} {s:>5} {r['n_obs']:>5} {r['mean_nn']:>7.1f} "
                  f"{r['fraction']:>5.2f} {r['n_reached']:>5} "
                  f"{r['n_frozen']:>4} {r['col_rate_pct']:>6.2f}")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('\n=== per-gamma (Fixed APF 3D) ===')
    print(f"{'gamma':>6} {'meanNN':>7} {'frac_mean':>10} {'frac_std':>9} "
          f"{'col%_mean':>10} {'obs_col':>8} {'drone_col':>9}")
    print("-" * 70)
    summary = []
    for g in gamma_levels:
        gr = [r for r in rows if r["gamma_vol"] == g]
        fm = np.mean([r["fraction"] for r in gr])
        fs = np.std([r["fraction"] for r in gr])
        nn = np.mean([r["mean_nn"] for r in gr])
        cm = np.mean([r["col_rate_pct"] for r in gr])
        oc = np.mean([r["obs_collisions"] for r in gr])
        dc = np.mean([r["drone_collisions"] for r in gr])
        summary.append((g, nn, fm, fs, cm))
        print(f"{g:>6.2f} {nn:>7.1f} {fm:>10.3f} {fs:>9.3f} "
              f"{cm:>10.2f} {oc:>8.1f} {dc:>9.1f}")

    print('\n=== Solvability Gate (: fraction 0.6+, NN>19m) ===')
    print(f"  (center-to-center): {PASS_THRESHOLD:.1f}m")
    solvable = [s for s in summary if s[2] >= 0.6]
    if solvable:
        print(f"PASS: {len(solvable)} density fraction 0.6+ "
              f"(gamma={[f'{s[0]:.2f}' for s in solvable]})")
    else:
        best = max(summary, key=lambda s: s[2])
        print(f"FAIL: best fraction={best[2]:.3f} (gamma={best[0]:.2f}) < 0.6")
        print('-> adjust the parameters (gamma or world_z/r_obs)')

    gs = np.array([s[0] for s in summary])
    cs = np.array([s[4] for s in summary])
    if len(gs) >= 2:
        slope, intercept = np.polyfit(gs, cs, 1)
        print(f"\ncollision_rate slope: {slope:.1f} %/gamma_vol "
              f"(intercept {intercept:.1f})")

    print(f"\n: {csv_path}")


if __name__ == "__main__":
    main()
