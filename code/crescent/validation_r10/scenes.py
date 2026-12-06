"""Scene generator of validation_r10 with start-goal pairs fixed per seed and nested obstacle fields.

Design:
  * 30 start-goal pairs per seed come from their own RNG stream, independent of gamma.
    15 pairs have |elevation(goal - start)| <= 15 deg ("inside"), 15 have > 15 deg ("outside").
  * Obstacles come from a separate RNG stream. The list for the largest count is generated once
    by sequential rejection sampling; each density takes a prefix, so fields are nested.
  * Every obstacle keeps the original clearance (center distance >= R_OBS + R_DR + 1 m) from ALL
    30 starts and ALL 30 goals of the seed, so both mission sets share one obstacle field.
  * gamma == 0 gives exactly zero obstacles.
Sampling box, 5 m minimum point separation, obstacle spacing 2*R_OBS and radius follow
scripts/pilot_3d_solvability.py (the original generator).
"""
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json

import numpy as np

from validation_r8.engine import original

DENSITIES = [0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
MISSION_SETS = ("inside", "outside")
N_PER_SET = 15
ELEVATION_LIMIT_DEG = 15.0
PAIR_STREAM, OBSTACLE_STREAM = 1001, 2002
MIN_SEP = 5.0
MAX_PAIR_DRAWS = 2_000_000
MAX_OBSTACLE_DRAWS = 2_000_000

R_OBS, R_DR = original.R_OBS, original.R_DR
WORLD = (original.WORLD_XY, original.WORLD_XY, original.WORLD_Z)
CLEARANCE = R_OBS + R_DR + 1.0


@dataclass
class Scene:
    """Arrays are for ONE mission set (n UAVs). Initial velocities are RAW (not projected)."""
    obstacles: np.ndarray
    radii: np.ndarray
    starts: np.ndarray
    goals: np.ndarray
    velocities: np.ndarray
    gamma: float = None
    seed: int = None
    mission_set: str = None
    audit: dict = field(default_factory=dict)


def elevation_deg(starts, goals):
    d = goals - starts
    return np.degrees(np.arctan2(np.abs(d[:, 2]), np.linalg.norm(d[:, :2], axis=1)))


def n_obstacles(gamma):
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")
    return 0 if gamma == 0 else int(original.p3d.compute_n_obstacles_3d(gamma))


def _sha(*named):
    digest = hashlib.sha256()
    for name, value in named:
        a = np.ascontiguousarray(value, dtype="<f8")
        digest.update(json.dumps([name, list(a.shape)], separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _seed_base(seed):
    """All gamma-independent content for a seed (cached; callers must copy)."""
    lo = np.array([R_DR, R_DR, R_DR])
    hi = np.array([WORLD[0] - R_DR, WORLD[1] - R_DR, WORLD[2] - R_DR])
    rng = np.random.default_rng([seed, PAIR_STREAM])
    buckets = {"inside": [], "outside": []}
    starts_all, goals_all = [], []
    pair_draws = 0
    while min(len(b) for b in buckets.values()) < N_PER_SET:
        if pair_draws >= MAX_PAIR_DRAWS:
            raise RuntimeError(f"pair sampling exceeded {MAX_PAIR_DRAWS} draws for seed {seed}")
        pair_draws += 1
        s, g = rng.uniform(lo, hi), rng.uniform(lo, hi)
        if np.linalg.norm(g - s) < MIN_SEP:
            continue
        if starts_all and np.linalg.norm(np.array(starts_all) - s, axis=1).min() < MIN_SEP:
            continue
        if goals_all and np.linalg.norm(np.array(goals_all) - g, axis=1).min() < MIN_SEP:
            continue
        kind = "inside" if elevation_deg(s[None], g[None])[0] <= ELEVATION_LIMIT_DEG else "outside"
        if len(buckets[kind]) >= N_PER_SET:
            continue
        buckets[kind].append((s, g))
        starts_all.append(s)
        goals_all.append(g)
    pairs = {k: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for k, v in buckets.items()}
    anchors = np.concatenate([pairs["inside"][0], pairs["outside"][0],
                              pairs["inside"][1], pairs["outside"][1]])
    n_max = max(n_obstacles(g) for g in DENSITIES)
    orng = np.random.default_rng([seed, OBSTACLE_STREAM])
    olo = np.array([R_OBS] * 3)
    ohi = np.array([WORLD[0] - R_OBS, WORLD[1] - R_OBS, WORLD[2] - R_OBS])
    obs = np.empty((n_max, 3))
    count = obstacle_draws = 0
    while count < n_max:
        if obstacle_draws >= MAX_OBSTACLE_DRAWS:
            raise RuntimeError(f"obstacle sampling infeasible: seed {seed}, {count}/{n_max} after "
                               f"{obstacle_draws} draws")
        obstacle_draws += 1
        c = orng.uniform(olo, ohi)
        if np.linalg.norm(anchors - c, axis=1).min() < CLEARANCE:
            continue
        if count and np.linalg.norm(obs[:count] - c, axis=1).min() < 2.0 * R_OBS:
            continue
        obs[count] = c
        count += 1
    return dict(pairs=pairs, obstacles=obs, pair_draws=pair_draws, obstacle_draws=obstacle_draws,
                n_max=n_max)


VARIANT_SETS = ("inside_cluster", "inside_chain", "inside_cluster_strong")
VARIANT_STREAM = {"inside_cluster": 3003, "inside_chain": 4004, "inside_cluster_strong": 5005}
CLUSTER_SIZE, CLUSTER_SIGMA = 12, 20.0
STRONG_CLUSTER_SIZE, STRONG_CLUSTER_SIGMA = 48, 20.0
CLUSTER_PARAMS = {"inside_cluster": (CLUSTER_SIZE, CLUSTER_SIGMA),
                  "inside_cluster_strong": (STRONG_CLUSTER_SIZE, STRONG_CLUSTER_SIGMA)}
CHAIN_LEN = 5


def _variant_obstacles(kind, n, seed, anchors):
    rng = np.random.default_rng([seed, VARIANT_STREAM[kind], n])
    olo = np.array([R_OBS] * 3)
    ohi = np.array([WORLD[0] - R_OBS, WORLD[1] - R_OBS, WORLD[2] - R_OBS])
    obs, draws = [], 0

    def ok(c, placed):
        if np.any(c < olo) or np.any(c > ohi):
            return False
        if np.linalg.norm(anchors - c, axis=1).min() < CLEARANCE:
            return False
        if placed and np.linalg.norm(np.array(placed) - c, axis=1).min() < 2.0 * R_OBS - 1e-9:
            return False
        return True
    if kind in CLUSTER_PARAMS:
        size, sigma = CLUSTER_PARAMS[kind]
        centers = rng.uniform(olo, ohi, size=(int(np.ceil(n / size)), 3))
        while len(obs) < n:
            draws += 1
            if draws > MAX_OBSTACLE_DRAWS:
                raise RuntimeError(f"cluster sampling infeasible: seed {seed}, n {n}")
            c = centers[rng.integers(len(centers))] + rng.normal(0.0, sigma, 3)
            if ok(c, obs):
                obs.append(c)
    else:
        while len(obs) < n:
            draws += 1
            if draws > MAX_OBSTACLE_DRAWS:
                raise RuntimeError(f"chain sampling infeasible: seed {seed}, n {n}")
            k = min(CHAIN_LEN, n - len(obs))
            start = rng.uniform(olo, ohi)
            th = rng.uniform(0.0, 2.0 * np.pi)
            step = 2.0 * R_OBS * np.array([np.cos(th), np.sin(th), 0.0])
            chain = [start + j * step for j in range(k)]
            trial = list(obs)
            good = True
            for c in chain:
                if not ok(c, trial):
                    good = False
                    break
                trial.append(c)
            if good:
                obs = trial
    return np.array(obs, dtype=float).reshape(-1, 3), draws


def make_scene_variant(kind, gamma, seed):
    base = _seed_base(int(seed))
    n = n_obstacles(gamma)
    anchors = np.concatenate([base["pairs"]["inside"][0], base["pairs"]["outside"][0],
                              base["pairs"]["inside"][1], base["pairs"]["outside"][1]])
    obstacles, draws = _variant_obstacles(kind, n, int(seed), anchors)
    radii = np.full(n, R_OBS, dtype=float)
    starts, goals = (a.copy() for a in base["pairs"]["inside"])
    vel = goals - starts
    vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * original.NH.V_MAX
    audit = dict(n_obstacles=n, variant=kind, variant_draws=draws,
                 scene_sha256=_sha(("obstacles", obstacles), ("radii", radii), ("starts", starts),
                                   ("goals", goals), ("velocities", vel)))
    return Scene(obstacles, radii, starts, goals, vel, gamma=gamma, seed=int(seed), mission_set=kind, audit=audit)


def make_scene_r10(gamma, seed, mission_set):
    if mission_set in VARIANT_SETS:
        return make_scene_variant(mission_set, gamma, seed)
    if mission_set not in MISSION_SETS:
        raise ValueError(f"mission_set must be one of {MISSION_SETS}")
    base = _seed_base(int(seed))
    n = n_obstacles(gamma)
    obstacles = base["obstacles"][:n].copy()
    radii = np.full(n, R_OBS, dtype=float)
    starts, goals = (a.copy() for a in base["pairs"][mission_set])
    vel = goals - starts
    vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * original.NH.V_MAX
    audit = dict(n_obstacles=n, n_obstacles_max=base["n_max"], pair_draws=base["pair_draws"],
                 obstacle_draws=base["obstacle_draws"], pair_stream=PAIR_STREAM,
                 obstacle_stream=OBSTACLE_STREAM,
                 pairs_sha256=_sha(("starts", starts), ("goals", goals)),
                 obstacles_sha256=_sha(("obstacles", obstacles), ("radii", radii)),
                 velocities_sha256=_sha(("velocities", vel)),
                 scene_sha256=_sha(("obstacles", obstacles), ("radii", radii), ("starts", starts),
                                   ("goals", goals), ("velocities", vel)),
                 min_elevation_deg=float(elevation_deg(starts, goals).min()),
                 max_elevation_deg=float(elevation_deg(starts, goals).max()))
    return Scene(obstacles, radii, starts, goals, vel, gamma=gamma, seed=int(seed),
                 mission_set=mission_set, audit=audit)


def check_scene_rules(seed):
    """Return list of rule violations for the seed (empty list = all rules hold)."""
    base = _seed_base(int(seed))
    bad = []
    s_in, g_in = base["pairs"]["inside"]
    s_out, g_out = base["pairs"]["outside"]
    if (elevation_deg(s_in, g_in) > ELEVATION_LIMIT_DEG).any():
        bad.append("inside elevation")
    if (elevation_deg(s_out, g_out) <= ELEVATION_LIMIT_DEG).any():
        bad.append("outside elevation")
    S, G = np.concatenate([s_in, s_out]), np.concatenate([g_in, g_out])
    for name, pts in (("starts", S), ("goals", G)):
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, np.inf)
        if d.min() < MIN_SEP:
            bad.append(f"{name} separation")
    obs = base["obstacles"]
    d = np.linalg.norm(obs[:, None] - obs[None], axis=2)
    np.fill_diagonal(d, np.inf)
    if d.min() < 2.0 * R_OBS:
        bad.append("obstacle spacing")
    anchors = np.concatenate([S, G])
    if np.linalg.norm(obs[:, None] - anchors[None], axis=2).min() < CLEARANCE:
        bad.append("clearance")
    lo, hi = np.full(3, R_OBS), np.array(WORLD) - R_OBS
    if (obs < lo).any() or (obs > hi).any():
        bad.append("obstacle bounds")
    return bad
