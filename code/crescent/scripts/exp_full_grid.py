"""Full-grid runner (density x dynamics model) for KMPL and the reactive APF.

For each dynamics model in DYN_KEYS ("holo", "R7.5", "R15", "R30") and density in GAMMAS, three methods are
run on EVAL_SEEDS: KMPL (KinodynamicPlanner, K=15, H=20), the APF of scripts/nonholo_gate_N1.apf_dir with one
setting (BETA_GRID x D_SAFE_GRID) selected on TUNE_SEEDS (reactive_tuned_fair), and the best setting per seed
(reactive_oracle). One CSV row per (dyn, gamma, seed, method) is appended to OUT_CSV or --out.
Without --dyn, --allow-full-grid is needed to run all four models.

  python exp_full_grid.py --dyn R15 --gammas 0.10 --seeds 42,123 --smoke
"""
import os
import sys
import csv
import time
import argparse
import itertools
import numpy as np

if sys.stdout.encoding is not None and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_CRESCENT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _CRESCENT)

import pilot_3d_solvability as p3d
import nonholo_gate_N1 as NH
from algorithms.kinodynamic_planner import KinodynamicPlanner, nonholo_step
from environments import dynamics as dyn_mod

DYN_KEYS = ["holo", "R7.5", "R15", "R30"]
PLANNER_DYN_KEYS = ("holo", "R7.5", "R15", "R30")
GAMMAS = [0.03, 0.06, 0.10, 0.15, 0.20]
EVAL_SEEDS = [42, 123, 7, 2024, 99, 1, 2, 3, 4, 5]
TUNE_SEEDS = [901, 902, 903]
METHODS = ["kmpl", "reactive_tuned_fair", "reactive_oracle"]

BETA_GRID = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
D_SAFE_GRID = [12.0, 25.0, 40.0]

R_OBS = p3d.OBSTACLE_RADIUS
R_DR = p3d.DRONE_RADIUS
GOAL_RADIUS = p3d.GOAL_RADIUS
N_DRONES = p3d.N_DRONES
COLLISION_BUDGET = p3d.COLLISION_BUDGET
WORLD_XY = p3d.WORLD_XY
WORLD_Z = p3d.WORLD_Z
MAX_STEPS = 700
DD_THRESH = 2.0 * R_DR

OUT_CSV = os.path.join(_CRESCENT, "08_results", "full_grid_2026-07-05.csv")


def _assert_dyn_key_valid(dyn_key):
    if dyn_key not in DYN_KEYS:
        raise ValueError(f"   dyn_key='{dyn_key}'. : {DYN_KEYS}")


def episode_kmpl(gamma, seed, dyn_key, planner):
    """Documentation omitted."""
    rng = np.random.default_rng(seed)
    obstacles = p3d.generate_spheres_3d(gamma, rng)
    pos = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    goals = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    vel = (goals - pos)
    vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * NH.V_MAX
    reached = np.zeros(N_DRONES, dtype=bool)
    frozen = np.zeros(N_DRONES, dtype=bool)
    col_count = np.zeros(N_DRONES, dtype=int)
    total_col = 0
    dd_total = 0
    steps = 0
    for t in range(MAX_STEPS):
        steps = t + 1
        active = ~(reached | frozen)
        if not active.any():
            break
        for i in range(N_DRONES):
            if not active[i]:
                continue
            d_i = planner.plan(pos[i], vel[i], goals[i], obstacles)
            pos[i], vel[i] = planner._rollout_step(pos[i], vel[i], d_i, planner.prm)
            pos[i, 0] = np.clip(pos[i, 0], 0, WORLD_XY)
            pos[i, 1] = np.clip(pos[i, 1], 0, WORLD_XY)
            pos[i, 2] = np.clip(pos[i, 2], 0, WORLD_Z)
        if len(obstacles) > 0:
            for i in range(N_DRONES):
                if reached[i] or frozen[i]:
                    continue
                if np.linalg.norm(obstacles - pos[i], axis=1).min() < R_OBS + R_DR:
                    col_count[i] += 1
                    total_col += 1
                    if col_count[i] > COLLISION_BUDGET:
                        frozen[i] = True
        act = np.where(~(reached | frozen))[0]
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                if np.linalg.norm(pos[act[a]] - pos[act[b]]) < DD_THRESH:
                    dd_total += 1
        reached = reached | (np.linalg.norm(goals - pos, axis=1) < GOAL_RADIUS)
    lenient = float(reached.mean())
    strict = float((reached & (col_count == 0)).mean())
    col_rate = total_col / (steps * N_DRONES) * 100
    return lenient, strict, col_rate, dd_total


def episode_reactive(gamma, seed, dyn_key, beta_mult, d_safe):
    _assert_dyn_key_valid(dyn_key)
    rng = np.random.default_rng(seed)
    obstacles = p3d.generate_spheres_3d(gamma, rng)
    pos = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    goals = p3d.sample_positions_3d(rng, N_DRONES, obstacles=obstacles)
    vel = (goals - pos)
    vel = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9) * NH.V_MAX
    reached = np.zeros(N_DRONES, dtype=bool)
    frozen = np.zeros(N_DRONES, dtype=bool)
    col_count = np.zeros(N_DRONES, dtype=int)
    total_col = 0
    dd_total = 0
    steps = 0
    for t in range(MAX_STEPS):
        steps = t + 1
        active = ~(reached | frozen)
        if not active.any():
            break
        des = NH.apf_dir(pos, goals, obstacles, beta_mult, d_safe)
        for i in range(N_DRONES):
            if not active[i]:
                continue
            pos[i], vel[i] = dyn_mod.step(pos[i], vel[i], des[i], dyn_key)
            pos[i, 0] = np.clip(pos[i, 0], 0, WORLD_XY)
            pos[i, 1] = np.clip(pos[i, 1], 0, WORLD_XY)
            pos[i, 2] = np.clip(pos[i, 2], 0, WORLD_Z)
        if len(obstacles) > 0:
            for i in range(N_DRONES):
                if reached[i] or frozen[i]:
                    continue
                if np.linalg.norm(obstacles - pos[i], axis=1).min() < R_OBS + R_DR:
                    col_count[i] += 1
                    total_col += 1
                    if col_count[i] > COLLISION_BUDGET:
                        frozen[i] = True
        act = np.where(~(reached | frozen))[0]
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                if np.linalg.norm(pos[act[a]] - pos[act[b]]) < DD_THRESH:
                    dd_total += 1
        reached = reached | (np.linalg.norm(goals - pos, axis=1) < GOAL_RADIUS)
    lenient = float(reached.mean())
    strict = float((reached & (col_count == 0)).mean())
    col_rate = total_col / (steps * N_DRONES) * 100
    return lenient, strict, col_rate, dd_total


def select_tuned_config(gamma, dyn_key):
    """Documentation omitted."""
    best_cfg = None
    best_score = -1.0
    for bm, ds in itertools.product(BETA_GRID, D_SAFE_GRID):
        fr = np.mean([episode_reactive(gamma, s, dyn_key, bm, ds)[0] for s in TUNE_SEEDS])
        if fr > best_score:
            best_score = fr
            best_cfg = (bm, ds)
    return best_cfg, best_score


def run_cell(dyn_key, gamma, seeds=EVAL_SEEDS, verbose=True):
    rows = []

    planner = KinodynamicPlanner(R_OBS, R_DR, dyn_key=dyn_key)
    for s in seeds:
        lenient, strict, col_rate, dd = episode_kmpl(gamma, s, dyn_key, planner)
        rows.append(dict(dyn=dyn_key, gamma=gamma, seed=s, method="kmpl", cfg="-",
                          fraction=lenient, strict=strict, col_rate=col_rate, dd_col=dd))

    tuned_cfg, tune_score = select_tuned_config(gamma, dyn_key)
    bm, ds = tuned_cfg
    for s in seeds:
        lenient, strict, col_rate, dd = episode_reactive(gamma, s, dyn_key, bm, ds)
        rows.append(dict(dyn=dyn_key, gamma=gamma, seed=s, method="reactive_tuned_fair",
                          cfg=f"beta{bm}_dsafe{ds}",
                          fraction=lenient, strict=strict, col_rate=col_rate, dd_col=dd))

    for s in seeds:
        best = None
        best_cfg = None
        for bm2, ds2 in itertools.product(BETA_GRID, D_SAFE_GRID):
            m = episode_reactive(gamma, s, dyn_key, bm2, ds2)
            if best is None or m[0] > best[0]:
                best = m
                best_cfg = (bm2, ds2)
        lenient, strict, col_rate, dd = best
        rows.append(dict(dyn=dyn_key, gamma=gamma, seed=s, method="reactive_oracle",
                          cfg=f"beta{best_cfg[0]}_dsafe{best_cfg[1]}",
                          fraction=lenient, strict=strict, col_rate=col_rate, dd_col=dd))

    if verbose:
        kmpl_rows = [r for r in rows if r["method"] == "kmpl"]
        kmpl_fr = np.mean([r["fraction"] for r in kmpl_rows]) if kmpl_rows else float("nan")
        tf_fr = np.mean([r["fraction"] for r in rows if r["method"] == "reactive_tuned_fair"])
        or_fr = np.mean([r["fraction"] for r in rows if r["method"] == "reactive_oracle"])
        kmpl_str = f"{kmpl_fr:.3f}" if kmpl_rows else 'N/A(holo )'
        print(f"[{dyn_key} gamma={gamma:.2f}] kmpl={kmpl_str} "
              f"reactive_tuned_fair={tf_fr:.3f}(cfg={tuned_cfg},tune_score={tune_score:.3f}) "
              f"reactive_oracle={or_fr:.3f} n_seeds={len(seeds)}", flush=True)

    return rows


def _append_csv(rows, path=OUT_CSV):
    fieldnames = ["dyn", "gamma", "seed", "method", "fraction", "strict", "col_rate", "dd_col", "cfg"]
    file_exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})


def parse_args():
    ap = argparse.ArgumentParser(description='Full-grid runner (density x dynamics)')
    ap.add_argument("--dyn", type=str, default=None,
                     help=' dyn_key (: R15). --allow-full-grid .')
    ap.add_argument("--gammas", type=str, default=None,
                     help=' gamma (: 0.10,0.15). GAMMAS .')
    ap.add_argument("--seeds", type=str, default=None,
                     help=' eval seed (: 42,123). EVAL_SEEDS (10).')
    ap.add_argument("--smoke", action="store_true",
                     help=' : 1 dyn x 1 gamma x 2 seed .')
    ap.add_argument("--allow-full-grid", action="store_true",
                     help='4 dyn ( -- , --dyn ).')
    ap.add_argument("--out", type=str, default=None, help=' CSV override (: full_grid_2026-07-05.csv)')
    return ap.parse_args()


def main():
    args = parse_args()
    out_path = args.out if args.out else OUT_CSV

    if args.smoke:
        dyn_list = [args.dyn or "R15"]
        gammas = [float(args.gammas.split(",")[0])] if args.gammas else [0.10]
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else EVAL_SEEDS[:2]
        print(f"=== SMOKE : dyn={dyn_list} gamma={gammas} seeds={seeds} ===")
    else:
        if args.dyn:
            dyn_list = [args.dyn]
        elif args.allow_full_grid:
            dyn_list = DYN_KEYS
        else:
            raise SystemExit(
                ' 4 dyn --allow-full-grid (CPU -- --dyn ). : python exp_full_grid.py --dyn R15'
            )
        gammas = [float(x) for x in args.gammas.split(",")] if args.gammas else GAMMAS
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else EVAL_SEEDS

    print(f"Method: KinodynamicPlanner K=15 (5 yaw x 3 pitch), H=20 (phi_max_deg set by dyn_key)")
    print(f"Grid: dyn={dyn_list} x gamma={gammas} x seeds(n={len(seeds)}) x methods={METHODS}")
    print(f"KMPL dyn: holo is not supported (planner is non-holo only, PLANNER_DYN_KEYS={PLANNER_DYN_KEYS})")

    t_start = time.time()
    all_rows = []
    for dyn_key in dyn_list:
        _assert_dyn_key_valid(dyn_key)
        for gamma in gammas:
            rows = run_cell(dyn_key, gamma, seeds=seeds)
            all_rows.extend(rows)
            _append_csv(rows, path=out_path)

    elapsed = time.time() - t_start
    print(f"\n[saved] {out_path} (rows are appended)")
    print(f"[time] {elapsed:.1f}s (rows={len(all_rows)})")


if __name__ == "__main__":
    main()
