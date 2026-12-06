"""Path-existence check with a kinodynamic hybrid A*.

Same simulator as the confirmatory run (validation_r10, code version D):
  scene make_scene_r10(gamma, seed, mission_set): obstacles with per-obstacle radii, starts, goals,
               initial velocities (projected to the climb limit exactly as episode_r10 does)
  dynamics GeofencePlanner(dyn).execution_step with its prm (the transition the planners execute)
  contact ||c - p|| < r_c + R_DR at every 0.1 s state (the simulator's rule); leaving the workspace
               (outside_workspace) is a failure
  goal ||goal - p|| < GOAL_RADIUS
Search: weighted hybrid A*, edge = MACRO transition steps under one commanded direction, heading-relative
yaw x pitch candidates (the transition clamps to the turn and climb limits), voxel + heading key.
Pass 1: WEIGHT 2.2, MAX_EXPAND 60,000. Pass 2 (only missions not found in pass 1): WEIGHT 1.4, 60,000.
Each pass also stops after PASS_SECONDS of wall clock. Certified = found AND replay reaches the goal AND no
point-rule contact or exit on replay AND reached within MAX_STEPS = 700 (the episode limit).
Collision pruning during search uses a KD-tree over obstacle centers (same rule, faster); the replay
check uses the plain numpy rule.
A found path is a certificate that a feasible path exists (it is replayed through the same transition and
checked again). Not found within the budget is "undetermined", never "no path".
The found path is also checked with a continuous (segment-sphere) contact test, reported separately.

    python r10_hybrid_astar.py --dyn R30 --gammas 0.15 0.20 --seeds 5001... --out OUT.json --workers 10
(run from the crescent directory of code version D so that validation_r10 resolves to that code)
"""
import argparse
import heapq
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path.cwd()))

MACRO = 6
CELL = 10.0
N_AZ, N_EL = 16, 5
YAW = np.radians([-45, -20, 0, 20, 45])
PITCH = np.radians([-12, 0, 12])
PASSES = [(2.2, 60000), (1.4, 60000)]
PASS_SECONDS = 900.0
MAX_STEPS = 700


def candidates(vhat):
    out = []
    for yaw in YAW:
        cz, sz = np.cos(yaw), np.sin(yaw)
        gh = np.array([vhat[0] * cz - vhat[1] * sz, vhat[0] * sz + vhat[1] * cz, vhat[2]])
        for pitch in PITCH:
            d = gh.copy()
            d[2] += np.tan(pitch)
            out.append(d / np.linalg.norm(d))
    return out


def key(p, vhat):
    az = int(((np.arctan2(vhat[1], vhat[0]) + np.pi) / (2 * np.pi)) * N_AZ) % N_AZ
    el = min(N_EL - 1, int((np.clip(vhat[2], -1, 1) + 1) / 2 * N_EL))
    return (int(p[0] // CELL), int(p[1] // CELL), int(p[2] // CELL), az, el)


def seg_hits(a, b, obstacles, rsum):
    """Continuous test: does the segment a->b pass within rsum of any obstacle center?"""
    if len(obstacles) == 0:
        return False
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip(((obstacles - a) @ ab) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(obstacles))
    closest = a + t[:, None] * ab
    return bool((np.linalg.norm(obstacles - closest, axis=1) < rsum).any())


def search(p0, v0, goal, obstacles, rsum, step, prm, outside, goal_r, weight, max_expand, max_seconds=None):
    t_start = time.perf_counter()
    tree = cKDTree(obstacles) if len(obstacles) else None
    rmax = float(rsum.max()) if len(obstacles) else 0.0

    def free(p):
        if outside(p):
            return False
        if tree is None:
            return True
        idx = tree.query_ball_point(p, rmax)
        return not (idx and (np.linalg.norm(obstacles[idx] - p, axis=1) < rsum[idx]).any())
    h0 = float(np.linalg.norm(goal - p0))
    heap = [(weight * h0, 0.0, 0, p0.copy(), v0.copy(), [])]
    best, cnt, expand = {}, 0, 0
    while heap and expand < max_expand:
        if max_seconds is not None and expand % 200 == 0 and time.perf_counter() - t_start > max_seconds:
            break
        f, g, _, p, v, dirs = heapq.heappop(heap)
        vh = v / np.linalg.norm(v)
        k = key(p, vh)
        if k in best and best[k] <= g:
            continue
        best[k] = g
        if np.linalg.norm(goal - p) < goal_r:
            return dirs, True, expand
        if len(dirs) >= MAX_STEPS:
            continue
        expand += 1
        for d in candidates(vh):
            sp, sv, ok, seg = p.copy(), v.copy(), True, []
            for _ in range(MACRO):
                sp, sv = step(sp, sv, d, prm)
                seg.append(d)
                if not free(sp):
                    ok = False
                    break
                if np.linalg.norm(goal - sp) < goal_r:
                    break
            if not ok:
                continue
            g2 = g + float(np.linalg.norm(sp - p))
            k2 = key(sp, sv / np.linalg.norm(sv))
            if k2 in best and best[k2] <= g2:
                continue
            cnt += 1
            heapq.heappush(heap, (g2 + weight * float(np.linalg.norm(goal - sp)), g2, cnt, sp, sv, dirs + seg))
    return None, False, expand


def job(args):
    dyn, gamma, seed, ms, uav = args
    from validation_r8.engine import original, project_initial_velocity
    from validation_r9.engine import GeofencePlanner, outside_workspace
    from validation_r10.scenes import make_scene_r10
    sc = make_scene_r10(gamma, seed, ms)
    obstacles = np.asarray(sc.obstacles, float).reshape(-1, 3)
    radii = np.asarray(sc.radii, float)
    rsum = radii + original.R_DR
    pl = GeofencePlanner(dyn)
    vel = np.array(sc.velocities, float)
    if dyn != "holo":
        vel, _ = project_initial_velocity(vel, pl.prm["gamma_climb_deg"])
    p0, v0, goal = np.array(sc.starts, float)[uav], vel[uav], np.array(sc.goals, float)[uav]
    out = dict(dyn=dyn, gamma=gamma, seed=seed, mission_set=ms, uav=uav, found=False, pass_found=None)
    t0 = time.perf_counter()
    for k, (w, cap) in enumerate(PASSES):
        dirs, found, nexp = search(p0, v0, goal, obstacles, rsum, pl.execution_step, pl.prm, outside_workspace,
                                   original.GOAL_RADIUS, w, cap, PASS_SECONDS)
        out[f"expand_pass{k + 1}"] = nexp
        if found:
            out.update(found=True, pass_found=k + 1)
            break
    out["seconds"] = time.perf_counter() - t0
    if out["found"]:
        p, v, point_ok, seg_ok, reached = p0.copy(), v0.copy(), True, True, False
        for d in dirs:
            q, v = pl.execution_step(p, v, d, pl.prm)
            if outside_workspace(q) or (len(obstacles) and (np.linalg.norm(obstacles - q, axis=1) < rsum).any()):
                point_ok = False
            if seg_hits(p, q, obstacles, rsum):
                seg_ok = False
            p = q
            if np.linalg.norm(goal - p) < original.GOAL_RADIUS:
                reached = True
                break
        out.update(replay_reached=reached, replay_point_contact_free=point_ok, replay_segment_contact_free=seg_ok,
                   path_steps=len(dirs))
    out["certified"] = bool(out["found"] and out.get("replay_reached") and out.get("replay_point_contact_free")
                            and out.get("path_steps", MAX_STEPS + 1) <= MAX_STEPS)
    return out


def read_partial(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn", default="R30")
    ap.add_argument("--gammas", nargs="+", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--mission-set", default="inside")
    ap.add_argument("--n-uav", type=int, default=15)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.dyn, g, s, a.mission_set, u) for g in a.gammas for s in a.seeds for u in range(a.n_uav)]
    out = Path(a.out)
    partial = out.with_suffix(".partial.jsonl")
    done = set()
    if partial.exists():
        for r in read_partial(partial):
            done.add((r["dyn"], r["gamma"], r["seed"], r["mission_set"], r["uav"]))
    todo = [j for j in jobs if j not in done]
    print(f"jobs {len(jobs)}, done {len(done)}, todo {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex, partial.open("a", encoding="utf-8") as fh:
        futs = [ex.submit(job, j) for j in todo]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    rows = read_partial(partial)
    doc = dict(script="r10_hybrid_astar.py", macro=MACRO, cell=CELL, yaw_deg=np.degrees(YAW).tolist(),
               pitch_deg=np.degrees(PITCH).tolist(), passes=PASSES, rows=rows)
    out.write_text(json.dumps(doc, indent=1), encoding="ascii")
    for g in a.gammas:
        rr = [r for r in rows if r["gamma"] == g]
        nf = sum(r["found"] for r in rr)
        nc = sum(r["certified"] for r in rr)
        print(f"{a.dyn} g={g}: certified {nc}/{len(rr)} (found {nf}, found-but-not-certified {nf - nc}), "
              f"segment-free among certified {sum(r['certified'] and r.get('replay_segment_contact_free', False) for r in rr)}")


if __name__ == "__main__":
    main()
