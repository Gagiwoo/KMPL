"""Shared replay worker of the r13 measurement scripts. Measurement replays only.

Every job re-runs one stored confirmatory evaluation record (<runs>/confirm/conf_eval_*)
with the engine of code version D (episode_r10) and the record's own method, params, dyn, gamma, seed,
mission set, max_steps and sense_radius. Nothing in the decision path is changed:
  pitch (r13_pitch_collapse_eval.py) wraps KMPL's planner.plan exactly as
            r10_pitch_collapse_diag.py does (the original plan() is called and its output returned) and
            counts, per decision, the analytic pitch-candidate collapse and the distinct rollout endpoints.
  contacts (r13_pair_contacts_fc.py) writes the engine's built-in trace (trace_path) and counts UAV
            pair contacts twice from it: (old) with the r10_contact_check.py peer rule, which keeps a UAV
            after its first obstacle contact until its fourth, and (fc) under first-contact termination,
            where a UAV also leaves the peer set at the step of its first obstacle contact.
Reproduction check: the replayed result must equal the stored record in every field except
elapsed_seconds (compared after a JSON round trip, as the record was written).

Rows are appended to <runs>/r13_measure/replay_rows.jsonl (one per record file;
resumable). Trace files go to r13_measure/tmp and are deleted after parsing.

    python r13_replay_common.py run [--only pitch|contacts] [--workers 8] (cwd: crescent directory of code version D)
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
C = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
OUT = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/r13_measure"))
ROWS = OUT / "replay_rows.jsonl"
TMP = OUT / "tmp"
SEEDS = list(range(5001, 5031))
EVAL_DIRS = ["conf_eval_kmpl", "conf_eval_vfh_turn", "conf_eval_vfh_holo", "conf_eval_surface"]
PITCH_DYNS = ["R7.5", "R15", "R30"]
PITCH_MAIN = [(ms, d, g) for ms in ("inside", "outside") for d in PITCH_DYNS for g in (0.03, 0.10)]
PITCH_EXTRA = [("inside", d, g) for d in PITCH_DYNS for g in (0.06, 0.15, 0.20)]
CONTACT_METHODS = ["kmpl", "vfh3d", "surface_apf"]
CONTACT_DYNS = ["holo", "R7.5", "R15", "R30"]
CONTACT_GAMMAS = [0.06, 0.08, 0.10, 0.15, 0.20]


def index_records():
    idx = {}
    for d in EVAL_DIRS:
        for f in sorted(glob.glob(str(C / d / "records" / "*.json"))):
            k = json.loads(Path(f).read_text(encoding="utf-8"))["key"]
            if not k["stage"].startswith("conf_eval"):
                continue
            key = (k["method"], k["mission_set"], k["dyn"], round(float(k["gamma"]), 4), int(k["seed"]))
            if key in idx:
                raise ValueError(f"duplicate record {key}")
            idx[key] = f
    return idx


def build_jobs(only=None):
    idx = index_records()
    jobs = {}

    def add(key, flag):
        f = idx.get(key)
        if f is None:
            raise ValueError(f"missing record {key}")
        jobs.setdefault(f, set()).add(flag)
    if only in (None, "pitch"):
        for (ms, d, g) in PITCH_MAIN + PITCH_EXTRA:
            for s in SEEDS:
                add(("kmpl", ms, d, round(g, 4), s), "pitch")
    if only in (None, "contacts"):
        for m in CONTACT_METHODS:
            for d in CONTACT_DYNS:
                for g in CONTACT_GAMMAS:
                    for s in SEEDS:
                        add((m, "inside", d, round(g, 4), s), "contacts")
    return jobs


def pitch_wrap(pl, stats):
    """Same measurement as r10_pitch_collapse_diag.py; the original plan() decides."""
    climb = pl.prm["gamma_climb_deg"]
    orig = pl.plan

    def plan(p, v, goal, obstacles):
        g_hat = (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
        cands = pl._candidates(g_hat)
        elev = [math.degrees(math.asin(max(-1.0, min(1.0, c[2])))) for c in cands]
        k = len(pl.pitches)
        groups = [elev[i:i + k] for i in range(0, len(elev), k)]
        analytic = all(min(gr) > climb for gr in groups) or all(max(gr) < -climb for gr in groups)
        ends = []
        for c in cands:
            sp, sv = p.copy(), v.copy()
            for _ in range(pl.prm["horizon"]):
                sp, sv = pl._rollout_step(sp, sv, c, pl.prm)
            ends.append(sp)
        ends = np.array(ends)
        n6 = len({tuple(np.round(e, 6)) for e in ends})
        n3 = len({tuple(np.round(e, 3)) for e in ends})
        e_goal = math.degrees(math.asin(max(-1.0, min(1.0, g_hat[2]))))
        stats["decisions"] += 1
        stats["analytic"] += int(analytic)
        stats["lt15_1e6"] += int(n6 < len(cands)); stats["le5_1e6"] += int(n6 <= len(pl.yaws))
        stats["lt15_1e3"] += int(n3 < len(cands)); stats["le5_1e3"] += int(n3 <= len(pl.yaws))
        stats["elev_abs_gt30"] += int(abs(e_goal) > 30.0)
        return orig(p, v, goal, obstacles)
    pl.plan = plan


def count_pairs(rows, dd_thresh, dt, seg_seg_min):
    """Pair contacts from the trace. old: r10_contact_check.py rule verbatim. fc: a UAV also leaves the peer
    set at the step where its obstacle-contact count first becomes positive (first-contact termination).
    Everything else (point distance < DD_THRESH after the step, unordered pairs, run logic, exposure =
    dt x number of peer pairs per step, continuous segment test) is identical for both."""
    out = {}
    for rule in ("old", "fc"):
        pair_run = {}
        steps = eps = cont = 0
        exposure = 0.0
        prev = rows[0]
        for row in rows[1:]:
            p0, p1 = np.asarray(prev["pos"], float), np.asarray(row["pos"], float)
            active = np.asarray(row["active"], bool)
            reached_old = np.asarray(prev["reached"], bool)
            failed_new = np.asarray(row["failed_boundary"], bool) | np.asarray(row["failed_contact"], bool)
            if rule == "fc":
                failed_new = failed_new | (np.asarray(row["contacts"], int) > 0)
            peers = np.flatnonzero(~(reached_old | failed_new))
            exposure += dt * len(peers) * (len(peers) - 1) / 2
            for a_i, i in enumerate(peers):
                for j in peers[a_i + 1:]:
                    hit = float(np.linalg.norm(p1[i] - p1[j])) < dd_thresh
                    if hit:
                        steps += 1
                        if not pair_run.get((i, j), False):
                            eps += 1
                    pair_run[(i, j)] = hit
                    if active[i] and active[j] and seg_seg_min(p0[i], p1[i], p0[j], p1[j]) < dd_thresh:
                        cont += 1
            for (i, j) in list(pair_run):
                if i not in peers or j not in peers:
                    pair_run[(i, j)] = False
            prev = row
        out[rule] = dict(pair_contact_episodes=int(eps), dd_col_steps=int(steps),
                         pair_contact_steps_continuous=int(cont), pair_exposure_s=float(exposure))
    return out


def job(path, flags):
    from validation_r8.engine import original
    from validation_r9.engine import GeofencePlanner
    from validation_r10.engine import episode_r10
    from validation_r10.runner import make_policy
    from validation_r10.scenes import make_scene_r10
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from r10_contact_check import seg_seg_min
    t0 = time.perf_counter()
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    k = rec["key"]
    scene = make_scene_r10(k["gamma"], k["seed"], k["mission_set"])
    pol = make_policy(k["method"], rec["params"], k["dyn"])
    stats = None
    if "pitch" in flags:
        stats = dict(decisions=0, analytic=0, lt15_1e6=0, le5_1e6=0, lt15_1e3=0, le5_1e3=0, elev_abs_gt30=0)
        pitch_wrap(pol.planner, stats)
    tpath = None
    if "contacts" in flags:
        TMP.mkdir(parents=True, exist_ok=True)
        tpath = TMP / (Path(path).stem + f".{os.getpid()}.jsonl")
        if tpath.exists():
            tpath.unlink()
    try:
        res = episode_r10(scene, k["dyn"], pol, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"],
                          trace_path=tpath)
        trace = None
        if tpath is not None:
            trace = [json.loads(x) for x in tpath.read_text(encoding="utf-8").splitlines()]
    finally:
        if tpath is not None and tpath.exists():
            tpath.unlink()
    new = json.loads(json.dumps(res, sort_keys=True, allow_nan=False))
    ref = rec["result"]
    diff = sorted(f for f in set(ref) | set(new) if f != "elapsed_seconds" and ref.get(f) != new.get(f))
    row = dict(file=os.path.basename(path), flags=sorted(flags), method=k["method"], dyn=k["dyn"],
               gamma=float(k["gamma"]), seed=int(k["seed"]), mission_set=k["mission_set"], n_uav=int(new["n_uav"]),
               identical_to_record=not diff, differing_fields=diff, dd_col_record=int(ref["dd_col"]),
               reach_fc=ref["reached_first_contact_count"] / ref["n_uav"], replay_seconds=time.perf_counter() - t0)
    if stats is not None:
        row["pitch"] = stats
    if trace is not None:
        dt = float(GeofencePlanner(k["dyn"]).prm["dt"])
        row["pairs"] = count_pairs(trace, original.DD_THRESH, dt, seg_seg_min)
        row["uav_with_contact"] = int(sum(o["obstacle_contacts"] > 0 for o in new["outcomes"]))
    return row


def read_rows(path=ROWS):
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["file"]] = r
    return rows


def run(only, workers):
    if workers > 8:
        raise SystemExit("at most 8 workers")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(only)
    done = read_rows()
    todo = []
    for f, flags in jobs.items():
        r = done.get(os.path.basename(f))
        if r is None or not set(flags) <= set(r["flags"]):
            todo.append((f, flags | (set(r["flags"]) if r else set())))
    todo.sort(key=lambda x: (0 if "__kmpl__" in x[0] else 1, -float(Path(x[0]).stem.split("__")[4])))
    print(f"jobs {len(jobs)}, done {len(jobs) - len(todo)}, todo {len(todo)}", flush=True)
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex, ROWS.open("a", encoding="utf-8") as fh:
        futs = [ex.submit(job, f, fl) for f, fl in todo]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0 or not r["identical_to_record"]:
                print(f"{n}/{len(todo)} {time.time() - t0:.0f}s last={r['file']} identical={r['identical_to_record']}",
                      flush=True)
    print(f"run done {n} jobs in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "count"])
    ap.add_argument("--only", choices=["pitch", "contacts"], default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "count":
        jobs = build_jobs(a.only)
        print(len(jobs), sum("pitch" in f for f in jobs.values()), sum("contacts" in f for f in jobs.values()),
              sum(f == {"pitch", "contacts"} for f in jobs.values()))
        return
    run(a.only, a.workers)


if __name__ == "__main__":
    main()
