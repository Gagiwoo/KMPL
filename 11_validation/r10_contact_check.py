"""Continuous obstacle-contact check and UAV pair-contact episodes, without changing any decision.

Each selected confirmatory record is re-run with the engine (episode_r10) of the code version that wrote it and its built-in
trace (trace_path); the re-run result must equal the stored record (checked, else the episode is flagged).
Contacts never change the trajectory before the first contact, so the first-contact metric under a
continuous check is exact from the trace:
  obstacle for every executed step of an active UAV, the segment p(t-1) -> p(t) is tested against every
                   obstacle sphere of radius r_c + R_DR (closest point on the segment). A UAV counts as
                   "reached without contact (continuous)" iff it reached and neither the point rule nor the
                   segment rule found a contact up to its terminal step.
  pairs with the engine's peer set (not reached before the step and not failed after it), per step
                   point distance < DD_THRESH (the engine's dd_col rule) and the continuous closest approach of
                   the two straight segments within the step. Reported: contact steps (== dd_col), distinct
                   contact episodes (maximal runs of consecutive contact steps per pair), pair exposure
                   (sum over steps of peer pairs x dt, pair-seconds) and episodes per 1000 pair-seconds.
Trace files are written to a temporary folder and deleted after parsing.

    python r10_contact_check.py --records DIR [DIR...] --stage-prefix conf_eval --gammas 0.06... --seeds 5001... --out OUT.json --workers 10 (run from the crescent directory of the code version that wrote the records: D for confirm/)
"""
import argparse
import glob
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))


def seg_point_dist(a, b, pts):
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(pts))
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def seg_seg_min(a0, a1, b0, b1):
    """Closest distance between two points moving linearly over the same step (relative motion)."""
    d0, d1 = a0 - b0, a1 - b1
    dd = d1 - d0
    L2 = float(dd @ dd)
    t = 0.0 if L2 == 0 else float(np.clip(-(d0 @ dd) / L2, 0.0, 1.0))
    return float(np.linalg.norm(d0 + t * dd))


def job(path):
    from validation_r8.engine import original
    from validation_r10.engine import episode_r10
    from validation_r10.runner import make_policy
    from validation_r9.engine import GeofencePlanner
    from validation_r10.scenes import make_scene_r10
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    k = rec["key"]
    scene = make_scene_r10(k["gamma"], k["seed"], k["mission_set"])
    pol = make_policy(k["method"], rec["params"], k["dyn"])
    fd, tpath = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    os.remove(tpath)
    try:
        res = episode_r10(scene, k["dyn"], pol, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"],
                          trace_path=tpath)
        rows = [json.loads(x) for x in Path(tpath).read_text(encoding="utf-8").splitlines()]
    finally:
        if os.path.exists(tpath):
            os.remove(tpath)
    same = (res["outcomes"] == rec["result"]["outcomes"] and res["dd_col"] == rec["result"]["dd_col"])
    init = rows[0]
    obstacles = np.asarray(init["obstacles"], float).reshape(-1, 3)
    rsum = np.asarray(init["radii"], float) + original.R_DR
    n = len(init["pos"])
    seg_contact = np.zeros(n, dtype=bool)
    prev = init
    dt = float(GeofencePlanner(k["dyn"]).prm["dt"])
    pair_run = {}
    pair_steps = pair_eps = pair_cont_steps = 0
    exposure = 0.0
    for row in rows[1:]:
        p0, p1 = np.asarray(prev["pos"], float), np.asarray(row["pos"], float)
        active = np.asarray(row["active"], bool)
        for i in np.flatnonzero(active):
            if row["failed_boundary"][i]:
                continue
            if len(obstacles) and (seg_point_dist(p0[i], p1[i], obstacles) < rsum).any():
                seg_contact[i] = True
        reached_old = np.asarray(prev["reached"], bool)
        failed_new = np.asarray(row["failed_boundary"], bool) | np.asarray(row["failed_contact"], bool)
        peers = np.flatnonzero(~(reached_old | failed_new))
        exposure += dt * len(peers) * (len(peers) - 1) / 2
        for a_i, i in enumerate(peers):
            for j in peers[a_i + 1:]:
                hit = float(np.linalg.norm(p1[i] - p1[j])) < original.DD_THRESH
                if hit:
                    pair_steps += 1
                    if not pair_run.get((i, j), False):
                        pair_eps += 1
                pair_run[(i, j)] = hit
                if active[i] and active[j] and seg_seg_min(p0[i], p1[i], p0[j], p1[j]) < original.DD_THRESH:
                    pair_cont_steps += 1
        for (i, j) in list(pair_run):
            if i not in peers or j not in peers:
                pair_run[(i, j)] = False
        prev = row
    assert pair_cont_steps >= pair_steps, (path, pair_cont_steps, pair_steps)
    out = res["outcomes"]
    rfc_point = np.array([o["reached_first_contact"] for o in out])
    rfc_cont = rfc_point & ~seg_contact
    return dict(file=os.path.basename(path), method=k["method"], dyn=k["dyn"], gamma=k["gamma"], seed=k["seed"],
                mission_set=k["mission_set"], identical_to_record=bool(same), n_uav=n,
                reach_nc_point=float(rfc_point.mean()), reach_nc_continuous=float(rfc_cont.mean()),
                lost_by_continuous=int((rfc_point & seg_contact).sum()),
                dd_col_steps=int(pair_steps), dd_col_record=int(rec["result"]["dd_col"]),
                pair_contact_episodes=int(pair_eps), pair_contact_steps_continuous=int(pair_cont_steps),
                pair_exposure_s=float(exposure))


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
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--stage-prefix", required=True)
    ap.add_argument("--gammas", nargs="+", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--mission-set", default="inside")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = []
    for d in a.records:
        for f in sorted(glob.glob(str(Path(d) / "records" / "*.json"))):
            k = json.loads(Path(f).read_text(encoding="utf-8"))["key"]
            if (k["stage"].startswith(a.stage_prefix) and k["mission_set"] == a.mission_set
                    and float(k["gamma"]) in a.gammas and k["seed"] in a.seeds):
                files.append(f)
    out = Path(a.out)
    partial = out.with_suffix(".partial.jsonl")
    done = set()
    if partial.exists():
        done = {r["file"] for r in read_partial(partial)}
    todo = [f for f in files if os.path.basename(f) not in done]
    print(f"episodes {len(files)}, done {len(done)}, todo {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex, partial.open("a", encoding="utf-8") as fh:
        futs = [ex.submit(job, f) for f in todo]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    rows = read_partial(partial)
    bad = [r["file"] for r in rows if not r["identical_to_record"] or r["dd_col_steps"] != r["dd_col_record"]]
    out.write_text(json.dumps(dict(script="r10_contact_check.py", n=len(rows), mismatches=bad, rows=rows), indent=1),
                   encoding="ascii")
    print(f"done {len(rows)}, mismatches {len(bad)}")
    cells = sorted({(r["method"], r["dyn"], r["gamma"]) for r in rows})
    for m, d, g in cells:
        rr = [r for r in rows if (r["method"], r["dyn"], r["gamma"]) == (m, d, g)]
        p = np.mean([r["reach_nc_point"] for r in rr])
        c = np.mean([r["reach_nc_continuous"] for r in rr])
        eps = sum(r["pair_contact_episodes"] for r in rr)
        ex = sum(r["pair_exposure_s"] for r in rr)
        print(f"{m:12s} {d:5s} g={g:<5} point={p:.3f} cont={c:.3f} d={c - p:+.3f} pair_eps={eps} "
              f"per1000s={1000 * eps / ex if ex else 0:.2f}")


if __name__ == "__main__":
    main()
