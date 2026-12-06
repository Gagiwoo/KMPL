"""Post hoc diagnostic: depth of the contacts found by the segment rule.

Same 1800 evaluation episodes as diag_contact_check.json (KMPL, VFH+ turn/holo, surface APF; holo, R7.5, R15, R30;
gamma 0.06-0.20; seeds 5001-5030; inside; code version D), replayed with the engine trace exactly as
r10_contact_check.py job(). For every UAV, over every trace step at which it was active (up to and including its
terminal step), skipping the rows where it has just left the workspace (as job()):
  seg_min = min over steps and obstacles of (seg_point_dist(p(t-1), p(t), c) - (r_c + R_DR)) (< 0: segment contact)
  pt_min = min over the same steps and obstacles of (||p(t) - c|| - (r_c + R_DR)) (< 0: point contact)
lost (by the segment rule) = reached_first_contact and seg_min < 0; must equal lost_by_continuous of
diag_contact_check.json per episode. Hypothesis threshold delta = sqrt(R^2 + (v dt / 2)^2) - R = 0.0131 m.

    python r16_segment_depth.py run [--workers 4] (cwd: crescent directory of code version D; resumable)
    python r16_segment_depth.py summarize (writes r16_segment_depth_2026-11-21.json)
Stops submitting new episodes as soon as the file stop_marker.txt in the runs folder contains "stop".
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
V = Path(__file__).resolve().parent
sys.path.insert(0, str(V))
RUNS = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
C = RUNS / "confirm"
OUT = RUNS / "r13_measure" / "seg_depth.jsonl"
TMP = RUNS / "r13_measure" / "tmp_depth"
STOPFILE = RUNS / "stop_marker.txt"
DELTA = 0.0131
METHODS = ["kmpl", "vfh3d", "surface_apf"]
DYNS = ["holo", "R7.5", "R15", "R30"]


def stop_seen():
    if os.environ.get("R16_DEPTH_NOSTOP") == "1":
        return False
    try:
        return "stop" in STOPFILE.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return False


def job(path):
    from validation_r8.engine import original
    from validation_r10.engine import episode_r10
    from validation_r10.runner import make_policy
    from validation_r10.scenes import make_scene_r10
    from r10_contact_check import seg_point_dist
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    k = rec["key"]
    scene = make_scene_r10(k["gamma"], k["seed"], k["mission_set"])
    pol = make_policy(k["method"], rec["params"], k["dyn"])
    TMP.mkdir(parents=True, exist_ok=True)
    tpath = TMP / (Path(path).stem + f".{os.getpid()}.jsonl")
    if tpath.exists():
        tpath.unlink()
    try:
        res = episode_r10(scene, k["dyn"], pol, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"],
                          trace_path=tpath)
        rows = [json.loads(x) for x in tpath.read_text(encoding="utf-8").splitlines()]
    finally:
        if tpath.exists():
            tpath.unlink()
    new = json.loads(json.dumps(res, sort_keys=True, allow_nan=False))
    diff = sorted(f for f in set(rec["result"]) | set(new) if f != "elapsed_seconds" and rec["result"].get(f) != new.get(f))
    init = rows[0]
    obstacles = np.asarray(init["obstacles"], float).reshape(-1, 3)
    rsum = np.asarray(init["radii"], float) + original.R_DR
    n = len(init["pos"])
    seg_min = np.full(n, np.inf)
    pt_min = np.full(n, np.inf)
    prev = init
    for row in rows[1:]:
        p0, p1 = np.asarray(prev["pos"], float), np.asarray(row["pos"], float)
        active = np.asarray(row["active"], bool)
        for i in np.flatnonzero(active):
            if row["failed_boundary"][i] or not len(obstacles):
                continue
            seg_min[i] = min(seg_min[i], float((seg_point_dist(p0[i], p1[i], obstacles) - rsum).min()))
            pt_min[i] = min(pt_min[i], float((np.linalg.norm(obstacles - p1[i], axis=1) - rsum).min()))
        prev = row
    out = []
    for o in new["outcomes"]:
        i = o["uav"]
        out.append(dict(file=os.path.basename(path), method=k["method"], dyn=k["dyn"], gamma=float(k["gamma"]),
                        seed=int(k["seed"]), uav=i, identical_to_record=not diff, outcome=o["outcome"],
                        reached_first_contact=o["reached_first_contact"], first_contact_step=o["first_contact_step"],
                        terminal_step=o["terminal_step"],
                        seg_min=None if not np.isfinite(seg_min[i]) else float(seg_min[i]),
                        pt_min=None if not np.isfinite(pt_min[i]) else float(pt_min[i]),
                        lost=bool(o["reached_first_contact"] and np.isfinite(seg_min[i]) and seg_min[i] < 0)))
    return out


def files():
    diag = json.loads((C / "diag_contact_check.json").read_text())["rows"]
    dirs = {"kmpl": ["conf_eval_kmpl"], "vfh3d": ["conf_eval_vfh_turn", "conf_eval_vfh_holo"],
            "surface_apf": ["conf_eval_surface"]}
    out = []
    for m in METHODS:
        for r in sorted((r for r in diag if r["method"] == m), key=lambda r: -r["gamma"]):
            for d in dirs[m]:
                p = C / d / "records" / r["file"]
                if p.exists():
                    out.append(str(p))
                    break
            else:
                raise SystemExit(f"record not found {r['file']}")
    return out


def done_files():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["file"])
            except json.JSONDecodeError:
                pass
    return done


def run(workers):
    workers = min(int(os.environ.get("R16_DEPTH_MAXW", "4")), workers)
    todo = [f for f in files() if os.path.basename(f) not in done_files()]
    print(f"todo {len(todo)} {time.strftime('%H:%M:%S')}", flush=True)
    t0 = time.time()
    n = 0
    stopped = False
    with ProcessPoolExecutor(max_workers=workers) as ex, OUT.open("a", encoding="utf-8") as fh:
        pending = set()
        it = iter(todo)
        while True:
            while len(pending) < workers and not stopped:
                if stop_seen():
                    stopped = True
                    print(f"stop marker seen, no new submissions {time.strftime('%H:%M:%S')}", flush=True)
                    break
                f = next(it, None)
                if f is None:
                    break
                pending.add(ex.submit(job, f))
            if not pending:
                break
            dn, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for fu in dn:
                rows = fu.result()
                fh.write("".join(json.dumps(r) + "\n" for r in rows))
                fh.flush()
                n += 1
                if n % 50 == 0:
                    print(f"{n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
            if not stopped and stop_seen():
                stopped = True
                print(f"stop marker seen, no new submissions {time.strftime('%H:%M:%S')}", flush=True)
    print(f"run end: {n} episodes this run, stopped={stopped} {time.strftime('%H:%M:%S')}", flush=True)


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def summarize():
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]
    diag = {r["file"]: r for r in json.loads((C / "diag_contact_check.json").read_text())["rows"]}
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["file"], []).append(r)
    ep_ident = sum(all(r["identical_to_record"] for r in v) for v in by_ep.values())
    lost_mismatch = sorted(f for f, v in by_ep.items() if sum(r["lost"] for r in v) != diag[f]["lost_by_continuous"])
    missing = sorted(set(diag) - set(by_ep))
    tab = []
    for m in METHODS:
        for dy in DYNS:
            xs = [r for r in rows if r["method"] == m and r["dyn"] == dy]
            if not xs:
                continue
            lost = [r for r in xs if r["lost"]]
            depth = np.array([-r["seg_min"] for r in lost])
            ok = [r for r in xs if r["reached_first_contact"]]
            pt = np.array([r["pt_min"] for r in ok if r["pt_min"] is not None])
            seg_all = np.array([r["seg_min"] for r in xs if r["seg_min"] is not None])
            tab.append(dict(method=m, dyn=dy, episodes=len({r["file"] for r in xs}), uavs=len(xs),
                            lost=len(lost), depth_median=q(depth, 50), depth_p90=q(depth, 90), depth_p99=q(depth, 99),
                            depth_max=float(depth.max()) if len(depth) else None,
                            share_depth_lt_delta=float((depth < DELTA).mean()) if len(depth) else None,
                            reached_point_rule=len(ok), pt_min_median=q(pt, 50), pt_min_p10=q(pt, 10), pt_min_p1=q(pt, 1),
                            pt_min_min=float(pt.min()) if len(pt) else None,
                            n_pt_min_lt_delta=int((pt < DELTA).sum()),
                            share_pt_min_lt_delta=float((pt < DELTA).mean()) if len(pt) else None,
                            all_uav_seg_min_median=q(seg_all, 50),
                            all_uav_n_seg_contact=int((seg_all < 0).sum())))
    doc = dict(script="r16_segment_depth.py", post_hoc=True, delta_m=DELTA,
               episodes=len(by_ep), episodes_identical_to_record=ep_ident, episodes_missing=len(missing),
               lost_count_mismatches_vs_diag=lost_mismatch,
               note=("depth = -seg_min of UAVs lost by the segment rule (reached under the point rule, segment contact); "
                     "pt_min over UAVs reached contact-free under the point rule"),
               table=tab)
    p = V / "r16_segment_depth_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(f"episodes {len(by_ep)} identical {ep_ident} missing {len(missing)} lost mismatches {len(lost_mismatch)}")
    for t in tab:
        f = lambda x: "-" if x is None else f"{x:.4f}"
        print(f"{t['method']:12s} {t['dyn']:5s} lost {t['lost']:4d} depth med {f(t['depth_median'])} p90 {f(t['depth_p90'])} "
              f"p99 {f(t['depth_p99'])} max {f(t['depth_max'])} <delta {f(t['share_depth_lt_delta'])} | reached {t['reached_point_rule']} "
              f"pt_min med {f(t['pt_min_median'])} p1 {f(t['pt_min_p1'])} n<delta {t['n_pt_min_lt_delta']}")
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
