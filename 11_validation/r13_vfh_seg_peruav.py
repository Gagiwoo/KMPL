"""Per-UAV segment-contact replay of VFH+ episodes (R30, gamma 0.06/0.08/0.10/0.15), for the exact upper bound that
credits exits and timeouts without a prior contact (r13_vfh_upper_fc_timeouts.py).

Each stored record is re-run with the engine and its trace; the result must equal the record in every field
except elapsed_seconds. The obstacle segment test is the r10_contact_check.py / r13_vfh_upper_fc.py loop (segment
p(t-1) -> p(t) of every executed step of an active UAV against every obstacle sphere of radius r_c + R_DR; the step
at which a UAV leaves the workspace is not tested, as there). Per UAV: outcome, first_contact_step (point rule),
first_segment_contact_step (-1 if none), terminal_step.

    python r13_vfh_seg_peruav.py --records DIR --stage-prefix P --seeds... --out JSONL [--workers 4]
        (cwd: crescent directory of the code version that wrote DIR: D for confirm/, H for r12/r12_x1)
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
TMP = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/r13_measure/tmp_peruav"))
GAMMAS = [0.06, 0.08, 0.1, 0.15]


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
    first_seg = np.full(n, -1, dtype=int)
    prev = init
    for row in rows[1:]:
        p0, p1 = np.asarray(prev["pos"], float), np.asarray(row["pos"], float)
        active = np.asarray(row["active"], bool)
        for i in np.flatnonzero(active):
            if row["failed_boundary"][i]:
                continue
            if first_seg[i] < 0 and len(obstacles) and (seg_point_dist(p0[i], p1[i], obstacles) < rsum).any():
                first_seg[i] = int(row["step"])
        prev = row
    uavs = [dict(uav=o["uav"], outcome=o["outcome"], reached_first_contact=o["reached_first_contact"],
                 first_contact_step=o["first_contact_step"], first_segment_contact_step=int(first_seg[o["uav"]]),
                 terminal_step=o["terminal_step"]) for o in new["outcomes"]]
    return dict(file=os.path.basename(path), method=k["method"], dyn=k["dyn"], gamma=float(k["gamma"]),
                seed=int(k["seed"]), n_uav=n, identical_to_record=not diff, differing_fields=diff, uavs=uavs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--stage-prefix", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = []
    for f in sorted(glob.glob(str(Path(a.records) / "records" / "*.json"))):
        k = json.loads(Path(f).read_text(encoding="utf-8"))["key"]
        if (k["stage"].startswith(a.stage_prefix) and k["method"] == "vfh3d" and k["mission_set"] == "inside"
                and k["dyn"] == "R30" and round(float(k["gamma"]), 4) in GAMMAS and k["seed"] in a.seeds):
            files.append(f)
    print(f"episodes {len(files)}", flush=True)
    with ProcessPoolExecutor(max_workers=min(4, a.workers)) as ex, Path(a.out).open("w", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(job, f) for f in files]):
            fh.write(json.dumps(fu.result()) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
