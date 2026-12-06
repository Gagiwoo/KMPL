"""Stored-record recounts for File S2; no simulation.
(a) Contact-free reach of KMPL, VFH+ and the surface-distance APF when missions whose goal lies within 4 m of a workspace face are excluded.
    Goals come from the scene generator (validation_r10.scenes._seed_base(seed)['pairs']['inside'][1], index = UAV); records: conf_eval_kmpl, conf_eval_vfh_turn, conf_eval_vfh_holo, conf_eval_surface.
(b) First terminating event (obstacle contact, boundary exit, timeout) of each rollout variant in the six variant cells (records conf_eval_kmpl, conf_eval_dwa_s1, conf_eval_dwa_s2, conf_eval_kmpl_k75), of 450 missions.
    python r13_face_goals_variants.py (needs the crescent directory of code version D on sys.path for the scene generator)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, (__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("code").as_posix() + "/crescent"))
from validation_r10 import scenes as S

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r13_start_contacts import index, per_uav, SEEDS

OUT = Path(__file__).resolve().parent / "r13_face_goals_variants_2026-11-21.json"
GAM = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
CELLS6 = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]


def near_face(seed, thr=4.0):
    g = np.asarray(S._seed_base(seed)["pairs"]["inside"][1], float)
    W = np.array(S.WORLD, float)
    d = np.minimum(g, W - g).min(axis=1)
    return {u: bool(d[u] <= thr + 1e-9) for u in range(len(g))}, d


def first_event(o):
    fc, out, _ = o
    if fc >= 0:
        return "contact"
    return {"boundary_failure": "exit", "timeout": "timeout", "reached": "reach"}[out]


def main():
    idx = {m: index(m) for m in ("kmpl", "vfh", "surface", "dwa_s1", "dwa_s2", "k75")}
    nf = {s: near_face(s)[0] for s in SEEDS}
    n_near = sum(sum(v.values()) for v in nf.values())
    res = dict(script="r13_face_goals_variants.py", post_hoc=True, near_face_threshold_m=4.0, n_missions_total=450, n_near_face=n_near, reach=[], variants=[])
    fl = json.loads((Path(__file__).resolve().parent / "r10_gamma0_kmpl_R15_failures_2026-11-19.json").read_text(encoding="utf-8"))
    assert all(nf[f["seed"]][f["uav"]] for f in fl) and len(fl) == 10
    for d in ("holo", "R7.5", "R15", "R30"):
        for g in GAM:
            row = dict(dyn=d, gamma=g)
            for m in ("kmpl", "vfh", "surface"):
                ok_all = ok_ex = n_ex = 0
                for s in SEEDS:
                    rec = per_uav(idx[m][(d, g, s)])
                    for u in range(15):
                        r = rec[u][2]
                        ok_all += r
                        if not nf[s][u]:
                            ok_ex += r; n_ex += 1
                row[m] = dict(all=ok_all / 450, excluded=ok_ex / n_ex, n=n_ex)
            res["reach"].append(row)
    ref = {("R15", 0.10): [(17, 10, 0), (32, 9, 0), (61, 10, 0), (96, 9, 0), (64, 6, 0), (131, 10, 1)]}
    expect = {"kmpl": [(17, 10, 0), (32, 9, 0), (61, 10, 0), (96, 9, 0), (64, 6, 0), (131, 10, 1)],
              "dwa_s1": [(24, 22, 1), (37, 11, 1), (69, 17, 0), (101, 10, 0), (63, 6, 0), (129, 6, 0)],
              "dwa_s2": [(16, 4, 0), (26, 1, 0), (50, 5, 0), (85, 2, 1), (50, 1, 0), (90, 3, 0)],
              "k75": [(16, 2, 0), (32, 2, 0), (60, 3, 0), (97, 8, 0), (59, 5, 0), (128, 6, 0)]}
    for m in ("kmpl", "dwa_s1", "dwa_s2", "k75"):
        for ci, (d, g) in enumerate(CELLS6):
            c = dict(contact=0, exit=0, timeout=0, reach=0)
            for s in SEEDS:
                rec = per_uav(idx[m][(d, g, s)])
                for u in range(15):
                    c[first_event(rec[u])] += 1
            assert c["contact"] + c["exit"] + c["timeout"] + c["reach"] == 450
            assert (c["contact"], c["exit"], c["timeout"]) == expect[m][ci], (m, d, g, c, expect[m][ci])
            res["variants"].append(dict(variant=m, dyn=d, gamma=g, **c))
    OUT.write_text(json.dumps(res, indent=1), encoding="ascii")
    print("near-face missions:", n_near, "of", 450 * 0 + 30 * 15)
    for r in res["reach"]:
        if r["dyn"] == "R15":
            print(r["dyn"], r["gamma"], {m: (round(r[m]["all"], 3), round(r[m]["excluded"], 3)) for m in ("kmpl", "vfh", "surface")}, r["kmpl"]["n"])


if __name__ == "__main__":
    main()
