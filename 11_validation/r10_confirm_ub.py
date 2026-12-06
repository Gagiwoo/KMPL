"""Secondary analysis (pre-specified analysis plan, File S2): VFH+ upper-bound gap. Every VFH+ boundary exit is counted as a
reach (reach_ub = (reached_first_contact_count + boundary_failure_count) / n_uav). The per-cell labels of
r10_confirm_judge.py are recomputed with VFH+ replaced by this upper bound (SurfaceAPF unchanged), Holm over
the 18 rule cells. Any "ahead" sentence in the manuscript is kept only if the label stays "ahead" here.
    python r10_confirm_ub.py --kmpl DIR --surface DIR --vfh DIR [DIR...] --stage-prefix conf_eval
        --seeds 5001... --out FILE
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import r10_confirm_judge as J


def load_ub(dirs, stage_prefix):
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if not k["stage"].startswith(stage_prefix) or k["method"] != "vfh3d":
                continue
            cell = out.setdefault((k["mission_set"], k["dyn"], float(k["gamma"])), {})
            if k["seed"] in cell:
                raise ValueError(f"duplicate {k}")
            cell[k["seed"]] = (x["reached_first_contact_count"] + x["boundary_failure_count"]) / x["n_uav"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmpl", nargs="+", required=True)
    ap.add_argument("--surface", nargs="+", required=True)
    ap.add_argument("--vfh", nargs="+", required=True)
    ap.add_argument("--stage-prefix", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = a.seeds
    K = J.load(a.kmpl, "kmpl", a.stage_prefix)
    S = J.load(a.surface, "surface_apf", a.stage_prefix)
    V = load_ub(a.vfh, a.stage_prefix)
    rows = []
    for ci, dy in enumerate(J.RULE_DYN):
        for gi, g in enumerate(J.RULE_DENS):
            key = ("inside", dy, g)
            k, s, v = J.vec(K, key, seeds), J.vec(S, key, seeds), J.vec(V, key, seeds)
            if k is None or s is None or v is None:
                raise SystemExit(f"INCOMPLETE {key}")
            st = {}
            for j, (name, b) in enumerate({"surface_apf": s, "vfh3d_ub": v}.items()):
                d = k - b
                r1 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 1])
                r2 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 2])
                r3 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 3])
                st[name] = dict(mean=float(d.mean()), p_greater=J.perm_p(d, True, r1), p_less=J.perm_p(d, False, r2),
                                ci95=list(J.boot_ci(d, r3)))
            beh = min(st, key=lambda n: st[n]["p_less"])
            rows.append(dict(dyn=dy, gamma=g, kmpl=float(k.mean()), surface_apf=float(s.mean()), vfh3d_ub=float(v.mean()),
                             gap_ub=float(k.mean() - max(s.mean(), v.mean())),
                             p_ahead=max(st[n]["p_greater"] for n in st), min_mean_ahead=min(st[n]["mean"] for n in st),
                             p_behind=st[beh]["p_less"], behind_mean=-st[beh]["mean"],
                             under010=any(-J.TH < st[n]["ci95"][0] and st[n]["ci95"][1] < J.TH for n in st), tests=st))
    ra = J.holm(np.array([r["p_ahead"] for r in rows]))
    rb = J.holm(np.array([r["p_behind"] for r in rows]))
    for r, x, y in zip(rows, ra, rb):
        if x and r["min_mean_ahead"] >= J.TH - J.EPS:
            r["label"] = "ahead"
        elif y and r["behind_mean"] >= J.TH - J.EPS:
            r["label"] = "behind"
        elif r["under010"]:
            r["label"] = "under010"
        else:
            r["label"] = "undecided"
    Path(a.out).write_text(json.dumps(dict(script="r10_confirm_ub.py", seeds=seeds, rows=rows), indent=1), encoding="ascii")
    for r in rows:
        print(f"{r['dyn']:5s} {r['gamma']:<5} kmpl={r['kmpl']:.3f} vfh_ub={r['vfh3d_ub']:.3f} gap_ub={r['gap_ub']:+.3f} {r['label']}")


if __name__ == "__main__":
    main()
