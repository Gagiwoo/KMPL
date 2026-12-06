"""A/B judgment on the development evaluation records, with the scope rule fixed before the evaluation runs.

Metric: per (dyn, gamma, mission_set) mean over development evaluation seeds of reached_first_contact_count / n_uav.
Strongest reactive = per cell max(SurfaceAPF, VFH+ 3D). Gap = KMPL - strongest reactive.
Outcome B if gap < 0.10 in at least 9 of the 18 cells (R7.5/R15/R30 x inside x gamma 0.03..0.15).
Borderline 8..10 cells: hold outcome A until the confirmatory run.

Run from the crescent directory:
    python../11_validation/r10_ab_judge.py --kmpl DIR --surface DIR --vfh DIR [DIR...] [--legacy DIR] --out FILE
"""
import argparse
import glob
import json
from pathlib import Path
import numpy as np

SEEDS = [42, 123, 7, 2024, 99, 1, 2, 3, 4, 5]
DENS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
RULE_DENS = [0.03, 0.045, 0.06, 0.08, 0.10, 0.15]
RULE_DYN = ["R7.5", "R15", "R30"]
DYNS = ["holo", "R7.5", "R15", "R30"]


def load(dirs, method=None, stage_prefix="dev_eval"):
    """(mission_set, dyn, gamma) -> {seed: reach}; refuses duplicates."""
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if not k["stage"].startswith(stage_prefix) or (method and k["method"] != method):
                continue
            cell = out.setdefault((k["mission_set"], k["dyn"], float(k["gamma"])), {})
            if k["seed"] in cell:
                raise ValueError(f"duplicate {k}")
            cell[k["seed"]] = x["reached_first_contact_count"] / x["n_uav"]
    return out


def vec(table, key):
    cell = table.get(key, {})
    if set(cell) != set(SEEDS):
        return None
    return np.array([cell[s] for s in SEEDS])


def boot_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmpl", nargs="+", required=True)
    ap.add_argument("--surface", nargs="+", required=True)
    ap.add_argument("--vfh", nargs="+", required=True)
    ap.add_argument("--legacy", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    K = load(a.kmpl, "kmpl")
    S = load(a.surface, "surface_apf")
    V = load(a.vfh, "vfh3d")
    L = load(a.legacy, "legacy_apf") if a.legacy else {}
    rows, n_small, missing = [], 0, []
    for ms in ["inside", "outside"]:
        for d in DYNS:
            for g in DENS:
                key = (ms, d, g)
                k, s, v = vec(K, key), vec(S, key), vec(V, key)
                if k is None and s is None and v is None:
                    continue
                if k is None or s is None or v is None:
                    missing.append(key)
                    continue
                strong_name = "surface_apf" if s.mean() >= v.mean() else "vfh3d"
                strong = s if strong_name == "surface_apf" else v
                gap = k - strong
                lo, hi = boot_ci(gap)
                l = vec(L, key)
                in_rule = ms == "inside" and d in RULE_DYN and g in RULE_DENS
                small = bool(gap.mean() < 0.10)
                if in_rule and small:
                    n_small += 1
                rows.append(dict(mission_set=ms, dyn=d, gamma=g, kmpl=round(k.mean(), 4),
                                 surface_apf=round(s.mean(), 4), vfh3d=round(v.mean(), 4),
                                 legacy_apf=(round(l.mean(), 4) if l is not None else None),
                                 strongest=strong_name, gap=round(gap.mean(), 4),
                                 gap_ci95=[round(lo, 4), round(hi, 4)], in_rule=in_rule,
                                 gap_below_0p10=small))
    n_rule = sum(r["in_rule"] for r in rows)
    if n_rule != 18:
        verdict = f"INCOMPLETE: {n_rule}/18 rule cells present"
    elif n_small >= 9:
        verdict = "B" + (" (borderline 8..10: hold, prepare both frames)" if n_small <= 10 else "")
    else:
        verdict = "A" + (" (borderline 8..10: hold A claim until confirmatory)" if n_small >= 8 else "")
    doc = dict(rule="r10_AB_rule_draft_2026-11-17.md", seeds=SEEDS, n_rule_cells=n_rule,
               n_gap_below_0p10=n_small, verdict=verdict, missing=missing, rows=rows)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(f"verdict {verdict}; rule cells with gap < 0.10: {n_small}/{n_rule}; missing {len(missing)}")
    for r in rows:
        mark = "*" if r["in_rule"] else " "
        print(f"{mark}{r['mission_set']:7s} {r['dyn']:5s} {r['gamma']:<6} K={r['kmpl']:.3f} S={r['surface_apf']:.3f} "
              f"V={r['vfh3d']:.3f} L={r['legacy_apf']} gap={r['gap']:+.3f} {r['gap_ci95']}")


if __name__ == "__main__":
    main()
