"""Density at which mean contact-free reach falls to a threshold tau under the segment contact rule (post hoc recount from stored contact records).
Reads confirm/diag_contact_check.json (re-run of the stored evaluation episodes of KMPL, VFH+ and the surface-distance APF with every position recorded;
inside missions, densities 0.06-0.20, seeds 5001-5030): per-seed reach_nc_continuous. Same construction as the sampled-rule table of r10_revision_tables.py
(first density at which the mean is below tau, linear interpolation, 95% percentile bootstrap over seeds, 10,000 resamples) but on the five densities
0.06, 0.08, 0.10, 0.15 and 0.20 only: no segment re-evaluation exists for lower densities. -1 means the mean is already below tau at 0.06; inf means never below up to 0.20.
    python r13_segment_thresholds.py
"""
import json
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

OUT = Path(__file__).resolve().parent / "r13_segment_thresholds_2026-11-21.json"
D5 = [0.06, 0.08, 0.10, 0.15, 0.20]
ARMS = {"kmpl": "kmpl", "vfh": "vfh3d", "surface_apf": "surface_apf"}


def crossing(means, tau):
    if means[0] < tau:
        return -1.0
    for i in range(1, len(D5)):
        if means[i] < tau:
            g0, g1, m0, m1 = D5[i - 1], D5[i], means[i - 1], means[i]
            return g0 + (m0 - tau) * (g1 - g0) / (m0 - m1)
    return float("inf")


def main():
    D = json.loads((rt.C / "diag_contact_check.json").read_text())
    assert D["n"] == 1800 and D["mismatches"] == []
    tab = {}
    for r in D["rows"]:
        tab.setdefault((r["method"], r["dyn"], float(r["gamma"])), {})[r["seed"]] = r["reach_nc_continuous"]
    t5 = json.loads((rt.V / "r10_revision_tables_2026-11-19.json").read_text())["T5_threshold"] if hasattr(rt, "V") else None
    rows, ci = [], 0
    for a, m in ARMS.items():
        for dy in rt.DYNS:
            X = np.stack([np.array([tab[(m, dy, g)][s] for s in rt.SEEDS], float) for g in D5], axis=1)
            ci += 1
            rng = np.random.default_rng([rt.RNG_SEED, 3500 + ci])
            idx = rng.integers(0, len(rt.SEEDS), size=(rt.N_BOOT, len(rt.SEEDS)))
            BM = X[idx].mean(axis=1)
            for tau in rt.TAUS:
                pt = crossing(X.mean(axis=0), tau)
                bs = np.array([crossing(b, tau) for b in BM])
                fin = bs[np.isfinite(bs) & (bs >= 0)]
                rows.append(dict(arm=a, dyn=dy, tau=tau, point=pt, share_below_at_first=float(np.mean(bs < 0)), share_above_020=float(np.mean(np.isinf(bs))),
                                 ci95_finite=([float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))] if len(fin) else None)))
    OUT.write_text(json.dumps(dict(script="r13_segment_thresholds.py", post_hoc=True, densities=D5, rows=rows), indent=1), encoding="ascii")
    for r in rows:
        if r["arm"] == "kmpl" and r["dyn"] in ("R30", "R15", "holo"):
            print(r["dyn"], r["tau"], round(r["point"], 3), r["ci95_finite"], r["share_below_at_first"], r["share_above_020"])


if __name__ == "__main__":
    main()
