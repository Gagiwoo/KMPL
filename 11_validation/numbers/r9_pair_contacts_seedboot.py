"""Inter-UAV pair-contact rate difference, seed-level paired bootstrap.
Reads replay_rows.jsonl (stored replay output, no policy run). Rate = 1000*sum(episodes)/sum(exposure) over densities 0.06..0.20;
paired difference per resample of seeds (same seed draw for both methods). Run: python -I r9_pair_contacts_seedboot.py"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROWS = Path((__import__("pathlib").Path(__file__).resolve().parents[2].joinpath("runs").as_posix() + "/r13_measure/replay_rows.jsonl"))
OUT = Path(__file__).resolve().parent
SEEDS = list(range(5001, 5031)); G = [0.06, 0.08, 0.1, 0.15, 0.2]
DYNS = ["holo", "R7.5", "R15", "R30"]; NB = 10000
tab = {}
for line in ROWS.read_text(encoding="utf-8").splitlines():
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if "pairs" not in r or r["mission_set"] != "inside":
        continue
    tab[(r["method"], r["dyn"], round(r["gamma"], 4), r["seed"])] = r
res = []
for rule in ("fc", "old"):
    def arr(m, dyns):
        E = np.zeros(len(SEEDS)); X = np.zeros(len(SEEDS))
        for dy in dyns:
            for g in G:
                for i, s in enumerate(SEEDS):
                    p = tab[(m, dy, g, s)]["pairs"][rule]
                    E[i] += p["pair_contact_episodes"]; X[i] += p["pair_exposure_s"]
        return E, X
    for gi, (name, dyns) in enumerate([(d, [d]) for d in DYNS] + [("ALL4", DYNS)]):
        rng = np.random.default_rng([20261122, 9, gi, 0 if rule == "fc" else 1])
        idx = rng.integers(0, len(SEEDS), size=(NB, len(SEEDS)))
        rates = {}
        for m in ("kmpl", "vfh3d", "surface_apf"):
            E, X = arr(m, dyns)
            rates[m] = (E, X, 1000 * E.sum() / X.sum(), 1000 * E[idx].sum(1) / X[idx].sum(1))
        row = dict(rule=rule, group=name, n_seeds=30)
        for m in rates:
            E, X, pt, bs = rates[m]
            row[m] = dict(episodes=int(E.sum()), exposure_s=float(X.sum()), rate=float(pt),
                          ci_seed=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        for o in ("vfh3d", "surface_apf"):
            d = rates["kmpl"][3] - rates[o][3]; pt = rates["kmpl"][2] - rates[o][2]
            row[f"kmpl_minus_{o}"] = dict(diff=float(pt), ci_seed=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                          share_resamples_diff_ge0=float((d >= 0).mean()))
        res.append(row)
(OUT / "r9_pair_contacts_seedboot.json").write_text(json.dumps(res, indent=1), encoding="ascii")
for r in res:
    print(r["rule"], r["group"], {m: (r[m]["episodes"], round(r[m]["rate"], 3), [round(x, 3) for x in r[m]["ci_seed"]]) for m in ("kmpl", "vfh3d", "surface_apf")})
    for o in ("vfh3d", "surface_apf"):
        d = r[f"kmpl_minus_{o}"]
        print("   kmpl-", o, f"{d['diff']:+.3f}", [round(x, 3) for x in d["ci_seed"]], "P(d>=0)=%.3f" % d["share_resamples_diff_ge0"])
