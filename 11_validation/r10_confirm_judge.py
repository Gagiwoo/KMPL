"""Confirmatory judgment of the main comparison (pre-specified analysis plan, File S2). Reads run records only.

Frame verdict (same rule as for the development records): per rule cell gap = mean(KMPL) - max(mean SurfaceAPF, mean VFH+);
B if gap < 0.10 in >= 9 of the 18 rule cells (R7.5/R15/R30 x inside x gamma 0.03..0.15).

Per-cell labels (each cell gets exactly one, in this priority order):
  ahead KMPL beats BOTH SurfaceAPF and VFH+: for each baseline b, one-sided sign-flip permutation test
            on the per-seed paired difference d_b = KMPL - b (H1: mean d_b > 0); p_ahead = max over b;
            Holm over the 18 rule cells on p_ahead < 0.05, AND min_b mean(d_b) >= 0.10.
  behind some baseline beats KMPL: p_behind = min over b of the one-sided test (H1: mean d_b < 0),
            Holm over the 18 rule cells on p_behind < 0.05, AND that baseline's mean(-d_b) >= 0.10.
            (Holm over min-p across two baselines is a stated simplification; reported as such.)
  under010 some baseline b has the 95% percentile-bootstrap CI of mean(d_b) strictly inside (-0.10, +0.10).
  undecided none of the above.
The >= 0.10 checks use a 1e-9 tolerance (float sums of 1/15 steps). The frame verdict keeps the
plain comparison of r10_ab_judge.py, so both scripts give the same verdict.
Out-of-rule cells get the same statistics with Holm over all reported cells, as secondary.
Permutation: Monte Carlo sign flips, N_PERM draws, p = (1 + #{mean* >= mean}) / (1 + N_PERM); zeros are
kept (a zero difference flips to zero), so ties need no special rule. Bootstrap: N_BOOT resamples of seeds.
Both use numpy default_rng(RNG_SEED) per cell and test, seeded by a stable cell index.

Run from the crescent directory:
    python../11_validation/r10_confirm_judge.py --kmpl DIR --surface DIR --vfh DIR [DIR...] --stage-prefix dev_eval --seeds 42 123... --out FILE
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

DENS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
RULE_DENS = [0.03, 0.045, 0.06, 0.08, 0.10, 0.15]
RULE_DYN = ["R7.5", "R15", "R30"]
DYNS = ["holo", "R7.5", "R15", "R30"]
TH, ALPHA = 0.10, 0.05
N_PERM, N_BOOT, RNG_SEED = 200000, 10000, 20261117
EPS = 1e-9


def load(dirs, method, stage_prefix):
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if not k["stage"].startswith(stage_prefix) or k["method"] != method:
                continue
            cell = out.setdefault((k["mission_set"], k["dyn"], float(k["gamma"])), {})
            if k["seed"] in cell:
                raise ValueError(f"duplicate {k}")
            cell[k["seed"]] = x["reached_first_contact_count"] / x["n_uav"]
    return out


def vec(table, key, seeds):
    cell = table.get(key, {})
    if set(cell) != set(seeds):
        return None
    return np.array([cell[s] for s in seeds], dtype=float)


def perm_p(d, greater, rng):
    m = d.mean() if greater else -d.mean()
    x = d if greater else -d
    signs = rng.choice((-1.0, 1.0), size=(N_PERM, len(x)))
    ms = (signs * x).mean(axis=1)
    return float((1 + np.count_nonzero(ms >= m - 1e-12)) / (1 + N_PERM))


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    """Holm step-down: returns reject flags in input order."""
    order = np.argsort(ps)
    rej = np.zeros(len(ps), dtype=bool)
    m = len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= ALPHA / (m - rank):
            rej[i] = True
        else:
            break
    return rej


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
    K = load(a.kmpl, "kmpl", a.stage_prefix)
    S = load(a.surface, "surface_apf", a.stage_prefix)
    V = load(a.vfh, "vfh3d", a.stage_prefix)
    rows, missing = [], []
    ci = 0
    for ms in ["inside", "outside"]:
        for dy in DYNS:
            for g in DENS:
                key = (ms, dy, g)
                k, s, v = vec(K, key, seeds), vec(S, key, seeds), vec(V, key, seeds)
                if k is None and s is None and v is None:
                    continue
                if k is None or s is None or v is None:
                    missing.append(list(key))
                    continue
                ci += 1
                base = {"surface_apf": s, "vfh3d": v}
                st = {}
                for j, (name, b) in enumerate(base.items()):
                    d = k - b
                    r1 = np.random.default_rng([RNG_SEED, ci, j, 1])
                    r2 = np.random.default_rng([RNG_SEED, ci, j, 2])
                    r3 = np.random.default_rng([RNG_SEED, ci, j, 3])
                    lo, hi = boot_ci(d, r3)
                    st[name] = dict(mean=float(d.mean()), p_greater=perm_p(d, True, r1),
                                    p_less=perm_p(d, False, r2), ci95=[lo, hi])
                strong = "surface_apf" if s.mean() >= v.mean() else "vfh3d"
                beh = min(st, key=lambda n: st[n]["p_less"])
                rows.append(dict(mission_set=ms, dyn=dy, gamma=g, kmpl=k.mean(), surface_apf=s.mean(), vfh3d=v.mean(),
                                 gap=float(k.mean() - max(s.mean(), v.mean())), strongest=strong,
                                 in_rule=bool(ms == "inside" and dy in RULE_DYN and g in RULE_DENS),
                                 p_ahead=max(st[n]["p_greater"] for n in st),
                                 min_mean_ahead=min(st[n]["mean"] for n in st),
                                 p_behind=st[beh]["p_less"], behind_baseline=beh, behind_mean=-st[beh]["mean"],
                                 under010=any(-TH < st[n]["ci95"][0] and st[n]["ci95"][1] < TH for n in st),
                                 tests=st))
    rule = [r for r in rows if r["in_rule"]]
    if len(rule) != 18:
        raise SystemExit(f"INCOMPLETE: {len(rule)}/18 rule cells, missing {missing}")
    for group in (rule, rows):
        tag = "rule" if group is rule else "all"
        ra = holm(np.array([r["p_ahead"] for r in group]))
        rb = holm(np.array([r["p_behind"] for r in group]))
        for r, x, y in zip(group, ra, rb):
            if tag == "all" and r["in_rule"]:
                continue
            if x and r["min_mean_ahead"] >= TH - EPS:
                lab = "ahead"
            elif y and r["behind_mean"] >= TH - EPS:
                lab = "behind"
            elif r["under010"]:
                lab = "under010"
            else:
                lab = "undecided"
            r["label"], r["holm_family"] = lab, ("rule18" if tag == "rule" else "secondary_all")
    n_small = sum(r["gap"] < TH for r in rule)
    verdict = "B" if n_small >= 9 else "A"
    counts = {lab: sum(r["label"] == lab for r in rule) for lab in ("ahead", "behind", "under010", "undecided")}
    doc = dict(script="r10_confirm_judge.py", seeds=seeds, stage_prefix=a.stage_prefix, threshold=TH, alpha=ALPHA,
               n_perm=N_PERM, n_boot=N_BOOT, rng_seed=RNG_SEED, frame_verdict=verdict, n_gap_below_0p10=n_small,
               rule_label_counts=counts, missing=missing, rows=rows)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(f"frame {verdict} ({n_small}/18 gap<0.10); rule labels {counts}; missing {len(missing)}")
    for r in rows:
        mark = "*" if r["in_rule"] else " "
        print(f"{mark}{r['mission_set']:7s} {r['dyn']:5s} {r['gamma']:<5} gap={r['gap']:+.3f} "
              f"p_ahead={r['p_ahead']:.4f} p_behind={r['p_behind']:.4f} {r['label']}")


if __name__ == "__main__":
    main()
