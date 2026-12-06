"""Confirmatory DWA factor-chain judgment (pre-specified analysis plan, File S2). Reads run records only.

Arms per cell (inside, DWA cells only): KMPL (fixed settings), dwa_s1 (speed 10, DWA objective), dwa_s2 (speeds {6, 10},
tuned weights), kmpl_k75 (75 directions, KMPL objective). s1 and s2 are told apart by the record params
(speeds [10] vs [6, 10]).

Primary: d = arm - KMPL per seed (paired), two-sided sign-flip permutation test
  p = min(1, 2 * min(p_greater, p_less)) with the same Monte Carlo test as r10_confirm_judge.py;
  Holm over all (arm, cell) comparisons present (3 arms x 6 cells = 18).
  Label per comparison, in this order:
    higher Holm reject and mean(d) > 0
    lower Holm reject and mean(d) < 0
    equiv 90% percentile-bootstrap CI of mean(d) strictly inside (-0.05, +0.05) (TOST at 0.05)
    undecided otherwise
  s1 always uses the best weight without (1,0,0) (r10_confirm_plans.py dwa_select), so it is never KMPL by
  construction; every arm must be present in every cell (exactly 18 primary comparisons, else INCOMPLETE).
  The equivalence label is not multiplicity-corrected across the 18 comparisons (stated simplification).
Secondary (Holm over the 6 cells, separate family):
  s2 - K75 two-sided, same test. Only if s2 - K75 is "higher" may the text say the s2 gain comes from the
            speed option rather than from more rollouts per decision (KMPL 15, s1 15, s2 30, K75 75).
  flight steps per UAV (active_uav_updates / n_uav), paired s2 - KMPL mean and 95% bootstrap CI,
  descriptive only.
Run from anywhere:
    python r10_confirm_dwa_judge.py --kmpl DIR --dwa DIR [DIR...] --k75 DIR --kmpl-prefix conf_eval
        --dwa-prefix conf_eval_dwa --seeds 5001... --out FILE
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from r10_confirm_judge import ALPHA, N_BOOT, RNG_SEED, holm, perm_p

CELLS = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]
MARGIN = 0.05
ARMS = ["dwa_s1", "dwa_s2", "kmpl_k75"]


def arm_of(rec):
    k, p = rec["key"], rec.get("params", {})
    if k["method"] == "kmpl":
        return "kmpl"
    if k["method"] == "kmpl_k75":
        return "kmpl_k75"
    if k["method"] == "dwa":
        sp = [float(x) for x in p["speeds"]]
        if sp == [10.0]:
            return "dwa_s1"
        if sp == [6.0, 10.0]:
            return "dwa_s2"
        raise ValueError(f"unknown DWA speeds {sp}")
    return None


def load(dirs, prefix, want):
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if not k["stage"].startswith(prefix) or k["mission_set"] != "inside":
                continue
            arm = arm_of(r)
            if arm not in want:
                continue
            cell = (k["dyn"], float(k["gamma"]))
            if cell not in CELLS:
                continue
            slot = out.setdefault(arm, {}).setdefault(cell, {})
            if k["seed"] in slot:
                raise ValueError(f"duplicate {arm} {k}")
            slot[k["seed"]] = dict(reach=x["reached_first_contact_count"] / x["n_uav"],
                                   steps=x["active_uav_updates"] / x["n_uav"],
                                   timeout=x["timeout_count"], boundary=x["boundary_failure_count"],
                                   weights=p if (p := r.get("params", {}).get("weights")) is None else list(p))
    return out


def vec(tab, arm, cell, seeds, field="reach"):
    c = tab.get(arm, {}).get(cell)
    if c is None:
        return None
    if set(c) != set(seeds):
        raise SystemExit(f"INCOMPLETE {arm} {cell}: {len(c)}/{len(seeds)} seeds")
    return np.array([c[s][field] for s in seeds], dtype=float)


def boot(d, rng, lo_pct, hi_pct):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, lo_pct)), float(np.percentile(m, hi_pct))


def two_sided(d, rng1, rng2):
    return min(1.0, 2.0 * min(perm_p(d, True, rng1), perm_p(d, False, rng2)))


def weights_of(tab, arm, cell):
    c = tab.get(arm, {}).get(cell, {})
    ws = {json.dumps(v["weights"]) for v in c.values()}
    return json.loads(ws.pop()) if len(ws) == 1 else sorted(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmpl", nargs="+", required=True)
    ap.add_argument("--dwa", nargs="+", required=True)
    ap.add_argument("--k75", nargs="+", required=True)
    ap.add_argument("--kmpl-prefix", required=True)
    ap.add_argument("--dwa-prefix", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", nargs="*", default=None, help="test only: DYN:GAMMA subset of the 6 cells")
    a = ap.parse_args()
    global CELLS
    if a.cells:
        CELLS = [(c.split(":")[0], float(c.split(":")[1])) for c in a.cells]
    seeds = a.seeds
    T = load(a.kmpl, a.kmpl_prefix, {"kmpl"})
    T.update(load(a.dwa, a.dwa_prefix, {"dwa_s1", "dwa_s2"}))
    T.update(load(a.k75, a.dwa_prefix, {"kmpl_k75"}))
    comps, sec = [], []
    for ci, cell in enumerate(CELLS):
        k = vec(T, "kmpl", cell, seeds)
        if k is None:
            raise SystemExit(f"INCOMPLETE kmpl {cell}")
        w2 = weights_of(T, "dwa_s2", cell)
        for ai, arm in enumerate(ARMS):
            x = vec(T, arm, cell, seeds)
            if x is None:
                raise SystemExit(f"INCOMPLETE {arm} {cell}")
            d = x - k
            r = [np.random.default_rng([RNG_SEED, 1007, ci, ai, j]) for j in range(4)]
            comps.append(dict(dyn=cell[0], gamma=cell[1], arm=arm, weights=weights_of(T, arm, cell) if arm != "kmpl_k75" else None,
                              kmpl=float(k.mean()), arm_mean=float(x.mean()), mean_diff=float(d.mean()),
                              p=two_sided(d, r[0], r[1]), ci90=boot(d, r[2], 5, 95), ci95=boot(d, r[3], 2.5, 97.5),
                              timeouts=int(sum(T[arm][cell][s]["timeout"] for s in seeds)),
                              boundary=int(sum(T[arm][cell][s]["boundary"] for s in seeds))))
        s2, k75 = vec(T, "dwa_s2", cell, seeds), vec(T, "kmpl_k75", cell, seeds)
        d = s2 - k75
        r = [np.random.default_rng([RNG_SEED, 1008, ci, j]) for j in range(3)]
        st = vec(T, "dwa_s2", cell, seeds, "steps") - vec(T, "kmpl", cell, seeds, "steps")
        sec.append(dict(dyn=cell[0], gamma=cell[1], s2_weights=w2, s1_weights=weights_of(T, "dwa_s1", cell),
                        s1_weights_differ=weights_of(T, "dwa_s1", cell) != w2, s2_minus_k75=float(d.mean()),
                        p=two_sided(d, r[0], r[1]), ci95=boot(d, r[2], 2.5, 97.5),
                        flight_steps_s2_minus_kmpl=float(st.mean()),
                        flight_steps_ci95=boot(st, np.random.default_rng([RNG_SEED, 1009, ci]), 2.5, 97.5)))
    tested = [c for c in comps if c["p"] is not None]
    if not a.cells:
        assert len(tested) == 18, len(tested)
    rej = holm(np.array([c["p"] for c in tested]))
    for c, x in zip(tested, rej):
        if x and c["mean_diff"] > 0:
            c["label"] = "higher"
        elif x and c["mean_diff"] < 0:
            c["label"] = "lower"
        elif -MARGIN < c["ci90"][0] and c["ci90"][1] < MARGIN:
            c["label"] = "equiv"
        else:
            c["label"] = "undecided"
    rej2 = holm(np.array([s["p"] for s in sec]))
    for s, x in zip(sec, rej2):
        s["label"] = ("higher" if s["s2_minus_k75"] > 0 else "lower") if x else "not_significant"
    doc = dict(script="r10_confirm_dwa_judge.py", seeds=seeds, alpha=ALPHA, margin=MARGIN, n_boot=N_BOOT,
               rng_seed=RNG_SEED, holm_primary=len(tested), primary=comps, secondary=sec)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    for c in comps:
        if c["p"] is None:
            print(f"{c['dyn']:4s} g={c['gamma']:<5} {c['arm']:9s} same_as_kmpl")
        else:
            print(f"{c['dyn']:4s} g={c['gamma']:<5} {c['arm']:9s} kmpl={c['kmpl']:.3f} arm={c['arm_mean']:.3f} "
                  f"d={c['mean_diff']:+.3f} p={c['p']:.4f} {c['label']}")
    for s in sec:
        print(f"{s['dyn']:4s} g={s['gamma']:<5} s2-K75={s['s2_minus_k75']:+.3f} p={s['p']:.4f} {s['label']} "
              f"steps(s2-kmpl)={s['flight_steps_s2_minus_kmpl']:+.1f}")


if __name__ == "__main__":
    main()
