"""Tables for the revised manuscript from the stored confirmatory records (no new runs).

Reads records only. Output: r10_revision_tables_<date>.json (all numbers) and a short text dump.
T1 continuous-rule paired sign-flip permutation test + Holm: KMPL vs VFH+ and KMPL vs SurfaceAPF,
    12 cells (R7.5/R15/R30 x gamma 0.06, 0.08, 0.10, 0.15); gamma 0.20 and holo descriptive.
    Same test code and constants as r10_confirm_judge.py (N_PERM 200000, N_BOOT 10000, rng 20261117).
    Holm per comparison and direction over the 12 cells.
T2 main table: per-arm cell mean and 95% seed-bootstrap CI, inside, 10 densities.
T3 outside table: per-arm cell mean and CI, gamma 0, 0.03, 0.10.
T4 failure causes: fractions of UAVs reached / boundary exit / obstacle-contact failure / timeout /
    other, per arm, inside and outside.
T5 threshold sensitivity: density where the cell-mean reach first falls below tau
    (linear interpolation on the 10-density grid), tau in 0.40..0.60; seed bootstrap: median, 95% CI and
    the share of resamples already below tau at gamma 0 ("< 0") or never below up to 0.20 ("> 0.20").
T6 pair contacts: distinct pair-contact episodes and rate per 1000 s of simultaneous pair
    exposure (continuous rule), per method x dyn x gamma and pooled over gamma 0.06..0.20; seed bootstrap CI
    of the pooled rate.
T7 decision timing: d4 idle runs (light reps 1-3; heavy rep 1, single repetition).
T8 DWA factor chain: copied from r10_confirm_dwa_judge_2026-11-18.json.
Run from anywhere: python r10_revision_tables.py
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

C = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
V = Path(__file__).resolve().parent
SEEDS = list(range(5001, 5031))
DENS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
OUT_DENS = [0.0, 0.03, 0.10]
DYNS = ["holo", "R7.5", "R15", "R30"]
N_PERM, N_BOOT, RNG_SEED = 200000, 10000, 20261117
ALPHA = 0.05
TAUS = [0.40, 0.45, 0.50, 0.55, 0.60]
ARMS = {
    "kmpl": (["conf_eval_kmpl"], "kmpl"),
    "vfh": (["conf_eval_vfh_turn", "conf_eval_vfh_holo"], "vfh3d"),
    "surface_apf": (["conf_eval_surface"], "surface_apf"),
    "center_wall_apf": (["conf_eval_center_wall"], "surface_apf"),
    "submitted_apf": (["conf_eval_legacy"], "legacy_apf"),
}


def load_arm(dirs, method):
    out = {}
    for d in dirs:
        for f in glob.glob(str(C / d / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if k["method"] != method or not k["stage"].startswith("conf_eval"):
                continue
            key = (k["mission_set"], k["dyn"], round(float(k["gamma"]), 4), k["seed"])
            if key in out:
                raise ValueError(f"duplicate {key}")
            out[key] = x
    return out


def vec(tab, ms, dy, g, fn=lambda x: x["reached_first_contact_count"] / x["n_uav"]):
    v = [tab.get((ms, dy, round(g, 4), s)) for s in SEEDS]
    if any(x is None for x in v):
        raise ValueError(f"missing seeds {ms} {dy} {g}")
    return np.array([fn(x) for x in v], float)


def perm_p(d, greater, rng):
    m = d.mean() if greater else -d.mean()
    x = d if greater else -d
    signs = rng.choice((-1.0, 1.0), size=(N_PERM, len(x)))
    return float((1 + np.count_nonzero((signs * x).mean(axis=1) >= m - 1e-12)) / (1 + N_PERM))


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm_adj(ps):
    ps = np.asarray(ps, float)
    m, order = len(ps), np.argsort(ps)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def t1():
    D = json.loads((C / "diag_contact_check.json").read_text())
    assert D["n"] == 1800 and D["mismatches"] == []
    tab = defaultdict(dict)
    for r in D["rows"]:
        tab[(r["method"], r["dyn"], float(r["gamma"]))][r["seed"]] = r
    def v(m, dy, g, f):
        c = tab[(m, dy, g)]
        assert set(c) == set(SEEDS), (m, dy, g)
        return np.array([c[s][f] for s in SEEDS], float)
    rows, ci = [], 0
    for dy in DYNS:
        for g in [0.06, 0.08, 0.10, 0.15, 0.20]:
            ci += 1
            k = v("kmpl", dy, g, "reach_nc_continuous")
            row = dict(dyn=dy, gamma=g, tested=(dy != "holo" and g <= 0.15), kmpl=float(k.mean()),
                       kmpl_point=float(v("kmpl", dy, g, "reach_nc_point").mean()))
            for j, b in enumerate(["vfh3d", "surface_apf"]):
                bb = v(b, dy, g, "reach_nc_continuous")
                d = k - bb
                row[b] = float(bb.mean())
                row[f"d_{b}"] = float(d.mean())
                row[f"ci_{b}"] = boot_ci(d, np.random.default_rng([RNG_SEED, 900 + ci, j, 3]))
                row[f"pg_{b}"] = perm_p(d, True, np.random.default_rng([RNG_SEED, 900 + ci, j, 1]))
                row[f"pl_{b}"] = perm_p(d, False, np.random.default_rng([RNG_SEED, 900 + ci, j, 2]))
            rows.append(row)
    fam = [r for r in rows if r["tested"]]
    assert len(fam) == 12
    for b in ["vfh3d", "surface_apf"]:
        for side in ["pg", "pl"]:
            for r, a in zip(fam, holm_adj([r[f"{side}_{b}"] for r in fam])):
                r[f"{side}_{b}_holm"] = float(a)
    return rows


def t2_t3(T):
    main, outside, ci = [], [], 0
    for ms, dens in (("inside", DENS), ("outside", OUT_DENS)):
        for dy in DYNS:
            for g in dens:
                ci += 1
                row = dict(mission_set=ms, dyn=dy, gamma=g)
                for j, (a, tab) in enumerate(T.items()):
                    x = vec(tab, ms, dy, g)
                    row[a] = float(x.mean())
                    row[f"ci_{a}"] = boot_ci(x, np.random.default_rng([RNG_SEED, 2000 + ci, j]))
                (main if ms == "inside" else outside).append(row)
    return main, outside


def t4(T):
    rows = []
    for a, tab in T.items():
        agg = defaultdict(lambda: defaultdict(float))
        for (ms, dy, g, s), x in tab.items():
            q = agg[(ms, dy, g)]
            q["uav"] += x["n_uav"]
            for f, src in (("reached", "reached_first_contact_count"), ("boundary", "boundary_failure_count"),
                           ("obstacle", "obstacle_budget_failure_count"), ("timeout", "timeout_count")):
                q[f] += x[src]
        for (ms, dy, g), q in sorted(agg.items()):
            n = q["uav"]
            r = dict(arm=a, mission_set=ms, dyn=dy, gamma=g, uav=int(n),
                     **{f: q[f] / n for f in ("reached", "boundary", "obstacle", "timeout")})
            r["other"] = 1 - r["reached"] - r["boundary"] - r["obstacle"] - r["timeout"]
            rows.append(r)
    return rows


def crossing(means, tau):
    """First density where the mean falls below tau, linear interpolation; -1 if already below at gamma 0,
    inf if never below up to 0.20."""
    if means[0] < tau:
        return -1.0
    for i in range(1, len(DENS)):
        if means[i] < tau:
            g0, g1, m0, m1 = DENS[i - 1], DENS[i], means[i - 1], means[i]
            return g0 + (m0 - tau) * (g1 - g0) / (m0 - m1)
    return float("inf")


def t5(T):
    rows, ci = [], 0
    for a, tab in T.items():
        for dy in DYNS:
            X = np.stack([vec(tab, "inside", dy, g) for g in DENS], axis=1)
            ci += 1
            rng = np.random.default_rng([RNG_SEED, 3000 + ci])
            idx = rng.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
            BM = X[idx].mean(axis=1)
            for tau in TAUS:
                pt = crossing(X.mean(axis=0), tau)
                bs = np.array([crossing(m, tau) for m in BM])
                fin = bs[np.isfinite(bs) & (bs >= 0)]
                rows.append(dict(arm=a, dyn=dy, tau=tau, point=pt,
                                 share_below_at_0=float(np.mean(bs < 0)), share_above_020=float(np.mean(np.isinf(bs))),
                                 median=(float(np.median(bs[np.isfinite(bs)])) if np.isfinite(bs).any() else None),
                                 ci95_finite=([float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))]
                                              if len(fin) else None)))
    return rows


def t6():
    D = json.loads((C / "diag_contact_check.json").read_text())
    tab = defaultdict(dict)
    for r in D["rows"]:
        tab[(r["method"], r["dyn"], float(r["gamma"]))][r["seed"]] = r
    rows, ci = [], 0
    for m in ["kmpl", "vfh3d", "surface_apf"]:
        for dy in DYNS:
            E = np.array([[tab[(m, dy, g)][s]["pair_contact_episodes"] for g in [0.06, 0.08, 0.10, 0.15, 0.20]]
                          for s in SEEDS], float)
            X = np.array([[tab[(m, dy, g)][s]["pair_exposure_s"] for g in [0.06, 0.08, 0.10, 0.15, 0.20]]
                          for s in SEEDS], float)
            P = np.array([[tab[(m, dy, g)][s]["dd_col_steps"] for g in [0.06, 0.08, 0.10, 0.15, 0.20]]
                          for s in SEEDS], float)
            ci += 1
            rng = np.random.default_rng([RNG_SEED, 4000 + ci])
            idx = rng.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
            e, x = E.sum(axis=1), X.sum(axis=1)
            br = 1000 * e[idx].sum(axis=1) / x[idx].sum(axis=1)
            rows.append(dict(method=m, dyn=dy, episodes=int(E.sum()), contact_steps_point=int(P.sum()),
                             exposure_s=float(X.sum()), rate_per_1000s=float(1000 * E.sum() / X.sum()),
                             ci95=[float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
                             by_gamma={str(g): dict(episodes=int(E[:, j].sum()), exposure_s=float(X[:, j].sum()))
                                       for j, g in enumerate([0.06, 0.08, 0.10, 0.15, 0.20])}))
    return rows


def t7():
    out = []
    for f in ["light_rep1", "light_rep2", "light_rep3", "heavy_rep1"]:
        d = json.loads((C / "d4" / f"{f}.json").read_text())
        for r in d["rows"]:
            assert all(r["matches_record"])
            out.append(dict(run=f, load_before=d["cpu_load_before"], load_after=d["cpu_load_after"],
                            **{k: r[k] for k in ("method", "cfg_id", "dyn", "gamma", "n_decisions", "median_ms",
                                                 "p95_ms", "p99_ms", "max_ms", "frac_over_100ms")}))
    return out


def main():
    T = {a: load_arm(dirs, m) for a, (dirs, m) in ARMS.items()}
    for a, tab in T.items():
        print(a, len(tab))
    main_t, out_t = t2_t3(T)
    doc = dict(script="r10_revision_tables.py", seeds=SEEDS, n_perm=N_PERM, n_boot=N_BOOT, rng_seed=RNG_SEED,
               T1_continuous_tests=t1(), T2_main_inside=main_t, T3_outside=out_t, T4_failure=t4(T),
               T5_threshold=t5(T), T6_pair_contacts=t6(), T7_timing=t7(),
               T8_dwa=json.loads((V / "r10_confirm_dwa_judge_2026-11-18.json").read_text()))
    p = V / "r10_revision_tables_2026-11-19.json"
    p.write_text(json.dumps(doc, indent=1, default=lambda o: None if o != o else o), encoding="ascii")
    print("wrote", p)


if __name__ == "__main__":
    main()
