"""Inter-UAV contacts under first-contact termination, on the same episodes as the T6_pair_contacts block of r10_revision_tables_2026-11-19.json.

T6 (r10_revision_tables.py t6, from confirm/diag_contact_check.json made by r10_contact_check.py) counted
pair contacts among the engine's peer set, which keeps a UAV after its first obstacle contact (the simulator
continues it until its fourth contact). Under the paper's protocol a UAV's mission ends at its first obstacle
contact. This script replays the same 1800 episodes (KMPL, VFH+ turn for R7.5/R15/R30 and holo for holo,
surface-distance APF; inside; gamma 0.06, 0.08, 0.10, 0.15, 0.20; four dynamics; seeds 5001-5030) through
r13_replay_common.job, which counts from the engine trace with both rules:
  old the r10_contact_check.py peer rule verbatim (must reproduce diag_contact_check.json row by row)
  fc a UAV leaves the peer set at its first obstacle contact, workspace exit, goal arrival or timeout
       (arrival keeps the engine's convention: still a peer at its arrival step; a UAV failing at a step,
       including its first contact, is not a peer at that step)
Pair distance < 3 m (DD_THRESH) after the step, unordered pairs, distinct episodes = maximal runs of
consecutive contact steps per pair, exposure = sum over steps of dt x number of peer pairs.
Aggregation and bootstrap exactly as t6: per method x dyn pooled over the five densities, seed bootstrap of
1000 x sum(episodes)/sum(exposure), 10000 resamples, rng default_rng([20261117, 4000 + i]) with i counting
method x dyn in the t6 order (so old and fc use the same resamples).

    python r13_pair_contacts_fc.py run [--workers 8] (cwd: crescent directory of code version D; shares replay_rows.jsonl)
    python r13_pair_contacts_fc.py summarize (writes r13_pair_contacts_fc_2026-11-21.json)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r13_replay_common as R

V = Path(__file__).resolve().parent
N_BOOT, RNG_SEED = 10000, 20261117
G = R.CONTACT_GAMMAS
FIELDS = ("pair_contact_episodes", "dd_col_steps", "pair_contact_steps_continuous", "pair_exposure_s")


def table(tab, rule):
    rows, ci = [], 0
    for m in R.CONTACT_METHODS:
        for dy in R.CONTACT_DYNS:
            def M(f):
                return np.array([[tab[(m, dy, g)][s]["pairs"][rule][f] for g in G] for s in R.SEEDS], float)
            E, X, P, Q = M("pair_contact_episodes"), M("pair_exposure_s"), M("dd_col_steps"), \
                M("pair_contact_steps_continuous")
            ci += 1
            rng = np.random.default_rng([RNG_SEED, 4000 + ci])
            idx = rng.integers(0, len(R.SEEDS), size=(N_BOOT, len(R.SEEDS)))
            e, x = E.sum(axis=1), X.sum(axis=1)
            br = 1000 * e[idx].sum(axis=1) / x[idx].sum(axis=1)
            rows.append(dict(method=m, dyn=dy, episodes=int(E.sum()), contact_steps_point=int(P.sum()),
                             contact_steps_continuous=int(Q.sum()),
                             exposure_s=float(X.sum()), rate_per_1000s=float(1000 * E.sum() / X.sum()),
                             ci95=[float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
                             by_gamma={str(g): dict(episodes=int(E[:, j].sum()), contact_steps_point=int(P[:, j].sum()),
                                                    exposure_s=float(X[:, j].sum())) for j, g in enumerate(G)}))
    return rows


def summarize():
    rows = R.read_rows()
    tab = defaultdict(dict)
    for r in rows.values():
        if "pairs" in r:
            tab[(r["method"], r["dyn"], r["gamma"])][r["seed"]] = r
    for m in R.CONTACT_METHODS:
        for dy in R.CONTACT_DYNS:
            for g in G:
                if sorted(tab[(m, dy, g)]) != R.SEEDS:
                    raise SystemExit(f"incomplete {m} {dy} {g}")
    eps = [r for c in tab.values() for r in c.values()]
    not_identical = sorted(r["file"] for r in eps if not r["identical_to_record"])
    D = json.loads((R.C / "diag_contact_check.json").read_text())
    old_rows = {r["file"]: r for r in D["rows"]}
    old_mismatch = sorted(r["file"] for r in eps
                          if any(r["pairs"]["old"][f] != old_rows[r["file"]][f] for f in FIELDS))
    new_old, new_fc = table(tab, "old"), table(tab, "fc")
    T6 = json.loads((V / "r10_revision_tables_2026-11-19.json").read_text())["T6_pair_contacts"]
    t6_check = []
    for a, b in zip(new_old, T6):
        same = all(a[k] == b[k] for k in ("method", "dyn", "episodes", "contact_steps_point", "exposure_s",
                                         "rate_per_1000s", "ci95"))
        t6_check.append(dict(method=a["method"], dyn=a["dyn"], identical_to_T6=same))
    side = []
    for o, f in zip(T6, new_fc):
        side.append(dict(method=f["method"], dyn=f["dyn"],
                         old=dict(episodes=o["episodes"], contact_steps_point=o["contact_steps_point"],
                                  exposure_s=o["exposure_s"], rate_per_1000s=o["rate_per_1000s"], ci95=o["ci95"]),
                         fc={k: f[k] for k in ("episodes", "contact_steps_point", "contact_steps_continuous",
                                               "exposure_s", "rate_per_1000s", "ci95")}))
    pooled = {}
    for rule, tabrows in (("old", new_old), ("fc", new_fc)):
        for m in R.CONTACT_METHODS:
            s = [r for r in tabrows if r["method"] == m]
            pooled.setdefault(m, {})[rule] = dict(episodes=sum(r["episodes"] for r in s),
                                                  contact_steps_point=sum(r["contact_steps_point"] for r in s),
                                                  exposure_s=sum(r["exposure_s"] for r in s))
    doc = dict(script="r13_pair_contacts_fc.py", episodes_replayed=len(eps),
               episodes_identical_to_record=len(eps) - len(not_identical), not_identical=not_identical,
               old_rule_rows_mismatching_diag_contact_check=old_mismatch, old_rule_reproduces_T6=t6_check,
               n_boot=N_BOOT, rng_seed=RNG_SEED, gammas=G, seeds=R.SEEDS,
               T6_fc=new_fc, side_by_side=side, pooled_over_dyn=pooled)
    p = V / "r13_pair_contacts_fc_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    for s in side:
        o, f = s["old"], s["fc"]
        print(f"{s['method']:12s} {s['dyn']:5s} old eps={o['episodes']:3d} steps={o['contact_steps_point']:3d} "
              f"exp={o['exposure_s']:.1f} rate={o['rate_per_1000s']:.3f} | fc eps={f['episodes']:3d} "
              f"steps={f['contact_steps_point']:3d} exp={f['exposure_s']:.1f} rate={f['rate_per_1000s']:.3f} "
              f"ci=[{f['ci95'][0]:.3f},{f['ci95'][1]:.3f}]")
    print(f"identical to record {len(eps) - len(not_identical)}/{len(eps)}; old-rule row mismatches "
          f"{len(old_mismatch)}; T6 reproduced {all(c['identical_to_T6'] for c in t6_check)}; wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        R.run("contacts", a.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
