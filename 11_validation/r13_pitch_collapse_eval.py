"""Pitch-candidate collapse on the evaluation runs: how often KMPL's three pitch candidates per yaw stop being different motions.

Same measurement as r10_pitch_collapse_diag.py (5 development scenes), here on the confirmatory evaluation
episodes (conf_eval_kmpl, code version D, seeds 5001-5030):
  main cells inside and outside x {R7.5, R15, R30} x gamma {0.03, 0.10}
  extra cells inside x {R7.5, R15, R30} x gamma {0.06, 0.15, 0.20} (reported separately)
Per decision: analytic collapse (all three pitch candidates of a yaw beyond the climb limit on the same side),
number of distinct rollout endpoints among the 15 candidates (1e-6 m and 1e-3 m rounding), |goal elevation|>30.
The planner decision is unchanged (wrapper calls the original plan()); each replayed episode is compared with
its stored record in every result field except elapsed_seconds (r13_replay_common.job).

    python r13_pitch_collapse_eval.py run [--workers 8] (cwd: crescent directory of code version D; shares replay_rows.jsonl)
    python r13_pitch_collapse_eval.py summarize (writes r13_pitch_collapse_eval_2026-11-21.json)
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r13_replay_common as R

V = Path(__file__).resolve().parent
KEYS = ("analytic", "lt15_1e6", "le5_1e6", "lt15_1e3", "le5_1e3", "elev_abs_gt30")
OLD = V / "r10_pitch_collapse_diag_2026-11-17.json"


def summarize():
    rows = R.read_rows()
    out = {}
    for name, cells in (("main", R.PITCH_MAIN), ("extra_inside", R.PITCH_EXTRA)):
        summ = []
        for (ms, d, g) in cells:
            xs = [r for r in rows.values() if "pitch" in r and (r["mission_set"], r["dyn"], r["gamma"]) == (ms, d, g)]
            seeds = sorted(r["seed"] for r in xs)
            if seeds != R.SEEDS:
                raise SystemExit(f"incomplete cell {ms} {d} {g}: {len(seeds)} seeds")
            n = sum(r["pitch"]["decisions"] for r in xs)
            summ.append(dict(mission_set=ms, dyn=d, gamma=g, n_episodes=len(xs), decisions=n,
                             collapse_decisions=sum(r["pitch"]["analytic"] for r in xs),
                             **{k: round(sum(r["pitch"][k] for r in xs) / n, 4) for k in KEYS},
                             episodes_identical_to_record=sum(r["identical_to_record"] for r in xs)))
        out[name] = summ
    rng = {}
    for name in ("main", "extra_inside"):
        for ms in ("inside", "outside"):
            s = [c for c in out[name] if c["mission_set"] == ms]
            if s:
                rng[f"{name}_{ms}"] = {k: [min(c[k] for c in s), max(c[k] for c in s)] for k in KEYS}
    inside_all = [c for c in out["main"] + out["extra_inside"] if c["mission_set"] == "inside"]
    rng["inside_all_densities"] = {k: [min(c[k] for c in inside_all), max(c[k] for c in inside_all)] for k in KEYS}
    n_ep = sum(c["n_episodes"] for c in out["main"] + out["extra_inside"])
    n_id = sum(c["episodes_identical_to_record"] for c in out["main"] + out["extra_inside"])
    old = json.loads(OLD.read_text())
    old_main = [{k: s[k] for k in ("mission_set", "dyn", "gamma", "decisions") + KEYS} for s in old["summary"]]
    old_rng = {ms: {k: [min(s[k] for s in old_main if s["mission_set"] == ms),
                        max(s[k] for s in old_main if s["mission_set"] == ms)] for k in KEYS}
               for ms in ("inside", "outside")}
    doc = dict(script="r13_pitch_collapse_eval.py", source="conf_eval_kmpl records, snapshot D, seeds 5001-5030",
               definition=("share of KMPL decisions (all UAVs, all steps, pooled over 30 seeds per cell) at which all "
                           "three pitch candidates of every yaw lie beyond the climb limit on the same side"),
               episodes=n_ep, episodes_identical_to_record=n_id, summary=out, min_max_over_cells=rng,
               old_dev_values=dict(source="r10_pitch_collapse_diag_2026-11-17.json (5 dev seeds 42,123,7,2024,99)",
                                   summary=old_main, min_max_over_cells=old_rng))
    p = V / "r13_pitch_collapse_eval_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    for name in out:
        for c in out[name]:
            print(name, c["mission_set"], c["dyn"], c["gamma"], c["decisions"], "collapse", c["analytic"],
                  "lt15_1e6", c["lt15_1e6"], "identical", c["episodes_identical_to_record"])
    print(json.dumps(rng))
    print(f"identical {n_id}/{n_ep}; wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        R.run("pitch", a.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
