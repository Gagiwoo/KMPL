"""Development tuning: per-cell selection (main), dyn-pooled selection (sensitivity), edge report with the
open-ended-axis rule (OPEN_ENDS), and the evaluation plan.

Run from the crescent directory:
    python../11_validation/r10_select_report.py --plan <tune plan> --records <run dir> --out-dir <dir>
        [--eval-name NAME]

Untuned cells (gamma 0, 0.01, 0.02) reuse the same-dyn gamma 0.03 choice and are flagged untuned.
Outside cells (gamma 0, 0.03, 0.10) reuse the inside choice of the same (dyn, gamma).
This file only reads records; it does not change validation_r10.
"""
import argparse
import json
from pathlib import Path
import sys

CRESCENT = Path.cwd()
sys.path.insert(0, str(CRESCENT))
from validation_r10 import plans, runner

DEV_EVAL_SEEDS = [42, 123, 7, 2024, 99, 1, 2, 3, 4, 5]
ALL_DENS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
UNTUNED = [0.0, 0.01, 0.02]
OUTSIDE_DENS = [0.0, 0.03, 0.10]

OPEN_ENDS = {
    "surface_apf": {"eta": ("min", "max"), "kappa": ("max",), "k_wall": ("max",)},
    "vfh3d": {"margin": ("max",)},
}


def cell_totals(records):
    """(dyn, gamma) -> cfg_id -> dict(reached, uavs, contacts)."""
    out = {}
    for rec in records:
        k, r = rec["key"], rec["result"]
        t = out.setdefault((k["dyn"], k["gamma"]), {}).setdefault(
            k["cfg_id"], dict(reached=0, uavs=0, contacts=0, dist=0.0))
        t["reached"] += r["reached_first_contact_count"]
        t["uavs"] += r["n_uav"]
        t["contacts"] += r["obstacle_contact_steps"]
        t["dist"] += r["final_distance_sum"]
    return out


def open_edge(policy, params, axes):
    rule = OPEN_ENDS.get(policy, {})
    hits = []
    for a, sides in rule.items():
        vals = list(axes[a])
        if params[a] == vals[-1] and "max" in sides:
            hits.append((a, "max"))
        if params[a] == vals[0] and "min" in sides:
            hits.append((a, "min"))
    return hits


def marginal(cell, configs, axes):
    """axis -> value -> best reach rate over configs with that value."""
    out = {}
    for a, vals in axes.items():
        out[a] = {}
        for v in vals:
            best = max((t["reached"] / t["uavs"]) for cid, t in cell.items() if configs[cid]["params"][a] == v)
            out[a][str(v)] = round(best, 4)
    return out


def pooled_select(totals, configs, dyn, gammas):
    """One config per dyn: maximize summed reach over the tuned densities; ties -> contacts, bank order."""
    agg = {}
    for g in gammas:
        for cid, t in totals[(dyn, g)].items():
            a = agg.setdefault(cid, [0, 0])
            a[0] += t["reached"]
            a[1] += t["contacts"]
    return min(agg, key=lambda c: (-agg[c][0], agg[c][1], configs[c]["bank_index"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", default="tune")
    ap.add_argument("--eval-name", default=None)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    bank = plans.bank_from_plan(plan, a.stage)
    st = [x for x in plan["stages"] if x["stage"] == a.stage][0]
    policy, axes = bank["policy"], bank["axes"]
    configs = {c["cfg_id"]: c for c in bank["configs"]}
    if axes is None:
        names = list(bank["configs"][0]["params"])
        axes = {n: sorted({c["params"][n] for c in bank["configs"]}) for n in names}
    recs = runner.load_records(a.records, a.stage)
    expected = [(d, g) for d in st["dyn"] for g in st["gamma"]]
    sel = runner.select_tuning(recs, bank, expected_seeds=st["seeds"], expected_cells=expected)
    totals = cell_totals(recs)
    tuned = sorted(st["gamma"])

    report = dict(policy=policy, plan=plan["name"], records=str(a.records), n_records=len(recs),
                  tune_seeds=st["seeds"], cells=[], pooled={})
    for (d, g), s in sorted(sel.items()):
        cell = totals[(d, g)]
        best = s["cfg_id"]
        report["cells"].append(dict(
            dyn=d, gamma=g, cfg_id=best, params=s["params"],
            reach=round(cell[best]["reached"] / cell[best]["uavs"], 4),
            n_tied=s["tie"]["n_tied"], degenerate=s["degenerate"],
            open_edge=open_edge(policy, s["params"], axes),
            helper_edge=s["edge"], marginal=marginal(cell, configs, axes)))
    for d in st["dyn"]:
        cid = pooled_select(totals, configs, d, tuned)
        per = {str(g): round(totals[(d, g)][cid]["reached"] / totals[(d, g)][cid]["uavs"], 4) for g in tuned}
        report["pooled"][d] = dict(cfg_id=cid, params=configs[cid]["params"], tune_reach=per,
                                   open_edge=open_edge(policy, configs[cid]["params"], axes))
    report["n_open_edge"] = sum(1 for c in report["cells"] if c["open_edge"])
    (out / f"selection_report_{policy}_{'_'.join(st['dyn'])}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=True), encoding="ascii")

    by = {(c["dyn"], c["gamma"]): c for c in report["cells"]}
    cells = []
    for d in st["dyn"]:
        for g in ALL_DENS:
            src = by[(d, g)] if (d, g) in by else by[(d, 0.03)]
            cells.append(dict(dyn=d, gamma=g, cfg_id=src["cfg_id"], params=src["params"],
                              untuned=(d, g) not in by))
    doc = dict(meta=dict(policy=policy), cells=cells)
    inside = plans.eval_plan_from_selection(doc, "x", DEV_EVAL_SEEDS, ("inside",), stage="dev_eval")
    outs = plans.eval_plan_from_selection(dict(meta=doc["meta"], cells=[c for c in cells if c["gamma"] in OUTSIDE_DENS]),
                                          "x", DEV_EVAL_SEEDS, ("outside",), stage="dev_eval_outside")
    name = a.eval_name or f"dev_eval_{policy}_{'_'.join(st['dyn'])}"
    ev = dict(name=name, max_steps=inside["max_steps"], sense_radius=inside["sense_radius"],
              stages=inside["stages"] + outs["stages"], selection_untuned=[(c["dyn"], c["gamma"]) for c in cells if c["untuned"]])
    (out / f"{name}_plan.json").write_text(json.dumps(ev, indent=1, sort_keys=True), encoding="ascii")
    njobs = sum(len(s["seeds"]) * len(s["mission_sets"]) * len(s["dyn"]) * len(s["gamma"]) for s in ev["stages"])
    print(f"{policy} {st['dyn']}: {len(sel)} tuned cells, open-edge {report['n_open_edge']}, eval jobs {njobs}")
    for c in report["cells"]:
        print(f"  {c['dyn']:5s} g={c['gamma']:<6} reach={c['reach']:.3f} tied={c['n_tied']:<3} "
              f"edge={c['open_edge']} {c['params']}")
    for d, p in report["pooled"].items():
        print(f"  pooled {d}: {p['params']} {p['tune_reach']}")


if __name__ == "__main__":
    main()
