"""Edge check on confirmatory tuning records: per tuned cell, is the selected config at an open end of the
bank (rule OPEN_ENDS recorded in r10_select_report.py)? Same selection call as r10_confirm_plans.select.
Reads records only. Run from the crescent directory of code version D:
    python r10_confirm_edge_check.py --tune-plan P --records R --out OUT.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_r10 import runner
from r10_select_report import OPEN_ENDS, open_edge
from r10_confirm_plans import TUNE_SEEDS, TUNE_DENS, OUT_DENS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-plan", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.tune_plan).read_text(encoding="utf-8"))
    rows = []
    for stage, ms, dens in (("conf_tune", "inside", TUNE_DENS), ("conf_tune_out", "outside", OUT_DENS)):
        st = [s for s in plan["stages"] if s["stage"] == stage][0]
        configs = [dict(cfg_id=c["cfg_id"], bank_index=n, params=c["params"], idx=None)
                   for n, c in enumerate(st["cfgs"])]
        names = list(configs[0]["params"])
        axes = {n: sorted({json.dumps(c["params"][n]) for c in configs}, key=lambda s: json.loads(s)) for n in names}
        axes = {n: [json.loads(v) for v in vs] for n, vs in axes.items()}
        bank = dict(policy=st["method"], axes=None, configs=configs)
        recs = runner.load_records(a.records, stage)
        sel = runner.select_tuning(recs, bank, expected_seeds=TUNE_SEEDS,
                                   expected_cells=[(d, g) for d in st["dyn"] for g in dens])
        for (d, g), s in sorted(sel.items()):
            rule = {k: v for k, v in OPEN_ENDS.get(st["method"], {}).items() if k in axes}
            saved = OPEN_ENDS.get(st["method"])
            OPEN_ENDS[st["method"]] = rule
            try:
                hits = open_edge(st["method"], s["params"], axes)
            finally:
                OPEN_ENDS[st["method"]] = saved
            rows.append(dict(mission_set=ms, dyn=d, gamma=g, cfg_id=s["cfg_id"], params=s["params"],
                             n_tied=s["tie"]["n_tied"], open_edge=hits))
            print(f"{ms:7s} {d:5s} g={g:<6} {s['cfg_id']:24s} tie={s['tie']['n_tied']:<3} edge={hits}")
    doc = dict(script="r10_confirm_edge_check.py", tune_plan=a.tune_plan, axes=axes, rows=rows,
               n_cells=len(rows), n_open_edge=sum(1 for r in rows if r["open_edge"]))
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    print("open-edge cells", doc["n_open_edge"], "of", doc["n_cells"])


if __name__ == "__main__":
    main()
