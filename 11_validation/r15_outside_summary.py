"""Outside missions under the segment contact rule. Descriptive, no test (post hoc).

Input: confirm/diag_contact_check_outside.json (r10_contact_check.py, mission set outside, gamma 0.03 and 0.10, seeds
5001-5030, KMPL, VFH+ turn/holo, surface APF) and the stored evaluation records for gamma 0 (no obstacles, the point
and the segment rule are identical). Reports per method x model x density the sampled-rule and segment-rule mean reach,
the KMPL decrease, the maximum change of VFH+ and APF, and for the nine turn-constrained cells (R7.5, R15, R30 x gamma
0, 0.03, 0.10) KMPL minus VFH+ under the segment rule and how many cells are 0.10 or more below.
    python r15_outside_summary.py (writes r15_outside_summary_2026-11-21.json)
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
FOLD = {"kmpl": "conf_eval_kmpl", "vfh3d": "conf_eval_vfh_turn", "surface_apf": "conf_eval_surface"}


def main():
    d = json.loads((CONF / "diag_contact_check_outside.json").read_text(encoding="utf-8"))
    rows = d["rows"]
    acc = defaultdict(lambda: ([], []))
    for r in rows:
        k = (r["method"], r["dyn"], float(r["gamma"]))
        acc[k][0].append(r["reach_nc_point"])
        acc[k][1].append(r["reach_nc_continuous"])
    for m, folder in FOLD.items():
        for dyn in ("R7.5", "R15", "R30"):
            vals = []
            for f in glob.glob(str(CONF / folder / "records" / f"*__{dyn}__0.0__*__outside.json")):
                rec = json.loads(Path(f).read_text(encoding="utf-8"))
                if rec["key"]["method"] == m and rec["key"]["stage"].startswith("conf_eval"):
                    vals.append(rec["result"]["reached_first_contact_count"] / rec["result"]["n_uav"])
            assert len(vals) == 30, (m, dyn, len(vals))
            acc[(m, dyn, 0.0)] = (vals, list(vals))
    table = {}
    for (m, dyn, g), (p, c) in sorted(acc.items()):
        assert len(p) == 30, (m, dyn, g, len(p))
        table[f"{m}|{dyn}|{g}"] = dict(method=m, dyn=dyn, gamma=g, n=len(p), point=float(np.mean(p)),
                                      segment=float(np.mean(c)), change=float(np.mean(c) - np.mean(p)))
    out = dict(script="r15_outside_summary.py", n_rows=len(rows), mismatches_with_stored_records=d["mismatches"], table=table)
    km = [v for v in table.values() if v["method"] == "kmpl" and v["gamma"] > 0]
    out["kmpl_change_range_gamma_gt0"] = [min(v["change"] for v in km), max(v["change"] for v in km)]
    out["max_abs_change_vfh3d"] = max(abs(v["change"]) for v in table.values() if v["method"] == "vfh3d")
    out["max_abs_change_surface_apf"] = max(abs(v["change"]) for v in table.values() if v["method"] == "surface_apf")
    cells = []
    for dyn in ("R7.5", "R15", "R30"):
        for g in (0.0, 0.03, 0.1):
            k, v = table[f"kmpl|{dyn}|{g}"], table[f"vfh3d|{dyn}|{g}"]
            cells.append(dict(dyn=dyn, gamma=g, kmpl_segment=k["segment"], vfh_segment=v["segment"],
                              diff=k["segment"] - v["segment"], diff_sampled=k["point"] - v["point"]))
    out["turn_cells_kmpl_minus_vfh_segment"] = cells
    out["n_cells_kmpl_at_least_0p10_below_vfh"] = sum(1 for c in cells if c["diff"] <= -0.10 + 1e-9)
    out["r30_cells"] = [c for c in cells if c["dyn"] == "R30"]
    (V / "r15_outside_summary_2026-11-21.json").write_text(json.dumps(out, indent=1), encoding="ascii")
    print("mismatches:", len(d["mismatches"]), "rows:", len(rows))
    print("KMPL change range (gamma>0):", out["kmpl_change_range_gamma_gt0"])
    print("max |change| VFH+, APF:", out["max_abs_change_vfh3d"], out["max_abs_change_surface_apf"])
    for c in cells:
        print(c)
    print("cells with KMPL >= 0.10 below VFH+ (segment):", out["n_cells_kmpl_at_least_0p10_below_vfh"], "of 9")


if __name__ == "__main__":
    main()
