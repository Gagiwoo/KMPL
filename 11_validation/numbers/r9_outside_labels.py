"""Outside cells, difference, CI, Holm-adjusted p recomputed from the stored raw p of r10_confirm_judge_2026-11-18.json.
Holm family = all 52 rows (40 inside + 12 outside), as in r10_confirm_judge.py ('all' group) and Appendix E. Adjusted p is not stored in the json
(only the label), so it is recomputed here with the same step-down rule. Run: python -I r9_outside_labels.py"""
import json
from pathlib import Path
import numpy as np
J = Path((__import__("pathlib").Path(__file__).resolve().parents[2].as_posix() + "/11_validation/r10_confirm_judge_2026-11-18.json"))
D = json.loads(J.read_text())
rows = D["rows"]; assert len(rows) == 52, len(rows)

def holm_adj(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj

fams = {
 "p_less_vfh (52)": [r["tests"]["vfh3d"]["p_less"] for r in rows],
 "p_greater_apf (52)": [r["tests"]["surface_apf"]["p_greater"] for r in rows],
 "p_behind (52, script)": [r["p_behind"] for r in rows],
 "p_ahead (52, script)": [r["p_ahead"] for r in rows],
}
adj = {k: holm_adj(v) for k, v in fams.items()}
out = []
for i, r in enumerate(rows):
    if r["mission_set"] != "outside" or r["dyn"] == "holo":
        continue
    v, a = r["tests"]["vfh3d"], r["tests"]["surface_apf"]
    out.append(dict(dyn=r["dyn"], gamma=r["gamma"], n_seeds=30, kmpl=r["kmpl"], vfh=r["vfh3d"], apf=r["surface_apf"],
                    diff_vs_vfh=v["mean"], ci_vfh=v["ci95"], p_less_vfh_raw=v["p_less"], p_less_vfh_holm52=float(adj["p_less_vfh (52)"][i]),
                    diff_vs_apf=a["mean"], ci_apf=a["ci95"], p_greater_apf_raw=a["p_greater"], p_greater_apf_holm52=float(adj["p_greater_apf (52)"][i]),
                    label_in_json=r["label"], p_behind_holm52=float(adj["p_behind (52, script)"][i])))
Path(__file__).with_name("r9_outside_labels.json").write_text(json.dumps(out, indent=1), encoding="ascii")
for o in out:
    print(o["dyn"], o["gamma"], f"KMPL-VFH {o['diff_vs_vfh']:+.4f} [{o['ci_vfh'][0]:+.3f},{o['ci_vfh'][1]:+.3f}] raw p_less {o['p_less_vfh_raw']:.3g} holm52 {o['p_less_vfh_holm52']:.3g} | KMPL-APF {o['diff_vs_apf']:+.4f} [{o['ci_apf'][0]:+.3f},{o['ci_apf'][1]:+.3f}] holm52 {o['p_greater_apf_holm52']:.3g} | label {o['label_in_json']}")
lab = [o for o in out if o["label_in_json"] == "behind"]
print("behind labels", len(lab), "cells with diff<=-0.10 & holm<0.05 (p_less_vfh):",
      sum(1 for o in out if -o["diff_vs_vfh"] >= 0.1 - 1e-9 and o["p_less_vfh_holm52"] < 0.05))
print("APF: diff>=0.10 & holm52<0.05:", sum(1 for o in out if o["diff_vs_apf"] >= 0.1 - 1e-9 and o["p_greater_apf_holm52"] < 0.05),
      "| diff range", min(o["diff_vs_apf"] for o in out), max(o["diff_vs_apf"] for o in out))
print("VFH diff range", min(-o["diff_vs_vfh"] for o in out), max(-o["diff_vs_vfh"] for o in out))
