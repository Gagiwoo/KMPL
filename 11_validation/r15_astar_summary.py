"""Hybrid A* certificates against the stored evaluation records.

Per cell (R_min, gamma) of confirm/diag_astar_<dyn>.json (diag_astar_R30.json, diag_astar_R15.json, diag_astar_R7.5.json):
  certified / 450 missions; per method (KMPL, VFH+ turn, surface-distance APF) failed missions and how many of them
  have a certified path; among uncertified missions, the number in which all five 10 m/s methods (KMPL, VFH+,
  surface APF, center APF with wall term, center APF without wall term) touch an obstacle within 20 steps (2 s);
  KMPL reached among uncertified. Reads stored records and the A* json only; no simulation.
    python r15_astar_summary.py (writes r15_astar_summary_2026-11-21.json; a missing json is skipped
                                                and listed under 'not_available')
"""
import json
import sys
from pathlib import Path

V = Path(__file__).resolve().parent
sys.path.insert(0, str(V))
import r13_start_contacts as S

CONF = S.CONF
SEEDS = list(S.SEEDS)
LIMIT = 20


def cell(dyn, gamma, astar, idx):
    gg = round(gamma, 3)
    rec = {m: {s: S.per_uav(idx[m][(dyn, gamma, s)]) for s in SEEDS} for m in ("kmpl", "vfh", "surface", "cw", "legacy")}
    keys = [(s, u) for s in SEEDS for u in range(15)]
    ast = {(r["seed"], r["uav"]): r for r in astar["rows"] if round(r["gamma"], 3) == gg and r["dyn"] == dyn}
    assert len(ast) == 450, (dyn, gamma, len(ast))
    cert = {k for k in keys if ast[k]["certified"]}
    unc = [k for k in keys if k not in cert]
    row = dict(dyn=dyn, gamma=gamma, missions=450, certified=len(cert), uncertified=len(unc), by_method={})
    for name, m in (("KMPL", "kmpl"), ("VFH+", "vfh"), ("surface_APF", "surface")):
        failed = [k for k in keys if not rec[m][k[0]][k[1]][2]]
        row["by_method"][name] = dict(failed=len(failed), failed_with_certified_path=sum(1 for k in failed if k in cert))
    row["uncertified_all_five_contact_within_2s"] = sum(
        1 for k in unc if all(0 <= rec[m][k[0]][k[1]][0] <= LIMIT for m in rec))
    row["uncertified_kmpl_reached"] = sum(1 for k in unc if rec["kmpl"][k[0]][k[1]][2])
    row["certified_segment_contact_free"] = sum(1 for k in cert if ast[k].get("replay_segment_contact_free"))
    return row


def main():
    idx = {m: S.index(m) for m in S.FOLDERS}
    rows, missing = [], []
    for dyn in ("R30", "R15", "R7.5"):
        p = CONF / f"diag_astar_{dyn}.json"
        if not p.exists():
            missing.append(dyn)
            continue
        a = json.loads(p.read_text(encoding="utf-8"))
        for g in (0.15, 0.2):
            rows.append(cell(dyn, g, a, idx))
    doc = dict(script="r15_astar_summary.py", not_available=missing, rows=rows)
    (V / "r15_astar_summary_2026-11-21.json").write_text(json.dumps(doc, indent=1), encoding="ascii")
    for r in rows:
        print(r["dyn"], r["gamma"], f"certified {r['certified']}/450", r["by_method"],
              "all5<=2s among uncertified", r["uncertified_all_five_contact_within_2s"],
              "KMPL reached among uncertified", r["uncertified_kmpl_reached"])
    print("not available:", missing)


if __name__ == "__main__":
    main()
