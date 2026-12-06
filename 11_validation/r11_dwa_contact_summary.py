"""DWA-family segment-rule check (post hoc, descriptive only; rules written down before the runs).
Arms: DWA s1, DWA s2, KMPL-K75 (6 cells x 30 seeds).
Reports point vs segment no-contact reach per arm, and the segment-rule values of KMPL and KMPL-clear in
the same cells, with seed-bootstrap 95% CI of paired differences (no tests, no labels).
    python r11_dwa_contact_summary.py -> r11_dwa_contact_summary_2026-11-19.json
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
SEEDS = list(range(5001, 5031))
CELLS = [("R15", 0.06), ("R15", 0.1), ("R15", 0.15), ("R15", 0.2), ("R30", 0.1), ("R30", 0.15)]
ARMDIR = {"dwa_s1": "conf_eval_dwa_s1", "dwa_s2": "conf_eval_dwa_s2", "kmpl_k75": "conf_eval_kmpl_k75"}


def boot(d, seed):
    rng = np.random.default_rng([20261117, seed])
    m = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    D = json.loads((R / "r11/r11_dwa_contact.json").read_text())
    assert D["mismatches"] == [], len(D["mismatches"])
    fname2arm = {}
    for arm, d in ARMDIR.items():
        for f in os.listdir(R / "confirm" / d / "records"):
            assert f not in fname2arm, f
            fname2arm[f] = arm
    tab = defaultdict(dict)
    for r in D["rows"]:
        tab[(fname2arm[r["file"]], r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r
    old = json.loads((R / "confirm/diag_contact_check.json").read_text())
    clr = json.loads((R / "r11/r11_clear_contact.json").read_text())
    ref = defaultdict(dict)
    for src, rows in (("kmpl", old["rows"]), ("kmpl_clear", clr["rows"])):
        for r in rows:
            if r["method"] == src:
                ref[(src, r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r
    out, k = [], 0
    for dy, g in CELLS:
        row = dict(dyn=dy, gamma=g)
        kc = np.array([ref[("kmpl_clear", dy, g)][s]["reach_nc_continuous"] for s in SEEDS])
        row["kmpl_frozen_cont"] = float(np.mean([ref[("kmpl", dy, g)][s]["reach_nc_continuous"] for s in SEEDS]))
        row["kmpl_frozen_point"] = float(np.mean([ref[("kmpl", dy, g)][s]["reach_nc_point"] for s in SEEDS]))
        row["kmpl_clear_cont"] = float(kc.mean())
        for arm in ARMDIR:
            c = tab[(arm, dy, g)]
            assert set(c) == set(SEEDS), (arm, dy, g, len(c))
            pt = np.array([c[s]["reach_nc_point"] for s in SEEDS])
            ct = np.array([c[s]["reach_nc_continuous"] for s in SEEDS])
            k += 1
            row[arm] = dict(point=float(pt.mean()), cont=float(ct.mean()), loss=float((pt - ct).mean()),
                            lost_uav=int(sum(c[s]["lost_by_continuous"] for s in SEEDS)),
                            cont_minus_kmpl_clear=float((ct - kc).mean()), ci=boot(ct - kc, k))
        out.append(row)
    p = Path(__file__).resolve().parent / "r11_dwa_contact_summary_2026-11-19.json"
    p.write_text(json.dumps(dict(script="r11_dwa_contact_summary.py", post_hoc=True, descriptive=True, rows=out), indent=1))
    for r in out:
        s = " | ".join(f"{a} pt {r[a]['point']:.3f} seg {r[a]['cont']:.3f} (-{r[a]['loss']:.3f}) vs clr {r[a]['cont_minus_kmpl_clear']:+.3f}"
                       for a in ARMDIR)
        print(f"{r['dyn']} {r['gamma']:.2f} kmpl seg {r['kmpl_frozen_cont']:.3f} clr {r['kmpl_clear_cont']:.3f} | {s}")
    print(p)


if __name__ == "__main__":
    main()
