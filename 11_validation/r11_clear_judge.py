"""KMPL with clearance margin (post hoc; rules written down before the runs).
Segment-rule no-contact reach, KMPL-clear vs VFH+ (main) and vs surface APF (separate family).
Same test code/constants as r10_revision_tables.t1 (N_PERM 200000, N_BOOT 10000, rng 20261117), Holm 12 per direction.
Labels: ahead (Holm sig + diff >= 0.10 + also ahead vs VFH+ upper bound) > behind > within 0.10 (boot CI inside +-0.10) > undetermined.
VFH+ upper bound = continuous reach + boundary exits / n (boundary exits counted as reached).
    python r11_clear_judge.py -> r11_clear_judge_2026-11-19.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
SEEDS, G5 = rt.SEEDS, [0.06, 0.08, 0.10, 0.15, 0.20]


def table(path, n_expect):
    D = json.loads(Path(path).read_text())
    assert D["n"] == n_expect and D["mismatches"] == [], (path, D["n"], len(D["mismatches"]))
    t = defaultdict(dict)
    for r in D["rows"]:
        t[(r["method"], r["dyn"], float(r["gamma"]))][r["seed"]] = r
    return t


def main():
    new = table(R / "r11/r11_clear_contact.json", 600)
    old = table(R / "confirm/diag_contact_check.json", 1800)
    vfh_rec = rt.load_arm(*rt.ARMS["vfh"])
    def v(t, m, dy, g, f):
        c = t[(m, dy, g)]; assert set(c) == set(SEEDS), (m, dy, g)
        return np.array([c[s][f] for s in SEEDS], float)
    rows, ci = [], 0
    for dy in rt.DYNS:
        for g in G5:
            ci += 1
            k = v(new, "kmpl_clear", dy, g, "reach_nc_continuous")
            row = dict(dyn=dy, gamma=g, tested=(dy != "holo" and g <= 0.15), kmpl_clear=float(k.mean()),
                       kmpl_clear_point=float(v(new, "kmpl_clear", dy, g, "reach_nc_point").mean()),
                       kmpl_clear_lost_by_continuous=int(v(new, "kmpl_clear", dy, g, "lost_by_continuous").sum()),
                       kmpl_frozen=float(v(old, "kmpl", dy, g, "reach_nc_continuous").mean()),
                       kmpl_frozen_point=float(v(old, "kmpl", dy, g, "reach_nc_point").mean()),
                       kmpl_frozen_lost_by_continuous=int(v(old, "kmpl", dy, g, "lost_by_continuous").sum()))
            for j, b in enumerate(["vfh3d", "surface_apf"]):
                bb = v(old, b, dy, g, "reach_nc_continuous"); d = k - bb
                row[b] = float(bb.mean()); row[f"d_{b}"] = float(d.mean())
                row[f"ci_{b}"] = rt.boot_ci(d, np.random.default_rng([rt.RNG_SEED, 1100 + ci, j, 3]))
                row[f"pg_{b}"] = rt.perm_p(d, True, np.random.default_rng([rt.RNG_SEED, 1100 + ci, j, 1]))
                row[f"pl_{b}"] = rt.perm_p(d, False, np.random.default_rng([rt.RNG_SEED, 1100 + ci, j, 2]))
            bnd = rt.vec(vfh_rec, "inside", dy, g, lambda x: x["boundary_failure_count"] / x["n_uav"])
            up = v(old, "vfh3d", dy, g, "reach_nc_continuous") + bnd
            du = k - up
            row["vfh3d_upper"] = float(up.mean()); row["d_vfh3d_upper"] = float(du.mean())
            row["pg_vfh3d_upper"] = rt.perm_p(du, True, np.random.default_rng([rt.RNG_SEED, 1100 + ci, 5, 1]))
            rows.append(row)
    fam = [r for r in rows if r["tested"]]; assert len(fam) == 12
    for key in ["pg_vfh3d", "pl_vfh3d", "pg_surface_apf", "pl_surface_apf", "pg_vfh3d_upper"]:
        for r, a in zip(fam, rt.holm_adj([r[key] for r in fam])):
            r[key + "_holm"] = float(a)
    for r in fam:
        for b in ["vfh3d", "surface_apf"]:
            up_ok = (b != "vfh3d") or (r["pg_vfh3d_upper_holm"] < rt.ALPHA and r["d_vfh3d_upper"] >= 0.10 - 1e-9)
            if r[f"pg_{b}_holm"] < rt.ALPHA and r[f"d_{b}"] >= 0.10 and up_ok:
                lab = "ahead"
            elif r[f"pl_{b}_holm"] < rt.ALPHA:
                lab = "behind"
            elif -0.10 < r[f"ci_{b}"][0] and r[f"ci_{b}"][1] < 0.10:
                lab = "within_0.10"
            else:
                lab = "undetermined"
            r[f"label_{b}"] = lab
    out = Path(__file__).resolve().parent / "r11_clear_judge_2026-11-19.json"
    out.write_text(json.dumps(dict(script="r11_clear_judge.py", post_hoc=True, rows=rows), indent=1))
    for r in rows:
        print(f"{r['dyn']:5s} {r['gamma']:.2f} clr {r['kmpl_clear']:.3f} (pt {r['kmpl_clear_point']:.3f}, lost {r['kmpl_clear_lost_by_continuous']}) "
              f"frz {r['kmpl_frozen']:.3f} | vfh {r['vfh3d']:.3f} d {r['d_vfh3d']:+.3f} {r.get('label_vfh3d','-')} "
              f"| apf {r['surface_apf']:.3f} d {r['d_surface_apf']:+.3f} {r.get('label_surface_apf','-')}")
    print(out)


if __name__ == "__main__":
    main()
