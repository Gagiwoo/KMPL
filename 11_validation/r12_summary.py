"""Summaries of the r12 runs (rules fixed before any r12 result).
  x1 fresh seeds 6001-6030, R30 x gamma 0.06/0.08/0.10/0.15. Segment-rule no-contact reach.
      KMPL-clear vs VFH+ (Holm 4 per direction), labels as in r11_clear_judge.py (ahead needs the VFH+ upper bound too).
      Descriptive: KMPL (no margin) point/segment, vs surface APF.
  m1 same-condition DWA family (dwa_clear s1/s2, kmpl_k75_clear), point and segment values, paired difference vs
      KMPL-clear (segment) with seed-bootstrap 95% CI. No tests.
  m2 shape records (r11_shape) point vs segment per arm. Descriptive.
    python r12_summary.py x1|m1|m2 -> r12_<part>_summary_2026-11-20.json
"""
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
OUT = Path(__file__).resolve().parent


def contact_table(path, n_expect=None):
    D = json.loads(Path(path).read_text())
    assert D["mismatches"] == [], (path, len(D["mismatches"]))
    if n_expect is not None:
        assert D["n"] == n_expect, (path, D["n"])
    return D["rows"]


def boot(d, *key):
    return rt.boot_ci(d, np.random.default_rng([rt.RNG_SEED, *key]))


def x1():
    seeds = list(range(6001, 6031))
    rows = contact_table(R / "r12/r12_x1_contact.json", 480)
    t = defaultdict(dict)
    for r in rows:
        assert r["seed"] not in t[(r["method"], round(float(r["gamma"]), 4))]
        t[(r["method"], round(float(r["gamma"]), 4))][r["seed"]] = r
    bnd = defaultdict(dict)
    for f in glob.glob(str(R / "r12/r12_x1/records/*.json")):
        rec = json.loads(Path(f).read_text(encoding="utf-8"))
        k = rec["key"]
        if k["method"] == "vfh3d":
            bnd[round(float(k["gamma"]), 4)][k["seed"]] = rec["result"]["boundary_failure_count"] / rec["result"]["n_uav"]

    def v(m, g, f):
        c = t[(m, g)]
        assert set(c) == set(seeds), (m, g, len(c))
        return np.array([c[s][f] for s in seeds], float)
    out = []
    for i, g in enumerate([0.06, 0.08, 0.1, 0.15]):
        k = v("kmpl_clear", g, "reach_nc_continuous")
        row = dict(dyn="R30", gamma=g, kmpl_clear=float(k.mean()),
                   kmpl_clear_point=float(v("kmpl_clear", g, "reach_nc_point").mean()),
                   kmpl_clear_lost=int(v("kmpl_clear", g, "lost_by_continuous").sum()),
                   kmpl_frozen=float(v("kmpl", g, "reach_nc_continuous").mean()),
                   kmpl_frozen_point=float(v("kmpl", g, "reach_nc_point").mean()))
        for j, b in enumerate(["vfh3d", "surface_apf"]):
            bb = v(b, g, "reach_nc_continuous")
            d = k - bb
            row[b] = float(bb.mean()); row[b + "_point"] = float(v(b, g, "reach_nc_point").mean())
            row["d_" + b] = float(d.mean()); row["ci_" + b] = boot(d, 1200 + i, j, 3)
            row["pg_" + b] = rt.perm_p(d, True, np.random.default_rng([rt.RNG_SEED, 1200 + i, j, 1]))
            row["pl_" + b] = rt.perm_p(d, False, np.random.default_rng([rt.RNG_SEED, 1200 + i, j, 2]))
            df = v("kmpl", g, "reach_nc_continuous") - bb
            row["frozen_d_" + b] = float(df.mean()); row["frozen_ci_" + b] = boot(df, 1200 + i, j, 4)
        assert set(bnd[g]) == set(seeds)
        up = v("vfh3d", g, "reach_nc_continuous") + np.array([bnd[g][s] for s in seeds])
        du = k - up
        row["vfh3d_upper"] = float(up.mean()); row["d_vfh3d_upper"] = float(du.mean())
        row["pg_vfh3d_upper"] = rt.perm_p(du, True, np.random.default_rng([rt.RNG_SEED, 1200 + i, 5, 1]))
        out.append(row)
    for key in ["pg_vfh3d", "pl_vfh3d", "pg_surface_apf", "pl_surface_apf", "pg_vfh3d_upper"]:
        for r, a in zip(out, rt.holm_adj([r[key] for r in out])):
            r[key + "_holm"] = float(a)
    for r in out:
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
            r["label_" + b] = lab
    for r in out:
        print(f"R30 {r['gamma']:.2f} clr {r['kmpl_clear']:.3f} (pt {r['kmpl_clear_point']:.3f}, lost {r['kmpl_clear_lost']}) "
              f"frz seg {r['kmpl_frozen']:.3f} pt {r['kmpl_frozen_point']:.3f} | vfh {r['vfh3d']:.3f} up {r['vfh3d_upper']:.3f} "
              f"d {r['d_vfh3d']:+.3f} dU {r['d_vfh3d_upper']:+.3f} pH {r['pg_vfh3d_holm']:.4f} {r['label_vfh3d']} | "
              f"apf {r['surface_apf']:.3f} d {r['d_surface_apf']:+.3f} {r['label_surface_apf']}")
    return dict(seeds="6001-6030", rows=out)


def m1():
    seeds = list(range(5001, 5031))
    rows = contact_table(R / "r12/r12_m1_contact.json", 540)
    t = defaultdict(dict)
    for r in rows:
        arm = r["file"].split("__")[0]
        key = (arm, r["dyn"], round(float(r["gamma"]), 4))
        assert r["seed"] not in t[key]
        t[key][r["seed"]] = r
    arms = sorted({k[0] for k in t})
    assert len(arms) == 3, arms
    clr = contact_table(R / "r11/r11_clear_contact.json", 600)
    old = json.loads((R / "r11/r11_dwa_contact.json").read_text())["rows"]
    kc = defaultdict(dict)
    for r in clr:
        kc[(r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r["reach_nc_continuous"]
    out, c = [], 0
    for dy, g in [("R15", 0.06), ("R15", 0.1), ("R15", 0.15), ("R15", 0.2), ("R30", 0.1), ("R30", 0.15)]:
        base = np.array([kc[(dy, g)][s] for s in seeds])
        row = dict(dyn=dy, gamma=g, kmpl_clear=float(base.mean()))
        for a in arms:
            cell = t[(a, dy, g)]
            assert set(cell) == set(seeds), (a, dy, g, len(cell))
            pt = np.array([cell[s]["reach_nc_point"] for s in seeds])
            sg = np.array([cell[s]["reach_nc_continuous"] for s in seeds])
            c += 1
            row[a] = dict(point=float(pt.mean()), seg=float(sg.mean()), lost=int(sum(cell[s]["lost_by_continuous"] for s in seeds)),
                          seg_minus_kmpl_clear=float((sg - base).mean()), ci=boot(sg - base, 1300 + c))
        out.append(row)
        print(f"{dy} {g:.2f} clr {row['kmpl_clear']:.3f} | " + " | ".join(
            f"{a} pt {row[a]['point']:.3f} seg {row[a]['seg']:.3f} lost {row[a]['lost']} d {row[a]['seg_minus_kmpl_clear']:+.3f} "
            f"{[round(x, 3) for x in row[a]['ci']]}" for a in arms))
    return dict(seeds="5001-5030", rows=out)


def m2():
    out = []
    for ms in ["inside_cluster", "inside_chain"]:
        rows = contact_table(R / f"r12/r12_m2_{ms}_contact.json", 540)
        t = defaultdict(list)
        for r in rows:
            t[(r["method"], r["dyn"], round(float(r["gamma"]), 4))].append(r)
        for (m, dy, g), rr in sorted(t.items()):
            assert len(rr) == 30 and len({r["seed"] for r in rr}) == 30, (ms, m, dy, g)
            row = dict(variant=ms, method=m, dyn=dy, gamma=g,
                       point=float(np.mean([r["reach_nc_point"] for r in rr])),
                       seg=float(np.mean([r["reach_nc_continuous"] for r in rr])),
                       lost=int(sum(r["lost_by_continuous"] for r in rr)))
            out.append(row)
            print(f"{ms:15s} {m:12s} {dy} {g:.2f} pt {row['point']:.3f} seg {row['seg']:.3f} lost {row['lost']}")
    return dict(rows=out)


def n1():
    """N1 (rules fixed before the N1 results). KMPL-clear on the shape layouts.
    C_pt, C_seg, L_N, S_N (vs KMPL point, no margin), D_V, D_A (vs M2 segment values), seed-bootstrap 95% CI (supplement)."""
    seeds = list(range(5001, 5031))
    out, c = [], 0
    for ms in ["inside_cluster", "inside_chain"]:
        nrows = contact_table(R / f"r12/r12_n1_{ms}_contact.json", 180)
        mrows = contact_table(R / f"r12/r12_m2_{ms}_contact.json", 540)
        t = defaultdict(dict)
        for r in nrows:
            k = (r["dyn"], round(float(r["gamma"]), 4))
            assert r["method"] == "kmpl_clear", r["method"]
            assert r["seed"] not in t[k]
            t[k][r["seed"]] = r
        m = defaultdict(dict)
        for r in mrows:
            m[(r["method"], r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r
        for dy in ["R15", "R30"]:
            for g in [0.06, 0.1, 0.15]:
                cell = t[(dy, g)]
                assert set(cell) == set(seeds), (ms, dy, g, len(cell))
                pt = np.array([cell[s]["reach_nc_point"] for s in seeds])
                sg = np.array([cell[s]["reach_nc_continuous"] for s in seeds])
                fz = np.array([m[("kmpl", dy, g)][s]["reach_nc_point"] for s in seeds])
                fzs = np.array([m[("kmpl", dy, g)][s]["reach_nc_continuous"] for s in seeds])
                vf = np.array([m[("vfh3d", dy, g)][s]["reach_nc_continuous"] for s in seeds])
                ap = np.array([m[("surface_apf", dy, g)][s]["reach_nc_continuous"] for s in seeds])
                c += 1
                row = dict(variant=ms, dyn=dy, gamma=g, C_pt=float(pt.mean()), C_seg=float(sg.mean()),
                           L_N=float(pt.mean() - sg.mean()), lost=int(sum(cell[s]["lost_by_continuous"] for s in seeds)),
                           frozen_pt=float(fz.mean()), frozen_seg=float(fzs.mean()), S_N=float((pt - fz).mean()),
                           vfh_seg=float(vf.mean()), apf_seg=float(ap.mean()),
                           D_V=float((sg - vf).mean()), D_V_ci=boot(sg - vf, 1400 + c),
                           D_A=float((sg - ap).mean()), D_A_ci=boot(sg - ap, 1500 + c))
                out.append(row)
                print(f"{ms:15s} {dy} {g:.2f} C_pt {row['C_pt']:.3f} C_seg {row['C_seg']:.3f} lost {row['lost']} "
                      f"S_N {row['S_N']:+.3f} | VFH {row['vfh_seg']:.3f} D_V {row['D_V']:+.3f} "
                      f"{[round(x, 3) for x in row['D_V_ci']]} | APF {row['apf_seg']:.3f} D_A {row['D_A']:+.3f}")
    return dict(seeds="5001-5030", rows=out)


if __name__ == "__main__":
    part = sys.argv[1]
    res = dict(x1=x1, m1=m1, m2=m2, n1=n1)[part]()
    p = OUT / f"r12_{part}_summary_2026-11-20.json"
    p.write_text(json.dumps(dict(script="r12_summary.py", part=part, post_hoc=True, **res), indent=1))
    print(p)
