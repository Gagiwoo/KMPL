"""Strong-cluster layout (post hoc, descriptive; rules fixed before any geometry or result).
Rows added to the clustered-layout table of r11_shape_summary.py; no tests, seed-bootstrap 95% CI of paired differences only.
  shape endpoint-rule no-contact reach per arm (records), side by side with the uniform confirmatory values and the
         weak-cluster (inside_cluster, r11_shape) values, d = KMPL - reactive with CI (as r11_shape_summary).
  m2 point vs segment rule per arm (contact check), as r12_summary m2.
  n1 KMPL-clear point/segment, S_N vs KMPL point (no margin), D_V and D_A vs the segment values, as r12_summary n1.
The geometry of both cluster settings (generation rule and VMR) is copied from r14_cluster_select_2026-11-21.json.
    python r14_summary.py -> r14_summary_2026-11-21.json
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
OUT = Path(__file__).resolve().parent
MS = "inside_cluster_strong"
SEEDS = list(range(5001, 5031))
CELLS = [(dy, g) for dy in ("R15", "R30") for g in (0.06, 0.1, 0.15)]
ARMS = {"kmpl": "kmpl", "vfh3d": "vfh", "surface_apf": "surface_apf"}


def boot(d, *key):
    return rt.boot_ci(d, np.random.default_rng([rt.RNG_SEED, *key]))


def contact_table(path, n_expect):
    D = json.loads(Path(path).read_text())
    assert D["mismatches"] == [], (path, len(D["mismatches"]))
    assert D["n"] == n_expect, (path, D["n"])
    return D["rows"]


def records(folder, n_expect):
    tab = defaultdict(dict)
    n = 0
    for f in glob.glob(str(folder / "records" / "*.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        k = r["key"]
        key = (k["method"], k["mission_set"], k["dyn"], round(float(k["gamma"]), 4))
        assert k["seed"] not in tab[key], key
        tab[key][k["seed"]] = r["result"]
        n += 1
    assert n == n_expect, (folder, n)
    return tab


def fr(x):
    return x["reached_first_contact_count"] / x["n_uav"]


def geometry():
    g = json.loads((OUT / "r14_cluster_select_2026-11-21.json").read_text())
    sel = g["selected"]
    cand = [c for c in g["candidates"] if c["m"] == sel["m"] and c["sigma"] == sel["sigma"]][0]
    keep = ("n_obstacles", "vmr_median", "nn_median", "empty_fraction_median")
    return dict(
        strong=dict(rule=f"K = ceil(n/{sel['m']}) uniform centres, N(0, {sel['sigma']:g}^2 I) offsets, stream "
                         f"{g['strong_stream']}", m=sel["m"], sigma=sel["sigma"],
                    rows={k: {f: v[f] for f in keep} for k, v in cand["rows"].items()}),
        weak=dict(rule="K = ceil(n/12) uniform centres, N(0, 20^2 I) offsets, stream 3003", m=12, sigma=20.0,
                  rows={k: {f: v[f] for f in keep} for k, v in g["reference"]["existing_cluster_m12_s20"].items()}),
        uniform=dict(rows={k: {f: v[f] for f in keep} for k, v in g["reference"]["uniform"].items()}))


def shape():
    tab = records(R / "r14/r14_cluster", 540)
    weak = records(R / "r11/r11_shape", 1080)
    uni = {m: rt.load_arm(*rt.ARMS[a]) for m, a in ARMS.items()}
    rows, c = [], 0
    for dy, g in CELLS:
        row = dict(variant=MS, dyn=dy, gamma=g)
        v = {}
        for m in ARMS:
            cell = tab[(m, MS, dy, g)]
            assert set(cell) == set(SEEDS), (m, dy, g, len(cell))
            w = weak[(m, "inside_cluster", dy, g)]
            assert set(w) == set(SEEDS)
            v[m] = np.array([fr(cell[s]) for s in SEEDS])
            row[m] = float(v[m].mean())
            row[m + "_uniform"] = float(rt.vec(uni[m], "inside", dy, g).mean())
            row[m + "_weak_cluster"] = float(np.mean([fr(w[s]) for s in SEEDS]))
            row[m + "_boundary"] = float(np.mean([cell[s]["boundary_failure_count"] / cell[s]["n_uav"] for s in SEEDS]))
        for b in ["vfh3d", "surface_apf"]:
            c += 1
            d = v["kmpl"] - v[b]
            row["d_" + b] = float(d.mean())
            row["ci_" + b] = boot(d, 1600 + c)
        rows.append(row)
        print(f"{dy} {g:.2f} | KMPL {row['kmpl']:.3f} (uni {row['kmpl_uniform']:.3f}, weak {row['kmpl_weak_cluster']:.3f}) "
              f"VFH {row['vfh3d']:.3f} (uni {row['vfh3d_uniform']:.3f}, weak {row['vfh3d_weak_cluster']:.3f}) "
              f"APF {row['surface_apf']:.3f} (uni {row['surface_apf_uniform']:.3f}, weak {row['surface_apf_weak_cluster']:.3f}) "
              f"| d_vfh {row['d_vfh3d']:+.3f} {[round(x, 3) for x in row['ci_vfh3d']]} "
              f"d_apf {row['d_surface_apf']:+.3f} {[round(x, 3) for x in row['ci_surface_apf']]}")
    return rows


def m2():
    rows = contact_table(R / "r14/r14_cluster_contact.json", 540)
    t = defaultdict(list)
    for r in rows:
        assert r["mission_set"] == MS
        t[(r["method"], r["dyn"], round(float(r["gamma"]), 4))].append(r)
    out = []
    for (m, dy, g), rr in sorted(t.items()):
        assert len(rr) == 30 and len({r["seed"] for r in rr}) == 30, (m, dy, g)
        row = dict(variant=MS, method=m, dyn=dy, gamma=g,
                   point=float(np.mean([r["reach_nc_point"] for r in rr])),
                   seg=float(np.mean([r["reach_nc_continuous"] for r in rr])),
                   lost=int(sum(r["lost_by_continuous"] for r in rr)))
        out.append(row)
        print(f"{m:12s} {dy} {g:.2f} pt {row['point']:.3f} seg {row['seg']:.3f} lost {row['lost']}")
    assert len(out) == 18
    return out


def n1():
    nrows = contact_table(R / "r14/r14_clear_contact.json", 180)
    mrows = contact_table(R / "r14/r14_cluster_contact.json", 540)
    t = defaultdict(dict)
    for r in nrows:
        k = (r["dyn"], round(float(r["gamma"]), 4))
        assert r["method"] == "kmpl_clear" and r["mission_set"] == MS, (r["method"], r["mission_set"])
        assert r["seed"] not in t[k]
        t[k][r["seed"]] = r
    m = defaultdict(dict)
    for r in mrows:
        m[(r["method"], r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r
    out, c = [], 0
    for dy, g in CELLS:
        cell = t[(dy, g)]
        assert set(cell) == set(SEEDS), (dy, g, len(cell))
        pt = np.array([cell[s]["reach_nc_point"] for s in SEEDS])
        sg = np.array([cell[s]["reach_nc_continuous"] for s in SEEDS])
        fz = np.array([m[("kmpl", dy, g)][s]["reach_nc_point"] for s in SEEDS])
        fzs = np.array([m[("kmpl", dy, g)][s]["reach_nc_continuous"] for s in SEEDS])
        vf = np.array([m[("vfh3d", dy, g)][s]["reach_nc_continuous"] for s in SEEDS])
        ap = np.array([m[("surface_apf", dy, g)][s]["reach_nc_continuous"] for s in SEEDS])
        c += 1
        row = dict(variant=MS, dyn=dy, gamma=g, C_pt=float(pt.mean()), C_seg=float(sg.mean()),
                   L_N=float(pt.mean() - sg.mean()), lost=int(sum(cell[s]["lost_by_continuous"] for s in SEEDS)),
                   frozen_pt=float(fz.mean()), frozen_seg=float(fzs.mean()), S_N=float((pt - fz).mean()),
                   vfh_seg=float(vf.mean()), apf_seg=float(ap.mean()),
                   D_V=float((sg - vf).mean()), D_V_ci=boot(sg - vf, 1700 + c),
                   D_A=float((sg - ap).mean()), D_A_ci=boot(sg - ap, 1800 + c))
        out.append(row)
        print(f"{dy} {g:.2f} C_pt {row['C_pt']:.3f} C_seg {row['C_seg']:.3f} lost {row['lost']} "
              f"S_N {row['S_N']:+.3f} | VFH {row['vfh_seg']:.3f} D_V {row['D_V']:+.3f} "
              f"{[round(x, 3) for x in row['D_V_ci']]} | APF {row['apf_seg']:.3f} D_A {row['D_A']:+.3f} "
              f"{[round(x, 3) for x in row['D_A_ci']]}")
    return out


def main():
    res = dict(script="r14_summary.py", post_hoc=True, descriptive=True, seeds="5001-5030",
               prespec='planning file of 2026-11-21',
               geometry=geometry(), shape=shape(), m2=m2(), n1=n1())
    p = OUT / "r14_summary_2026-11-21.json"
    p.write_text(json.dumps(res, indent=1), encoding="ascii")
    print(p)


if __name__ == "__main__":
    main()
