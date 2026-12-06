"""Clustered placement and chained-sphere obstacles (exploratory, descriptive only; rules written down
before the runs). Endpoint-rule no-contact reach per arm, side by side with
the uniform-placement confirmatory values (same dyn, gamma, seeds, selected configs). Seed-bootstrap 95% CI of
paired differences, no tests.
    python r11_shape_summary.py -> r11_shape_summary_2026-11-19.json
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
SEEDS = rt.SEEDS
ARMS = {"kmpl": "kmpl", "vfh3d": "vfh", "surface_apf": "surface_apf"}


def boot(d, seed):
    rng = np.random.default_rng([20261117, 300 + seed])
    m = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    tab = defaultdict(dict)
    n = 0
    for f in glob.glob(str(R / "r11/r11_shape/records/*.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        k, x = r["key"], r["result"]
        key = (k["method"], k["mission_set"], k["dyn"], round(float(k["gamma"]), 4))
        assert k["seed"] not in tab[key], key
        tab[key][k["seed"]] = x
        n += 1
    assert n == 1080, n
    uni = {m: rt.load_arm(*rt.ARMS[a]) for m, a in ARMS.items()}
    fr = lambda x: x["reached_first_contact_count"] / x["n_uav"]
    rows, c = [], 0
    for ms in ["inside_cluster", "inside_chain"]:
        for dy in ["R15", "R30"]:
            for g in [0.06, 0.1, 0.15]:
                row = dict(variant=ms, dyn=dy, gamma=g)
                v = {}
                for m in ARMS:
                    cell = tab[(m, ms, dy, g)]
                    assert set(cell) == set(SEEDS), (m, ms, dy, g, len(cell))
                    v[m] = np.array([fr(cell[s]) for s in SEEDS])
                    u = rt.vec(uni[m], "inside", dy, g)
                    row[m] = float(v[m].mean())
                    row[m + "_uniform"] = float(u.mean())
                    row[m + "_boundary"] = float(np.mean([cell[s]["boundary_failure_count"] / cell[s]["n_uav"] for s in SEEDS]))
                for b in ["vfh3d", "surface_apf"]:
                    c += 1
                    d = v["kmpl"] - v[b]
                    row["d_" + b] = float(d.mean())
                    row["ci_" + b] = boot(d, c)
                rows.append(row)
    p = Path(__file__).resolve().parent / "r11_shape_summary_2026-11-19.json"
    p.write_text(json.dumps(dict(script="r11_shape_summary.py", exploratory=True, descriptive=True, rows=rows), indent=1))
    for r in rows:
        print(f"{r['variant']:15s} {r['dyn']} {r['gamma']:.2f} | KMPL {r['kmpl']:.3f} (uni {r['kmpl_uniform']:.3f}) "
              f"VFH {r['vfh3d']:.3f} (uni {r['vfh3d_uniform']:.3f}) APF {r['surface_apf']:.3f} (uni {r['surface_apf_uniform']:.3f}) "
              f"| d_vfh {r['d_vfh3d']:+.3f} {[round(x, 3) for x in r['ci_vfh3d']]} d_apf {r['d_surface_apf']:+.3f}")
    print(p)


if __name__ == "__main__":
    main()
