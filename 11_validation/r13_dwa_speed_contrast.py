"""Post hoc contrast of the two DWA variants that differ only in candidate speeds: speed sampling (dwa_s2) minus fixed speed (dwa_s1).
Reads stored evaluation records (conf_eval_dwa_s1, conf_eval_dwa_s2, inside, seeds 5001-5030); uses the test and bootstrap functions of
r10_confirm_judge.py without modifying any registered script. Two-sided sign-flip permutation test (200,000 sign flips), Holm over the six cells,
95% percentile bootstrap (10,000 resamples) over seeds, own fixed random streams.
    python r13_dwa_speed_contrast.py
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

from r10_confirm_judge import N_BOOT, RNG_SEED, perm_p

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
OUT = Path(__file__).resolve().parent / "r13_dwa_speed_contrast_2026-11-21.json"
CELLS = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]
SEEDS = list(range(5001, 5031))
PAT = re.compile(r"__(R7\.5|R15|R30)__([\d.]+)__(\d+)__inside\.json$")


def load(folder):
    out = {}
    for p in glob.glob(str(CONF / folder / "records" / "*__inside.json")):
        m = PAT.search(p)
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        res = r["result"]
        out[(m.group(1), float(m.group(2)), int(m.group(3)))] = (res["reached_first_contact_count"] / res["n_uav"], r["params"]["speeds"], r["params"].get("weights"))
    return out


def two_sided(d, r1, r2):
    return min(1.0, 2.0 * min(perm_p(d, True, r1), perm_p(d, False, r2)))


def holm_adj(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    s1, s2 = load("conf_eval_dwa_s1"), load("conf_eval_dwa_s2")
    rows = []
    for ci, (d, g) in enumerate(CELLS):
        a = np.array([s2[(d, g, s)][0] for s in SEEDS]); b = np.array([s1[(d, g, s)][0] for s in SEEDS])
        assert all(s2[(d, g, s)][1] == [6.0, 10.0] and s1[(d, g, s)][1] == [10.0] for s in SEEDS)
        w1 = {json.dumps(s1[(d, g, s)][2]) for s in SEEDS}; w2 = {json.dumps(s2[(d, g, s)][2]) for s in SEEDS}
        assert len(w1) == 1 and len(w2) == 1
        x = a - b
        r = [np.random.default_rng([RNG_SEED, 1010, ci, j]) for j in range(3)]
        idx = r[2].integers(0, len(x), size=(N_BOOT, len(x)))
        bm = x[idx].mean(axis=1)
        rows.append(dict(dyn=d, gamma=g, s2=float(a.mean()), s1=float(b.mean()), diff=float(x.mean()), ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                         p=two_sided(x, r[0], r[1]), weights_s1=json.loads(w1.pop()), weights_s2=json.loads(w2.pop())))
    adj = holm_adj([r["p"] for r in rows])
    for r, a_ in zip(rows, adj):
        r["p_holm"] = a_
        r["weights_differ"] = r["weights_s1"] != r["weights_s2"]
    OUT.write_text(json.dumps(dict(script="r13_dwa_speed_contrast.py", post_hoc=True, n_perm=200000, n_boot=N_BOOT, rng_seed=RNG_SEED, holm_family=6, rows=rows), indent=1), encoding="ascii")
    for r in rows:
        print(r["dyn"], r["gamma"], f"{r['diff']:+.3f}", [round(v, 3) for v in r["ci95"]], f"p_holm={r['p_holm']:.4f}", r["weights_differ"])


if __name__ == "__main__":
    main()
