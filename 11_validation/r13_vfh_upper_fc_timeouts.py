"""VFH+ upper bound crediting boundary exits AND timeouts without a prior contact (R30, gamma 0.06-0.15), exact
segment rule.

Input: per-UAV replay rows of r13_vfh_seg_peruav.py (r13_measure/vfh_peruav_conf_eval.jsonl, seeds 5001-5030,
code version D; vfh_peruav_r12_x1.jsonl, seeds 6001-6030, code version H), each episode identical to its stored record.
Per UAV, with s = first segment-contact step (-1 if none) and c = first point-contact step:
  segment reach reached_first_contact and s < 0
  exit credited outcome boundary_failure and c < 0 and s < 0 (the exit step itself is not tested)
  timeout credited outcome timeout and c < 0 and s < 0
Upper bound = (segment reaches + credited exits + credited timeouts) / n_uav. Compared with KMPL-clear (segment
rule; r11/r11_clear_contact.json and r12/r12_x1_contact.json). CI and rng keys as r13_vfh_upper_fc.seg_family
(r11: [20261117, 1100+ci+1, 5, 3] with ci the index in the 20-cell list; r12_x1: [20261117, 1200+i, 5, 3]).
Checks: segment reach and the exits-only difference must equal the values of r13_vfh_upper_fc.py (vfh_seg_*.jsonl and
r13_vfh_upper_fc_2026-11-21.json).
    python r13_vfh_upper_fc_timeouts.py -> r13_vfh_upper_fc_timeouts_2026-11-21.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
M = R / "r13_measure"
V = Path(__file__).resolve().parent
G = [0.06, 0.08, 0.1, 0.15]
CELLS20 = [(dy, g) for dy in rt.DYNS for g in [0.06, 0.08, 0.1, 0.15, 0.2]]


def run(peruav, segrows, kmpl_file, seeds, key, d_task):
    P = {(round(r["gamma"], 4), r["seed"]): r for r in map(json.loads, Path(peruav).read_text(encoding="utf-8").splitlines())}
    Sg = {(round(r["gamma"], 4), r["seed"]): r for r in map(json.loads, Path(segrows).read_text(encoding="utf-8").splitlines())
          if r["dyn"] == "R30"}
    km = defaultdict(dict)
    for r in json.loads(Path(kmpl_file).read_text())["rows"]:
        if r["method"] == "kmpl_clear" and r["dyn"] == "R30":
            km[round(float(r["gamma"]), 4)][r["seed"]] = r["reach_nc_continuous"]
    out, checks = [], dict(episodes=0, identical=0, seg_reach_equal=0, exits_equal=0)
    for i, g in enumerate(G):
        reach, ex, to, to_all, n = [], [], [], [], []
        for s in seeds:
            r = P[(g, s)]
            checks["episodes"] += 1
            checks["identical"] += int(r["identical_to_record"])
            u = r["uavs"]
            nc = [x["first_contact_step"] < 0 and x["first_segment_contact_step"] < 0 for x in u]
            sr = sum(x["reached_first_contact"] and x["first_segment_contact_step"] < 0 for x in u)
            e = sum(x["outcome"] == "boundary_failure" and c for x, c in zip(u, nc))
            t = sum(x["outcome"] == "timeout" and c for x, c in zip(u, nc))
            checks["seg_reach_equal"] += int(sr / r["n_uav"] == Sg[(g, s)]["reach_nc_continuous"])
            checks["exits_equal"] += int(e == Sg[(g, s)]["exits_fc_segment"])
            reach.append(sr); ex.append(e); to.append(t); n.append(r["n_uav"])
            to_all.append(sum(x["outcome"] == "timeout" for x in u))
        reach, ex, to, n = (np.array(x, float) for x in (reach, ex, to, n))
        k = np.array([km[g][s] for s in seeds])
        v = reach / n
        de, d = k - (v + ex / n), k - (v + (ex + to) / n)
        rk = key(g, i)
        out.append(dict(dyn="R30", gamma=g, kmpl_clear=float(k.mean()), vfh3d_seg=float(v.mean()),
                        exits_credited=int(ex.sum()), timeouts_credited=int(to.sum()), timeouts_all=int(sum(to_all)),
                        upper_exits_only=float((v + ex / n).mean()), d_upper_exits_only=float(de.mean()),
                        d_exits_only_equals_task_D=bool(float(de.mean()) == d_task[g]),
                        upper_exits_and_timeouts=float((v + (ex + to) / n).mean()),
                        d_upper_exits_and_timeouts=float(d.mean()),
                        ci95=rt.boot_ci(d, np.random.default_rng([rt.RNG_SEED, rk, 5, 3]))))
    return out, checks


def main():
    D = json.loads((V / "r13_vfh_upper_fc_2026-11-21.json").read_text())
    d11 = {r["gamma"]: r["d_upper_fc"] for r in D["family_r11_clear_judge_segment"]["rows"] if r["dyn"] == "R30"}
    d12 = {r["gamma"]: r["d_upper_fc"] for r in D["family_r12_x1_segment"]["rows"]}
    a, ca = run(M / "vfh_peruav_conf_eval.jsonl", M / "vfh_seg_conf_eval.jsonl", R / "r11/r11_clear_contact.json",
                list(range(5001, 5031)), lambda g, i: 1100 + CELLS20.index(("R30", g)) + 1, d11)
    b, cb = run(M / "vfh_peruav_r12_x1.jsonl", M / "vfh_seg_r12_x1.jsonl", R / "r12/r12_x1_contact.json",
                list(range(6001, 6031)), lambda g, i: 1200 + i, d12)
    doc = dict(script="r13_vfh_upper_fc_timeouts.py", version="exact segment rule (per-UAV replay, r13_vfh_seg_peruav.py)",
               rule=("upper = (segment reaches + exits with no point or segment contact before the exit + timeouts with "
                     "no point or segment contact) / n_uav"),
               checks_5001_5030=ca, checks_6001_6030=cb, seeds_5001_5030=a, seeds_6001_6030=b)
    p = V / "r13_vfh_upper_fc_timeouts_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(ca, cb)
    for name, rows in (("5001-5030", a), ("6001-6030", b)):
        for r in rows:
            print(name, r["gamma"], f"exits {r['exits_credited']} to {r['timeouts_credited']}/{r['timeouts_all']} "
                  f"d_exits {r['d_upper_exits_only']:+.4f} (=D {r['d_exits_only_equals_task_D']}) "
                  f"d_both {r['d_upper_exits_and_timeouts']:+.4f} ci [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()
