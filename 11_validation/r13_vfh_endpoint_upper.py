"""KMPL minus VFH+ under the sampled (endpoint) rule when VFH+ boundary exits are counted as reaches, by first terminating event.
Reads stored evaluation records (conf_eval_kmpl, conf_eval_vfh_turn; inside, seeds 5001-5030, 15 UAVs). Per UAV, VFH+ counts as reached when
(a) it reached the goal without contact, or (b) its first terminating event was a boundary exit (first_contact_step < 0 and outcome boundary_failure);
the variant 'with timeouts' also counts a VFH+ UAV that was still flying without contact at the time limit (first_contact_step < 0 and outcome timeout).
Exits and timeouts after an earlier obstacle contact are not counted. Mean over seeds of the difference KMPL contact-free reach minus that bound.
    python r13_vfh_endpoint_upper.py
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

from r10_confirm_judge import RNG_SEED, perm_p

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
OUT = Path(__file__).resolve().parent / "r13_vfh_endpoint_upper_2026-11-21.json"
SEEDS = range(5001, 5031)
GAM = [0.03, 0.045, 0.06, 0.08, 0.10, 0.15]
PAT = re.compile(r"__(holo|R7\.5|R15|R30)__([\d.]+)__(\d+)__inside\.json$")


def load(folder):
    out = {}
    for p in glob.glob(str(CONF / folder / "records" / "*__inside.json")):
        m = PAT.search(p)
        out[(m.group(1), float(m.group(2)), int(m.group(3)))] = p
    return out


def counts(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))["result"]
    c = dict(reach=0, exit=0, tmo=0, n=len(r["outcomes"]))
    for o in r["outcomes"]:
        if o["first_contact_step"] < 0:
            if o["outcome"] == "reached":
                c["reach"] += 1
            elif o["outcome"] == "boundary_failure":
                c["exit"] += 1
            elif o["outcome"] == "timeout":
                c["tmo"] += 1
    assert c["reach"] == r["reached_first_contact_count"]
    return c


def main():
    k, v = load("conf_eval_kmpl"), load("conf_eval_vfh_turn")
    rows = []
    for d in ("R7.5", "R15", "R30"):
        for g in GAM:
            a = [counts(k[(d, g, s)]) for s in SEEDS]; b = [counts(v[(d, g, s)]) for s in SEEDS]
            n = len(a)
            km = sum(x["reach"] / x["n"] for x in a) / n
            vf = sum(x["reach"] / x["n"] for x in b) / n
            ex = sum((x["reach"] + x["exit"]) / x["n"] for x in b) / n
            tm = sum((x["reach"] + x["exit"] + x["tmo"]) / x["n"] for x in b) / n
            kv = np.array([x["reach"] / x["n"] for x in a]); ev = np.array([(x["reach"] + x["exit"]) / x["n"] for x in b])
            p_ex = perm_p(kv - ev, True, np.random.default_rng([RNG_SEED, 1200, len(rows), 1]))
            rows.append(dict(dyn=d, gamma=g, p_greater_exits=p_ex, kmpl=km, vfh=vf, diff_plain=km - vf, diff_exits=km - ex, diff_exits_timeouts=km - tm,
                             vfh_exits=sum(x["exit"] for x in b), vfh_timeouts=sum(x["tmo"] for x in b), kmpl_timeouts=sum(x["tmo"] for x in a)))
    ps = [r["p_greater_exits"] for r in rows]; m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); rows[i]["p_holm18_exits"] = min(1.0, run)
    OUT.write_text(json.dumps(dict(script="r13_vfh_endpoint_upper.py", post_hoc=True, rows=rows), indent=1), encoding="ascii")
    for r in rows:
        if r["dyn"] == "R30":
            print(r["gamma"], f"{r['diff_exits']:.3f} {r['diff_exits_timeouts']:.3f}", r["vfh_exits"], r["vfh_timeouts"], r["kmpl_timeouts"])


if __name__ == "__main__":
    main()
