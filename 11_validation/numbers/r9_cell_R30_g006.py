"""R30, gamma 0.06 (inside, sampled rule, seeds 5001-5030): KMPL minus VFH+ under plain / exits credited / exits+timeouts credited.
Reads stored evaluation records only. Seed-level percentile bootstrap, 10000 resamples. Run: python -I r9_cell_R30_g006.py"""
import glob, json, re
from pathlib import Path
import numpy as np
CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[2].joinpath("runs").as_posix() + "/confirm")); SEEDS = range(5001, 5031)
PAT = re.compile(r"__(holo|R7\.5|R15|R30)__([\d.]+)__(\d+)__inside\.json$")
def load(folder):
    o = {}
    for p in glob.glob(str(CONF / folder / "records" / "*__inside.json")):
        m = PAT.search(p)
        if m.group(1) == "R30" and float(m.group(2)) in (0.03, 0.045, 0.06, 0.08, 0.10, 0.15):
            o[(float(m.group(2)), int(m.group(3)))] = p
    return o
def cnt(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))["result"]
    c = dict(reach=0, exit=0, tmo=0, exit_any=0, n=len(r["outcomes"]))
    for o in r["outcomes"]:
        if o["outcome"] == "boundary_failure":
            c["exit_any"] += 1
        if o["first_contact_step"] < 0:
            k = {"reached": "reach", "boundary_failure": "exit", "timeout": "tmo"}.get(o["outcome"])
            if k: c[k] += 1
    return c
K, V = load("conf_eval_kmpl"), load("conf_eval_vfh_turn")
res = []
for g in (0.06, 0.08, 0.10, 0.15):
    a = [cnt(K[(g, s)]) for s in SEEDS]; b = [cnt(V[(g, s)]) for s in SEEDS]
    f = lambda x, e, t: (x["reach"] + e * x["exit"] + t * x["tmo"]) / x["n"]
    variants = {
        "plain": (np.array([f(x, 0, 0) for x in a]), np.array([f(x, 0, 0) for x in b])),
        "vfh_exits_credited": (np.array([f(x, 0, 0) for x in a]), np.array([f(x, 1, 0) for x in b])),
        "vfh_exits_any_credited_prefixed_count": (np.array([f(x, 0, 0) for x in a]), np.array([(x["reach"] + x["exit_any"]) / x["n"] for x in b])),
        "vfh_exits_timeouts_credited": (np.array([f(x, 0, 0) for x in a]), np.array([f(x, 1, 1) for x in b])),
        "both_exits_timeouts_credited": (np.array([f(x, 1, 1) for x in a]), np.array([f(x, 1, 1) for x in b])),
    }
    rng = np.random.default_rng([20261122, 5, int(g * 1000)])
    idx = rng.integers(0, 30, size=(10000, 30))
    for name, (k, v) in variants.items():
        d = k - v; m = d[idx].mean(1)
        res.append(dict(dyn="R30", gamma=g, variant=name, n_seeds=30, diff=float(d.mean()),
                        ci_seed=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
                        share_resamples_below_0p10=float((m < 0.10).mean()),
                        vfh_exits=sum(x["exit"] for x in b), vfh_timeouts=sum(x["tmo"] for x in b),
                        kmpl_exits=sum(x["exit"] for x in a), kmpl_timeouts=sum(x["tmo"] for x in a)))
Path(__file__).with_name("r9_cell_R30_g006.json").write_text(json.dumps(res, indent=1), encoding="ascii")
for r in res:
    print(r["gamma"], f"{r['variant']:30s} {r['diff']:+.4f} [{r['ci_seed'][0]:+.3f},{r['ci_seed'][1]:+.3f}] P(mean<0.10)={r['share_resamples_below_0p10']:.3f}", "vfh exit/tmo", r["vfh_exits"], r["vfh_timeouts"], "kmpl exit/tmo", r["kmpl_exits"], r["kmpl_timeouts"])
