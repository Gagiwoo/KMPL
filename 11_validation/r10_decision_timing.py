"""Wall-clock computation time per decision (policy.act + speed_request) for each method,
measured in ONE process (no parallel workers) on the platform described in the paper.

Methods and configurations are taken from the confirmatory eval plans (the selected config of each cell),
so the timed code is exactly the evaluated code (code version D). The engine is run normally; only policy.act
is wrapped with time.perf_counter_ns around the call (the decision is unchanged and the result is checked
against the confirmatory record when one exists).
Reported per method and cell: number of decisions, median, 95th percentile, max (ms), and the fraction of
decisions above the 0.1 s control step. Background load is recorded (CPU percent before/after, psutil 3 s).
Also reported: mean, p99, CPU time per decision (process_time; wall/CPU ratio flags background
interference), and the number of visible obstacles passed to the policy per decision (n_loc).

    python r10_decision_timing.py --plans PLAN1 PLAN2 ... --cells R30:0.20 R15:0.20 --seeds 5001 5002 5003 --records DIR... --out OUT.json (run from the crescent directory of code version D)
"""
import argparse
import glob
import json
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))


def load_cfgs(plan_paths, cells):
    out = []
    for pp in plan_paths:
        plan = json.loads(Path(pp).read_text(encoding="utf-8"))
        for st in plan["stages"]:
            if st.get("mission_sets", ["inside"]) != ["inside"]:
                continue
            for d in st["dyn"]:
                for g in st["gamma"]:
                    if (d, float(g)) in cells:
                        c = st["cfgs"][0]
                        out.append(dict(method=st["method"], dyn=d, gamma=float(g), params=c["params"],
                                        cfg_id=c["cfg_id"], stage=st["stage"], max_steps=plan.get("max_steps", 700),
                                        sense_radius=plan.get("sense_radius", 30.0)))
    return out


def cpu_load():
    """CPU load in percent, psutil over 3 s."""
    import psutil
    return float(psutil.cpu_percent(interval=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", nargs="+", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--records", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-rows", type=int, default=None)
    a = ap.parse_args()
    from validation_r10.engine import episode_r10
    from validation_r10.runner import make_policy
    from validation_r10.scenes import make_scene_r10
    cells = {(c.split(":")[0], float(c.split(":")[1])) for c in a.cells}
    cfgs = load_cfgs(a.plans, cells)
    recmap = {}
    for d in a.records:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k = r["key"]
            recmap[(k["method"], json.dumps(r["params"], sort_keys=True), k["dyn"], float(k["gamma"]), k["seed"],
                    k["mission_set"])] = r["result"]
    load_before = cpu_load()
    rows = []
    for c in cfgs:
        times, cpu, nloc, checks = [], [], [], []
        for s in a.seeds:
            pol = make_policy(c["method"], c["params"], c["dyn"])
            orig = pol.act

            def timed(*args, _o=orig):
                c0 = time.process_time_ns()
                t0 = time.perf_counter_ns()
                out = _o(*args)
                times.append(time.perf_counter_ns() - t0)
                cpu.append(time.process_time_ns() - c0)
                nloc.append(len(args[5]))
                return out
            pol.act = timed
            res = episode_r10(make_scene_r10(c["gamma"], s, "inside"), c["dyn"], pol, max_steps=c["max_steps"],
                              sense_radius=c["sense_radius"])
            ref = recmap.get((c["method"], json.dumps(c["params"], sort_keys=True), c["dyn"], c["gamma"], s, "inside"))
            checks.append(None if ref is None else bool(ref["outcomes"] == res["outcomes"]))
        ms_all = np.array(times) / 1e6
        first_ms = float(ms_all[0])
        ms = ms_all[1:]
        cpu_ms = np.array(cpu[1:]) / 1e6
        nl = np.array(nloc[1:])
        wall_over_cpu = float(ms.sum() / cpu_ms.sum()) if cpu_ms.sum() > 0 else None
        rows.append(dict(method=c["method"], cfg_id=c["cfg_id"], dyn=c["dyn"], gamma=c["gamma"], seeds=a.seeds,
                         n_decisions=int(len(ms)), mean_ms=float(ms.mean()), median_ms=float(np.median(ms)),
                         p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                         cpu_mean_ms=float(cpu_ms.mean()), wall_over_cpu=wall_over_cpu,
                         n_loc_mean=float(nl.mean()), n_loc_p95=float(np.percentile(nl, 95)),
                         max_ms=float(ms.max()), first_call_ms=first_ms, frac_over_100ms=float((ms > 100).mean()), matches_record=checks))
        print(f"{c['method']:10s} {c['cfg_id']:22s} {c['dyn']:4s} g={c['gamma']:<5} n={len(ms)} "
              f"mean={ms.mean():.2f} median={np.median(ms):.2f} p95={np.percentile(ms, 95):.2f} max={ms.max():.1f} ms "
              f"over0.1s={(ms > 100).mean():.4f} match={checks}", flush=True)
    if a.expect_rows is not None and len(rows) != a.expect_rows:
        raise SystemExit(f"expected {a.expect_rows} rows, got {len(rows)}")
    doc = dict(script="r10_decision_timing.py", cpu_load_before=load_before, cpu_load_after=cpu_load(),
               note="single process; decision = policy.act call; KMPL/DWA include their rollouts", rows=rows)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")


if __name__ == "__main__":
    main()
