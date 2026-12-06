"""Decision timing, repeated runs. Same harness as r10_decision_timing.py with one addition outside the
timed region: the UAV index of every policy.act call is kept, so each decision can be classified afterwards as
before or after that UAV's first obstacle contact (from the episode outcome first_contact_step).

Timed quantity, configurations, engine, seeds, warm-up exclusion (first call of a configuration), CPU-load
measurement (psutil over 3 s before and after) and record check are those of r10_decision_timing.py. The
statistics over all decisions are defined exactly as there. Additionally reported: the same statistics over the
decisions made at or before the UAV's first contact step (a UAV is active from step 1, so its k-th call is at
step k; the decision at the first-contact step is the one that led to the contact and is kept; later calls,
made while the engine keeps the UAV until its fourth contact step, are dropped). A UAV without contact keeps all.
Raw per-decision times are saved next to the output (OUT.raw.json) for later pooling.

    python r13_decision_timing.py --plans PLAN1 ... --cells R30:0.03... --seeds 5001... --records DIR...
        --out OUT.json [--expect-rows N] (run from the crescent directory of code version D, single process)
"""
import argparse
import glob
import json
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r10_decision_timing import load_cfgs, cpu_load


def stats(ms):
    return dict(n_decisions=int(len(ms)), mean_ms=float(ms.mean()), median_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()),
                frac_over_100ms=float((ms > 100).mean()))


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
    rows, raw = [], []
    for c in cfgs:
        times, cpu, nloc, checks, before = [], [], [], [], []
        for s in a.seeds:
            pol = make_policy(c["method"], c["params"], c["dyn"])
            orig = pol.act
            uav = []

            def timed(*args, _o=orig, _u=uav):
                c0 = time.process_time_ns()
                t0 = time.perf_counter_ns()
                out = _o(*args)
                times.append(time.perf_counter_ns() - t0)
                cpu.append(time.process_time_ns() - c0)
                nloc.append(len(args[5]))
                _u.append(args[0])
                return out
            pol.act = timed
            res = episode_r10(make_scene_r10(c["gamma"], s, "inside"), c["dyn"], pol, max_steps=c["max_steps"],
                              sense_radius=c["sense_radius"])
            ref = recmap.get((c["method"], json.dumps(c["params"], sort_keys=True), c["dyn"], c["gamma"], s, "inside"))
            checks.append(None if ref is None else bool(ref["outcomes"] == res["outcomes"]))
            fc = [o["first_contact_step"] for o in res["outcomes"]]
            count = {}
            for i in uav:
                count[i] = count.get(i, 0) + 1
                before.append(fc[i] < 0 or count[i] <= fc[i])
        ms_all = np.array(times) / 1e6
        first_ms = float(ms_all[0])
        ms = ms_all[1:]
        bf = np.array(before[1:], bool)
        cpu_ms = np.array(cpu[1:]) / 1e6
        nl = np.array(nloc[1:])
        wall_over_cpu = float(ms.sum() / cpu_ms.sum()) if cpu_ms.sum() > 0 else None
        allst = stats(ms)
        rows.append(dict(method=c["method"], cfg_id=c["cfg_id"], params=c["params"], dyn=c["dyn"], gamma=c["gamma"],
                         seeds=a.seeds, **allst, cpu_mean_ms=float(cpu_ms.mean()), wall_over_cpu=wall_over_cpu,
                         n_loc_mean=float(nl.mean()), n_loc_p95=float(np.percentile(nl, 95)), first_call_ms=first_ms,
                         matches_record=checks, includes_decisions_after_first_contact=True,
                         n_decisions_after_first_contact=int((~bf).sum()),
                         before_first_contact=stats(ms[bf])))
        raw.append(dict(method=c["method"], cfg_id=c["cfg_id"], dyn=c["dyn"], gamma=c["gamma"],
                        ms=[round(float(x), 5) for x in ms], before_first_contact=[bool(x) for x in bf]))
        print(f"{c['method']:10s} {c['cfg_id']:22s} {c['dyn']:4s} g={c['gamma']:<5} n={len(ms)} "
              f"mean={ms.mean():.2f} median={np.median(ms):.2f} p95={np.percentile(ms, 95):.2f} max={ms.max():.1f} ms "
              f"over0.1s={(ms > 100).mean():.4f} after_fc={(~bf).sum()} match={checks}", flush=True)
    if a.expect_rows is not None and len(rows) != a.expect_rows:
        raise SystemExit(f"expected {a.expect_rows} rows, got {len(rows)}")
    doc = dict(script="r13_decision_timing.py", cpu_load_before=load_before, cpu_load_after=cpu_load(),
               note="single process; decision = policy.act call; KMPL/DWA include their rollouts", rows=rows)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    Path(a.out).with_suffix(".raw.json").write_text(json.dumps(dict(rows=raw)), encoding="ascii")


if __name__ == "__main__":
    main()
