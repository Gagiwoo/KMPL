"""Repeated decision-timing runs on an idle machine.

Original runs (run script not included; function idle_run, code version D, single process):
  light_rep1..3 KMPL, surface APF, VFH+ at R15 0.10, R15 0.20, R30 0.15, seeds 5001-5005 (not re-timed)
  heavy_rep1 python r10_decision_timing.py --plans confirm/conf_eval_dwa_s2_plan.json
                     confirm/conf_eval_kmpl_k75_plan.json --cells R15:0.10 R15:0.20 R30:0.15
                     --seeds 5001 5002 5003 5004 5005 --records confirm/conf_eval_dwa_s2 confirm/conf_eval_kmpl_k75
                     --expect-rows 6 --out confirm/d4/heavy_rep1.json
Idle check of the original runs: wait 120 s, psutil CPU percent over 5 s (int) must be <= 10, and the script's own
cpu_load_before / cpu_load_after (psutil over 3 s) must both be <= 10, else discard and retry after 600 s.

Runs here (same idle check, same environment, same cwd; harness r13_decision_timing.py = r10_decision_timing.py plus
the per-decision UAV index kept outside the timed region, so decisions before first contact can be separated):
  heavy_rep2, heavy_rep3 exactly the heavy_rep1 arguments (DWA speed sampling and K75 in the same process)
  low_rep1..3 R30 gamma 0.03 inside, seeds 5001-5005: KMPL, surface APF, VFH+ (their evaluation
                           configurations), DWA speed sampling with the 30 m weights (0.7, 0.2, 0.1) and K75
                           (r13_measure/dwa_timing/r13_lowdens_plan.json; no evaluation record for these two)

    python r13_dwa_timing_repeats.py all (machine otherwise idle; runs the five runs in order)
    python r13_dwa_timing_repeats.py combine (writes r13_dwa_timing_2026-11-21.json)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
C = R / "confirm"
CWD = R / "code_snapshot_D_20261117" / "crescent"
OUT = R / "r13_measure" / "dwa_timing"
ENV = dict(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1", GIT_DIR=str(V.parent / ".git"))
SEEDS = ["5001", "5002", "5003", "5004", "5005"]
MAX_ATTEMPTS = 6
STATS = ("n_decisions", "median_ms", "p95_ms", "p99_ms", "max_ms", "frac_over_100ms")


def args_for(name):
    h = [sys.executable, str(V / "r13_decision_timing.py")]
    if name.startswith("heavy"):
        return h + ["--plans", str(C / "conf_eval_dwa_s2_plan.json"), str(C / "conf_eval_kmpl_k75_plan.json"),
                    "--cells", "R15:0.10", "R15:0.20", "R30:0.15", "--seeds", *SEEDS,
                    "--records", str(C / "conf_eval_dwa_s2"), str(C / "conf_eval_kmpl_k75"), "--expect-rows", "6"]
    return h + ["--plans", str(C / "conf_eval_kmpl_plan.json"), str(C / "conf_eval_surface_plan.json"),
                str(C / "conf_eval_vfh_turn_plan.json"), str(OUT / "r13_lowdens_plan.json"),
                "--cells", "R30:0.03", "--seeds", *SEEDS,
                "--records", str(C / "conf_eval_kmpl"), str(C / "conf_eval_surface"), str(C / "conf_eval_vfh_turn"),
                "--expect-rows", "5"]


def log(msg):
    line = f"{msg} {time.strftime('%m-%d_%H:%M:%S')}"
    print(line, flush=True)
    with (OUT / "dwa_timing_chain.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load():
    import psutil
    return int(psutil.cpu_percent(interval=5))


def idle_run(name):
    out = OUT / f"{name}.json"
    if out.exists():
        log(f"{name} already done")
        return 0
    cmd = args_for(name) + ["--out", str(out)]
    log(f"{name} cmd: {' '.join(cmd)}")
    env = dict(os.environ, **ENV)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        time.sleep(120)
        lo = load()
        if lo > 10:
            log(f"{name} attempt {attempt} skipped: load {lo}")
            time.sleep(600)
            continue
        t0 = time.time()
        with (OUT / f"{name}.log").open("w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=str(CWD), env=env, stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
        ok = False
        if out.exists():
            d = json.loads(out.read_text())
            ok = d["cpu_load_before"] <= 10 and d["cpu_load_after"] <= 10
        if rc == 0 and ok:
            log(f"{name} ok (attempt {attempt}, gate load {lo}, {time.time() - t0:.0f} s)")
            return 0
        for p in (out, out.with_suffix(".raw.json")):
            if p.exists():
                shutil.move(str(p), str(p.with_name(p.name.replace(name, f"{name}_discarded_attempt{attempt}"))))
        log(f"{name} attempt {attempt} discarded rc={rc} idle_ok={ok}")
        time.sleep(600)
    log(f"{name} FAILED after {MAX_ATTEMPTS} attempts")
    return 1


def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name in ["heavy_rep2", "heavy_rep3", "low_rep1", "low_rep2", "low_rep3"]:
        rc |= idle_run(name)
    log(f"all done rc={rc}")
    return rc


def combine():
    runs = [("heavy_rep1", C / "d4" / "heavy_rep1.json")] + \
           [(n, OUT / f"{n}.json") for n in ("heavy_rep2", "heavy_rep3", "low_rep1", "low_rep2", "low_rep3")]
    rows = []
    for name, p in runs:
        d = json.loads(p.read_text())
        for r in d["rows"]:
            row = dict(run=name, script=d["script"], load_before=d["cpu_load_before"], load_after=d["cpu_load_after"],
                       method=r["method"], cfg_id=r["cfg_id"], dyn=r["dyn"], gamma=r["gamma"], seeds=r["seeds"],
                       **{k: r[k] for k in STATS}, mean_ms=r["mean_ms"], wall_over_cpu=r["wall_over_cpu"],
                       matches_record=r["matches_record"], includes_decisions_after_first_contact=True)
            if "before_first_contact" in r:
                row["n_decisions_after_first_contact"] = r["n_decisions_after_first_contact"]
                row["before_first_contact"] = r["before_first_contact"]
            if any(x is False for x in r["matches_record"]):
                raise SystemExit(f"record mismatch {name} {r['cfg_id']}")
            rows.append(row)
    comb = []
    for cell in sorted({(r["method"], r["dyn"], r["gamma"], r["cfg_id"]) for r in rows}):
        xs = [r for r in rows if (r["method"], r["dyn"], r["gamma"], r["cfg_id"]) == cell]
        assert len(xs) == 3 and len({r["n_decisions"] for r in xs}) == 1, (cell, len(xs))
        n = xs[0]["n_decisions"]
        c = dict(method=cell[0], cfg_id=cell[3], dyn=cell[1], gamma=cell[2], repeats=[r["run"] for r in xs],
                 n_decisions_per_repeat=n, load_before=[r["load_before"] for r in xs],
                 load_after=[r["load_after"] for r in xs])
        for k in ("median_ms", "p95_ms", "p99_ms"):
            v = [r[k] for r in xs]
            c[k] = float(np.median(v))
            c[k + "_range"] = [min(v), max(v)]
        c["max_ms"] = max(r["max_ms"] for r in xs)
        c["max_ms_per_repeat"] = [r["max_ms"] for r in xs]
        over = [int(round(r["frac_over_100ms"] * n)) for r in xs]
        c["n_over_100ms_per_repeat"] = over
        c["frac_over_100ms"] = sum(over) / (3 * n)
        c["frac_over_100ms_range"] = [min(r["frac_over_100ms"] for r in xs), max(r["frac_over_100ms"] for r in xs)]
        bf = [r["before_first_contact"] for r in xs if "before_first_contact" in r]
        if bf:
            c["before_first_contact"] = dict(repeats_available=len(bf), n_decisions=bf[0]["n_decisions"],
                                             n_after_first_contact=xs[-1]["n_decisions_after_first_contact"],
                                             **{k: [min(b[k] for b in bf), max(b[k] for b in bf)]
                                                for k in ("median_ms", "p95_ms", "p99_ms", "max_ms", "frac_over_100ms")})
        comb.append(c)
    doc = dict(script="r13_dwa_timing_repeats.py",
               harness="r10_decision_timing.py (heavy_rep1) and r13_decision_timing.py (others; same timed call)",
               seeds=[int(s) for s in SEEDS],
               note=("median/p95/p99: median over the three repeats of the per-repeat statistic, with min-max; "
                     "max: maximum over repeats; frac_over_100ms: pooled share over the three repeats. All-decision "
                     "statistics include decisions of UAVs after their first obstacle contact (until the engine "
                     "removes them); before_first_contact gives min-max over the repeats that recorded UAV indices "
                     "(not available for heavy_rep1, whose harness did not keep them)."),
               T7_rows=rows, combined=comb)
    p = V / "r13_dwa_timing_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    for r in rows:
        b = r.get("before_first_contact")
        print(r["run"], r["load_before"], r["load_after"], r["method"], r["dyn"], r["gamma"], r["n_decisions"],
              f"med={r['median_ms']:.2f} p95={r['p95_ms']:.2f} p99={r['p99_ms']:.2f} max={r['max_ms']:.1f} "
              f"over={r['frac_over_100ms']:.4f}" + (f" | bfc n={b['n_decisions']} med={b['median_ms']:.2f} "
                                                   f"p99={b['p99_ms']:.2f} max={b['max_ms']:.1f} over={b['frac_over_100ms']:.4f}"
                                                   if b else ""))
    for c in comb:
        print(json.dumps(c))
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "combine"])
    a = ap.parse_args()
    if a.cmd == "all":
        sys.exit(run_all())
    combine()


if __name__ == "__main__":
    main()
