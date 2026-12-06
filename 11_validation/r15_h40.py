"""KMPL with prediction horizon H=30 and 40 m sensing (code version F, kmpl_h option).

Plan = r11_h_plan.json cells (R15 and R30, gamma 0.10 and 0.15, inside, seeds 5001..5030) with plan-level
sense_radius 40.0. The KMPL planner has its own distance filter (params r_sense, default 30.0), so r_sense=40.0 is set
in the params as well; otherwise the planner would drop obstacles at 30-40 m and the run would not use 40 m sensing.
Control (30 episodes): kmpl (H=20) with 40 m sensing at R30, gamma 0.15; a 20-step rollout cannot use an obstacle
farther than 29.5 m, so every UAV outcome must equal the stored H=20 evaluation record (confirm/conf_eval_kmpl).

Modes: plan | first (check the first records) | control (UAV-by-UAV comparison, exit 1 on any difference) | summarize
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
OUT = R / "r15" / "r6"
SEEDS = list(range(5001, 5031))
CELLS = [("R15", 0.1), ("R15", 0.15), ("R30", 0.1), ("R30", 0.15)]
KEYS = ("outcome", "reached", "reached_first_contact", "obstacle_contacts", "first_contact_step", "terminal_step",
        "final_distance_to_goal", "path_length", "final_position", "final_velocity")


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.loads((R / "r11" / "r11_h_plan.json").read_text(encoding="utf-8"))
    assert base["sense_radius"] == 30.0 and base["max_steps"] == 700
    st_h = dict(stage="r15_h30_s40", method="kmpl_h", cfgs=[dict(cfg_id="H30S40", params=dict(horizon=30, r_sense=40.0))],
                dyn=["R15", "R30"], gamma=[0.1, 0.15], seeds=SEEDS, mission_sets=["inside"])
    st_c = dict(stage="r15_h20_s40_control", method="kmpl", cfgs=[dict(cfg_id="H20S40", params=dict(r_sense=40.0))],
                dyn=["R30"], gamma=[0.15], seeds=SEEDS, mission_sets=["inside"])
    for name, sts in (("r6_control_plan.json", [st_c]), ("r6_h30_plan.json", [st_h])):
        doc = dict(name=name[:-5], max_steps=700, sense_radius=40.0, stages=sts)
        (OUT / name).write_text(json.dumps(doc, indent=1), encoding="ascii")
    print("plans written")


def recs(d, stage=None, method=None):
    out = []
    for f in sorted(glob.glob(str(Path(d) / "records" / "*.json"))):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        if (stage is None or r["key"]["stage"] == stage) and (method is None or r["key"]["method"] == method):
            out.append(r)
    return out


def first(d):
    rs = recs(d)
    assert rs, f"no records in {d}"
    r = rs[0]
    k = r["key"]
    print("first record:", k["method"], k["dyn"], k["gamma"], "sense_radius", r["sense_radius"], "params", r["params"],
          "result.sense_radius", r["result"]["sense_radius"], "policy", r["result"]["policy"])
    assert r["sense_radius"] == 40.0 and r["result"]["sense_radius"] == 40.0, "sense_radius is not 40.0"
    assert r["params"].get("r_sense") == 40.0
    if k["method"] == "kmpl_h":
        assert r["params"]["horizon"] == 30
    print("first-record environment check passed")


def control():
    new = {r["key"]["seed"]: r for r in recs(OUT / "r6_control", "r15_h20_s40_control")}
    old = {r["key"]["seed"]: r for r in recs(R / "confirm" / "conf_eval_kmpl", "conf_eval")
           if r["key"]["dyn"] == "R30" and float(r["key"]["gamma"]) == 0.15 and r["key"]["mission_set"] == "inside"}
    assert sorted(new) == SEEDS and sorted(old) == SEEDS, (len(new), len(old))
    diff = 0
    for s in SEEDS:
        for a, b in zip(old[s]["result"]["outcomes"], new[s]["result"]["outcomes"]):
            if any(a[k] != b[k] for k in KEYS):
                diff += 1
    doc = dict(control="KMPL H=20, 40 m sensing vs stored H=20 (30 m), R30 gamma 0.15 inside seeds 5001-5030",
               episodes=30, uavs=450, differing_uavs=diff)
    (V / "r15_h40_control_2026-11-21.json").write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(doc)
    sys.exit(0 if diff == 0 else 1)


def vec(rs, d, g):
    x = {r["key"]["seed"]: r["result"]["reached_first_contact_count"] / r["result"]["n_uav"] for r in rs
         if r["key"]["dyn"] == d and float(r["key"]["gamma"]) == g and r["key"]["mission_set"] == "inside"}
    assert sorted(x) == SEEDS, (d, g, len(x))
    return np.array([x[s] for s in SEEDS])


def summarize():
    sys.path.insert(0, str(V))
    import r10_confirm_judge as J
    h20 = recs(R / "confirm" / "conf_eval_kmpl", "conf_eval")
    h30_30m = recs(R / "r11" / "r11_h", "r11_h")
    h30_30m = [r for r in h30_30m if r["params"].get("horizon") == 30]
    h30_40m = recs(OUT / "r6_h30", "r15_h30_s40")
    rows = []
    for ci, (d, g) in enumerate(CELLS, 1):
        a, b, c = vec(h20, d, g), vec(h30_30m, d, g), vec(h30_40m, d, g)
        dif = c - a
        lo, hi = J.boot_ci(dif, np.random.default_rng([J.RNG_SEED, 16000 + ci, 0, 3]))
        rows.append(dict(dyn=d, gamma=g, h20=float(a.mean()), h30_30m=float(b.mean()), h30_40m=float(c.mean()),
                         diff_h30_40m_minus_h20=float(dif.mean()), ci95=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0)))
        print(f"{d} {g}: H20 {a.mean():.3f}  H30(30m) {b.mean():.3f}  H30(40m) {c.mean():.3f}  "
              f"diff {dif.mean():+.3f} [{lo:+.3f},{hi:+.3f}] excludes_zero={rows[-1]['excludes_zero']}")
    (V / "r15_h40_2026-11-21.json").write_text(json.dumps(dict(script="r15_h40.py", n_boot=J.N_BOOT, rows=rows), indent=1),
                                              encoding="ascii")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "first", "control", "summarize"])
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    if a.mode == "plan":
        plan()
    elif a.mode == "first":
        first(a.dir)
    elif a.mode == "control":
        control()
    else:
        summarize()
