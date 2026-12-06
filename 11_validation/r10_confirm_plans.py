"""Confirmatory plans (pre-specified analysis plan, File S2). Banks are copied from the development tuning plans; only seeds and
stage names change, plus the outside missions get their own tuning stage.

Seeds: tuning 3001..3010, evaluation 5001..5030.
Stages: conf_tune (inside, gamma 0.03..0.20), conf_tune_out (outside, gamma 0, 0.03, 0.10),
        conf_eval (inside, 10 densities), conf_eval_outside (outside, 3 densities),
        DWA: conf_tune_dwa (dwa s2, weight grid, 6 cells), conf_eval_dwa (s1, s2, kmpl_k75).

Modes (run from the crescent directory):
  tune --out-dir D [--vfh-wall-window-axis] -> conf_tune_<arm>_plan.json for surface, vfh_turn, vfh_holo,
                                                 legacy, center_wall
  select --arm A --tune-plan P --records R --out PLAN -> conf_eval plan (inside + outside) for that arm
  kmpl --out PLAN -> KMPL fixed eval plan (inside + outside)
  dwa_tune --out PLAN -> DWA s2 weight tuning plan
  dwa_select --tune-plan P --records R --out-dir D -> eval plans for dwa_s1, dwa_s2, kmpl_k75
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from validation_r10 import plans, runner

RUN = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
TUNE_SEEDS = list(range(3001, 3011))
EVAL_SEEDS = list(range(5001, 5031))
DENS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
TUNE_DENS = [0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
OUT_DENS = [0.0, 0.03, 0.10]
DEV_PLANS = {
    "surface": RUN / "dev_tune_surface_apf_ext_plan.json",
    "vfh_turn": RUN / "dev_tune_vfh3d_turn_arc_plan.json",
    "vfh_holo": RUN / "dev_tune_vfh3d_holo_plan.json",
    "legacy": RUN / "dev_A_plan.json",
    "center_wall": RUN / "ladder/dev_tune_center_wall_plan.json",
}
DWA_CELLS = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]
DWA_WEIGHTS = [(0.5, 0.2, 0.3), (0.5, 0.3, 0.2), (0.5, 0.4, 0.1), (0.6, 0.2, 0.2), (0.6, 0.3, 0.1),
               (0.7, 0.2, 0.1), (1.0, 0.0, 0.0)]


def dev_stage(plan):
    sts = [s for s in plan["stages"] if s["stage"] == "dev_tune"]
    assert len(sts) == 1, [s["stage"] for s in plan["stages"]]
    return sts[0]


def tune(out_dir, wall_axis):
    out_dir.mkdir(parents=True, exist_ok=True)
    for arm, src in DEV_PLANS.items():
        plan = json.loads(src.read_text(encoding="utf-8"))
        st = dev_stage(plan)
        cfgs = [dict(cfg_id=c["cfg_id"], params=c["params"], idx=c.get("idx")) for c in st["cfgs"]]
        if arm == "vfh_turn" and wall_axis:
            extra = []
            for c in st["cfgs"]:
                p = plans._norm(dict(c["params"], wall_window="pi_rmin"))
                extra.append(dict(cfg_id=plans.cfg_id_from_params("vfh3d", p), params=p, idx=c.get("idx")))
            cfgs += extra
        stages = [dict(stage="conf_tune", method=st["method"], cfgs=cfgs, dyn=st["dyn"], gamma=TUNE_DENS,
                       seeds=TUNE_SEEDS, mission_sets=["inside"]),
                  dict(stage="conf_tune_out", method=st["method"], cfgs=cfgs,
                       dyn=[d for d in st["dyn"]], gamma=OUT_DENS, seeds=TUNE_SEEDS, mission_sets=["outside"])]
        doc = dict(name=f"conf_tune_{arm}", max_steps=plan.get("max_steps", 700),
                   sense_radius=plan.get("sense_radius", 30.0), bank_meta=plan.get("bank_meta"), stages=stages)
        path = out_dir / f"conf_tune_{arm}_plan.json"
        path.write_text(json.dumps(doc, indent=1), encoding="ascii")
        n = len(cfgs) * len(st["dyn"]) * (len(TUNE_DENS) + len(OUT_DENS)) * len(TUNE_SEEDS)
        print(f"{arm:12s} configs {len(cfgs):4d} jobs {n}")


def select(arm, tune_plan, records, out):
    plan = json.loads(Path(tune_plan).read_text(encoding="utf-8"))
    cells = {}
    for stage, ms, dens in (("conf_tune", "inside", TUNE_DENS), ("conf_tune_out", "outside", OUT_DENS)):
        st = [s for s in plan["stages"] if s["stage"] == stage][0]
        configs = [dict(cfg_id=c["cfg_id"], bank_index=n, params=c["params"], idx=None)
                   for n, c in enumerate(st["cfgs"])]
        bank = dict(policy=st["method"], axes=None, configs=configs)
        recs = runner.load_records(records, stage)
        sel = runner.select_tuning(recs, bank, expected_seeds=TUNE_SEEDS,
                                   expected_cells=[(d, g) for d in st["dyn"] for g in dens])
        for (d, g), s in sel.items():
            cells[(ms, d, g)] = s
            print(f"{ms:7s} {d:5s} g={g:<6} {s['cfg_id']} tie={s['tie']['n_tied']} degenerate={s['degenerate']}")
        method, dyns = st["method"], st["dyn"]
    stages = []
    for d in dyns:
        for g in DENS:
            s = cells.get(("inside", d, g)) or cells[("inside", d, 0.03)]
            stages.append(dict(stage="conf_eval", method=method, cfgs=[dict(cfg_id=s["cfg_id"], params=s["params"])],
                               dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["inside"]))
        for g in OUT_DENS:
            s = cells[("outside", d, g)]
            stages.append(dict(stage="conf_eval_outside", method=method,
                               cfgs=[dict(cfg_id=s["cfg_id"], params=s["params"])],
                               dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["outside"]))
    doc = dict(name=Path(out).stem, max_steps=plan["max_steps"], sense_radius=plan["sense_radius"], stages=stages)
    Path(out).write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="ascii")
    print("eval jobs", sum(len(s["seeds"]) for s in stages))


def kmpl(out):
    a = plans.fixed_eval_plan("conf_eval_kmpl", "kmpl", {}, ["holo", "R7.5", "R15", "R30"], DENS, EVAL_SEEDS,
                              cfg_id="frozen", mission_sets=("inside",), stage="conf_eval")
    b = plans.fixed_eval_plan("x", "kmpl", {}, ["holo", "R7.5", "R15", "R30"], OUT_DENS, EVAL_SEEDS,
                              cfg_id="frozen", mission_sets=("outside",), stage="conf_eval_outside")
    a["stages"] += b["stages"]
    Path(out).write_text(json.dumps(a, indent=1), encoding="ascii")
    print("kmpl jobs", 4 * (len(DENS) + len(OUT_DENS)) * len(EVAL_SEEDS))


def dwa_tune(out):
    stages = []
    cfgs = []
    for w in DWA_WEIGHTS:
        p = dict(speeds=[6.0, 10.0], weights=list(w))
        cfgs.append(dict(cfg_id=plans.cfg_id_from_params("dwa", p), params=p))
    for d, g in DWA_CELLS:
        stages.append(dict(stage="conf_tune_dwa", method="dwa", cfgs=cfgs, dyn=[d], gamma=[g], seeds=TUNE_SEEDS,
                           mission_sets=["inside"]))
    doc = dict(name="conf_tune_dwa", max_steps=700, sense_radius=30.0, stages=stages)
    Path(out).write_text(json.dumps(doc, indent=1), encoding="ascii")
    print("dwa tune jobs", len(cfgs) * len(DWA_CELLS) * len(TUNE_SEEDS))


def dwa_select(tune_plan, records, out_dir):
    plan = json.loads(Path(tune_plan).read_text(encoding="utf-8"))
    cfgs = plan["stages"][0]["cfgs"]
    configs = [dict(cfg_id=c["cfg_id"], bank_index=n, params=c["params"], idx=None) for n, c in enumerate(cfgs)]
    bank = dict(policy="dwa", axes=None, configs=configs)
    recs = runner.load_records(records, "conf_tune_dwa")
    sel = runner.select_tuning(recs, bank, expected_seeds=TUNE_SEEDS, expected_cells=DWA_CELLS)
    keep = [c for c in configs if c["params"]["weights"] != [1.0, 0.0, 0.0]]
    bank_wo = dict(policy="dwa", axes=None, configs=keep)
    keep_ids = {c["cfg_id"] for c in keep}
    recs_wo = [r for r in recs if r["key"]["cfg_id"] in keep_ids]
    sel_wo = runner.select_tuning(recs_wo, bank_wo, expected_seeds=TUNE_SEEDS, expected_cells=DWA_CELLS)
    out_dir = Path(out_dir)
    docs = {"dwa_s2": [], "dwa_s1": [], "kmpl_k75": []}
    for d, g in DWA_CELLS:
        s = sel[(d, g)]
        w = s["params"]["weights"]
        print(f"{d} g={g} weights={w}")
        p2 = dict(speeds=[6.0, 10.0], weights=w)
        w1 = w if w != [1.0, 0.0, 0.0] else sel_wo[(d, g)]["params"]["weights"]
        p1 = dict(speeds=[10.0], weights=w1)
        print(f"   s1 weights={w1}")
        docs["dwa_s2"].append(dict(stage="conf_eval_dwa", method="dwa",
                                   cfgs=[dict(cfg_id=plans.cfg_id_from_params("dwa", p2), params=p2)],
                                   dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["inside"]))
        docs["dwa_s1"].append(dict(stage="conf_eval_dwa", method="dwa",
                                   cfgs=[dict(cfg_id=plans.cfg_id_from_params("dwa", p1), params=p1)],
                                   dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["inside"]))
        docs["kmpl_k75"].append(dict(stage="conf_eval_dwa", method="kmpl_k75", cfgs=[dict(cfg_id="frozen_k75", params={})],
                                     dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["inside"]))
    for name, stages in docs.items():
        doc = dict(name=f"conf_eval_{name}", max_steps=700, sense_radius=30.0, stages=stages)
        (out_dir / f"conf_eval_{name}_plan.json").write_text(json.dumps(doc, indent=1), encoding="ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "select", "kmpl", "dwa_tune", "dwa_select"])
    ap.add_argument("--out-dir")
    ap.add_argument("--out")
    ap.add_argument("--arm")
    ap.add_argument("--tune-plan")
    ap.add_argument("--records")
    ap.add_argument("--vfh-wall-window-axis", action="store_true")
    a = ap.parse_args()
    if a.mode == "tune":
        tune(Path(a.out_dir), a.vfh_wall_window_axis)
    elif a.mode == "select":
        select(a.arm, a.tune_plan, a.records, a.out)
    elif a.mode == "kmpl":
        kmpl(a.out)
    elif a.mode == "dwa_tune":
        dwa_tune(a.out)
    else:
        dwa_select(a.tune_plan, a.records, a.out_dir)


if __name__ == "__main__":
    main()
