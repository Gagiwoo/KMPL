"""Equal-margin comparison (runs/r16): build runner plans (writes plan JSON only, runs nothing).

Each method keeps the evaluation parameters of its stored confirmatory cell (read from the confirm plans,
no retuning), max_steps 700, sense radius 30 m, seeds 5001-5030. Only the obstacle radius the method sees
changes by delta (r16_equal_margin_policy.MarginView for VFH+ and surface APF; kmpl_clear for KMPL).

    python r16_equal_margin_plan.py --out-dir DIR [--delta 0.013148795220223164] [--count-only]

Output plans (stage names; records go to <runs>/r16/<name>): r16a_in (vfh3d+surface_apf with delta, inside, 1200 ep),
r16a_out (kmpl_clear + vfh3d + surface_apf, outside, 720 ep), r16b_x1 (vfh3d+surface_apf, R30, seeds 6001-6030,
gamma.06.08.10.15, 240 ep, params from r12_x1_plan.json), r16c_kmplH (kmpl_clear inside, evaluation seeds, code version H, 600 ep).
Run each with: cd <code version H>/crescent; PYTHONPATH=<this folder> python -m validation_r10.runner --plan PLAN --out OUT --workers 8.
gamma 0 (no obstacles) is not planned: with zero obstacles every method is identical by construction.
"""
import argparse
import json
from pathlib import Path

RUNS = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
CONF = RUNS / "confirm"
DYNS = ["holo", "R7.5", "R15", "R30"]
GAMMAS_INSIDE = [0.06, 0.08, 0.1, 0.15, 0.2]
GAMMAS_OUTSIDE = [0.03, 0.1]
SEEDS = list(range(5001, 5031))
DELTA_GEOM = 0.013148795220223164
CONF_PLANS = {
    "surface_apf": ["conf_eval_surface_plan.json"],
    "vfh3d": ["conf_eval_vfh_turn_plan.json", "conf_eval_vfh_holo_plan.json"],
}


def stored_cfgs(method):
    """{(stage, dyn, gamma): (cfg_id, params)} read from the stored confirmatory plans."""
    out = {}
    for fn in CONF_PLANS[method]:
        for st in json.loads((CONF / fn).read_text(encoding="utf-8"))["stages"]:
            assert len(st["cfgs"]) == 1 and len(st["dyn"]) == 1 and len(st["gamma"]) == 1
            out[(st["stage"], st["dyn"][0], float(st["gamma"][0]))] = (st["cfgs"][0]["cfg_id"], st["cfgs"][0]["params"])
    return out


def margin_stage(stage, method, cfg_id, params, dyn, gamma, mission_set, delta):
    return dict(stage=stage, method="r16_equal_margin_policy:MarginView",
                cfgs=[dict(cfg_id=f"{cfg_id}_d{delta:.6f}",
                           params=dict(inner_method=method, inner_params=params, dyn=dyn, delta=delta))],
                dyn=[dyn], gamma=[gamma], seeds=SEEDS, mission_sets=[mission_set])


def kmpl_clear_stage(stage, dyn, gamma, mission_set, delta):
    return dict(stage=stage, method="kmpl_clear", cfgs=[dict(cfg_id="clear_geom", params=dict(clearance=delta))],
                dyn=[dyn], gamma=[gamma], seeds=SEEDS, mission_sets=[mission_set])


def build(delta):
    cfgs = {m: stored_cfgs(m) for m in CONF_PLANS}
    inside, outside = [], []
    for method in ("vfh3d", "surface_apf"):
        for dyn in DYNS:
            for g in GAMMAS_INSIDE:
                cid, prm = cfgs[method][("conf_eval", dyn, g)]
                inside.append(margin_stage("r16a_in", method, cid, prm, dyn, g, "inside", delta))
            for g in GAMMAS_OUTSIDE:
                cid, prm = cfgs[method][("conf_eval_outside", dyn, g)]
                outside.append(margin_stage("r16a_out", method, cid, prm, dyn, g, "outside", delta))
    for dyn in DYNS:
        for g in GAMMAS_OUTSIDE:
            outside.append(kmpl_clear_stage("r16a_out", dyn, g, "outside", delta))
    base = dict(max_steps=700, sense_radius=30.0)
    x1 = json.loads((RUNS / "r12" / "r12_x1_plan.json").read_text(encoding="utf-8"))
    x1_stages = []
    for st in x1["stages"]:
        if st["method"] in ("vfh3d", "surface_apf"):
            assert len(st["cfgs"]) == 1 and st["dyn"] == ["R30"] and st["mission_sets"] == ["inside"]
            x1_stages.append(margin_stage("r16b_x1", st["method"], st["cfgs"][0]["cfg_id"], st["cfgs"][0]["params"],
                                          "R30", float(st["gamma"][0]), "inside", delta))
            x1_stages[-1]["seeds"] = list(range(6001, 6031))
    kmplh = [kmpl_clear_stage("r16c_kmplH", dyn, g, "inside", delta) for dyn in DYNS for g in GAMMAS_INSIDE]
    plans = dict(r16a_in=inside, r16a_out=outside, r16b_x1=x1_stages, r16c_kmplH=kmplh)
    return {n: dict(name=n, stages=s, **base) for n, s in plans.items()}


def count(plan):
    return sum(len(s["cfgs"]) * len(s["dyn"]) * len(s["gamma"]) * len(s["seeds"]) * len(s["mission_sets"])
               for s in plan["stages"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--delta", type=float, default=DELTA_GEOM)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    plans = build(a.delta)
    print({n: count(p) for n, p in plans.items()})
    if a.count_only:
        return
    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    for n, p in plans.items():
        (d / f"{n}_plan.json").write_text(json.dumps(p, indent=1, ensure_ascii=True), encoding="ascii")


if __name__ == "__main__":
    main()
