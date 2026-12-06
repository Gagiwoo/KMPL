"""Extend the SurfaceAPF bank in the edge directions for the 8 inside cells whose confirmatory
selection sits at an open-axis edge, re-select over the enlarged bank, and re-evaluate on the evaluation
seeds. Post-hoc sensitivity (the registered verdict is not redone).

Edge rule as fixed before the evaluation runs: open axes are eta (both ends), kappa (upper)
and k_wall (upper); rho0 = 20.5 is the sensing cap and is not an edge. Confirmatory selections at an edge:
  kappa upper (64): R30 0.08, R30 0.10, holo 0.03
  k_wall upper (512): R7.5 0.03, R7.5 0.045, R7.5 0.08, holo 0.045, holo 0.06
Extension (same pattern as the 32-config extension of the development bank: rho0 = 20.5, eta in {8, 64, 512, 4096}):
  kappa cells: kappa in {256, 1024} (two more steps of the x4 ladder) x k_wall {0, 8, 64, 512} -> 32 cfgs
  k_wall cells: k_wall in {4096, 32768} (two more steps of the x8 ladder) x kappa {0, 1, 4, 16, 64} -> 40 cfgs
Tuning seeds 3001..3010 (as confirmatory), evaluation seeds 5001..5030, inside missions.
Selection: validation_r10.runner.select_tuning over the original 212 configs (records reused from the
confirmatory tuning, same seeds, same code) plus the new configs; bank order = original order, then new.

Modes (run from the crescent directory of code version D):
  plan --out-dir D -> r5_2_tune_plan.json
  select --out-dir D -> r5_2_select.json, r5_2_eval_plan.json (all 8 cells, chosen config)
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from validation_r10 import plans, runner

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
TUNE_SEEDS = list(range(3001, 3011))
EVAL_SEEDS = list(range(5001, 5031))
GROUPS = {
    "kappa": dict(cells=[("R30", 0.08), ("R30", 0.1), ("holo", 0.03)], axis="kappa", new=[256.0, 1024.0],
                  other="k_wall", other_vals=[0.0, 8.0, 64.0, 512.0], old_max=64.0),
    "k_wall": dict(cells=[("R7.5", 0.03), ("R7.5", 0.045), ("R7.5", 0.08), ("holo", 0.045), ("holo", 0.06)],
                   axis="k_wall", new=[4096.0, 32768.0], other="kappa", other_vals=[0.0, 1.0, 4.0, 16.0, 64.0],
                   old_max=512.0),
}
ETAS = [8.0, 64.0, 512.0, 4096.0]


def orig_cfgs():
    plan = json.loads((CONF / "conf_tune_surface_plan.json").read_text(encoding="utf-8"))
    st = [s for s in plan["stages"] if s["stage"] == "conf_tune"][0]
    return plan, st["cfgs"]


def new_cfgs(g):
    out = []
    for eta in ETAS:
        for v in g["new"]:
            for o in g["other_vals"]:
                p = dict(eta=eta, rho0=20.5, rho_wall=20.0)
                p[g["axis"]], p[g["other"]] = v, o
                p["k_rot"] = float(p["kappa"]) * float(eta)
                p = plans._norm(p)
                out.append(dict(cfg_id=plans.cfg_id_from_params("surface_apf", p), params=p))
    return out


def plan(out_dir):
    base, orig = orig_cfgs()
    ids = {c["cfg_id"] for c in orig}
    stages = []
    for name, g in GROUPS.items():
        cf = new_cfgs(g)
        assert not ids & {c["cfg_id"] for c in cf}, "new config collides with the original bank"
        for d, gam in g["cells"]:
            stages.append(dict(stage="conf_tune", method="surface_apf", cfgs=cf, dyn=[d], gamma=[gam],
                               seeds=TUNE_SEEDS, mission_sets=["inside"]))
    doc = dict(name="r5_2_tune", max_steps=base["max_steps"], sense_radius=base["sense_radius"], stages=stages)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r5_2_tune_plan.json").write_text(json.dumps(doc, indent=1), encoding="ascii")
    print("tune jobs", len(runner.expand_plan(doc)))


def select(out_dir):
    _, orig = orig_cfgs()
    old = runner.load_records(CONF / "conf_tune_surface", "conf_tune")
    new = runner.load_records(out_dir / "r5_2_tune", "conf_tune")
    doc, stages = {}, []
    for name, g in GROUPS.items():
        cells = set(g["cells"])
        cf = new_cfgs(g)
        bank = [dict(cfg_id=c["cfg_id"], bank_index=i, params=c["params"]) for i, c in enumerate(orig + cf)]
        recs = [r for r in old + new if (r["key"]["dyn"], r["key"]["gamma"]) in cells]
        sel = runner.select_tuning(recs, bank, expected_seeds=TUNE_SEEDS, expected_cells=sorted(cells))
        before = runner.select_tuning([r for r in old if (r["key"]["dyn"], r["key"]["gamma"]) in cells],
                                      bank[:len(orig)], expected_seeds=TUNE_SEEDS, expected_cells=sorted(cells))
        top = max(g["new"])
        for (d, gam), s in sorted(sel.items()):
            v = s["params"][g["axis"]]
            row = dict(group=name, axis=g["axis"], old_cfg=before[(d, gam)]["cfg_id"],
                       old_value=before[(d, gam)]["params"][g["axis"]],
                       old_reached=before[(d, gam)]["totals"]["reached"], new_cfg=s["cfg_id"], new_value=v,
                       new_reached=s["totals"]["reached"], uavs=s["totals"]["uavs"], params=s["params"],
                       changed=s["cfg_id"] != before[(d, gam)]["cfg_id"], at_new_edge=(v == top),
                       n_configs=s["n_configs"], n_tied=s["tie"]["n_tied"])
            doc[f"{d}|{gam}"] = row
            print(f"{d:5s} g={gam:<6} {g['axis']:6s} {row['old_value']:>8g} -> {v:<8g} "
                  f"reached {row['old_reached']} -> {row['new_reached']} / {row['uavs']} "
                  f"changed={row['changed']} at_new_edge={row['at_new_edge']} tied={row['n_tied']}")
            stages.append(dict(stage="r5_2_eval", method="surface_apf",
                               cfgs=[dict(cfg_id=s["cfg_id"], params=s["params"])], dyn=[d], gamma=[gam],
                               seeds=EVAL_SEEDS, mission_sets=["inside"]))
    (out_dir / "r5_2_select.json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="ascii")
    ev = dict(name="r5_2_eval", max_steps=700, sense_radius=30.0, stages=stages)
    (out_dir / "r5_2_eval_plan.json").write_text(json.dumps(ev, indent=1, sort_keys=True), encoding="ascii")
    print("eval jobs", len(runner.expand_plan(ev)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "select"])
    ap.add_argument("--out-dir", type=Path, default=CONF / "r5_2")
    a = ap.parse_args()
    plan(a.out_dir) if a.mode == "plan" else select(a.out_dir)
