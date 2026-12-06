"""Extend the VFH+ h_high (tau_high) range for the 14 cells whose confirmatory selection sits at
an end of the bank (tau_high 0.8: upper end, 7 cells; tau_high 0.1: lower end, 7 cells). Same procedure as
r10_r5_2_extension.py (APF), done once. Post hoc sensitivity; the registered labels are not redone.

New values: upper-end cells tau_high in {0.9, 1.2}; lower-end cells tau_high in {0.05, 0.02}. All other axes over the
full original range (tau_ratio 2 x margin 3 x mu 2 x turn mask 2; holonomic: mask off only), so 48 (holo 24) new
configs per cell. tau_low = tau_ratio * tau_high as in the original bank. Tuning seeds 3001..3010 with the original
records reused, evaluation seeds 5001..5030 (inside) only for cells whose selection changed.

Modes (cwd: crescent folder of code version D):
  plan -> r15/r5/r5_tune_plan.json (tuning episodes of the 14 cells, new configs only)
  select -> r15/r5/r5_select.json, r5_eval_plan.json (cells whose selected config changed)
  summarize -> r15_vfh_hhigh_extension_2026-11-21.json (+ text table)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(V))
from validation_r10 import plans, runner

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
CONF = R / "confirm"
OUT = R / "r15" / "r5"
TUNE_SEEDS = list(range(3001, 3011))
EVAL_SEEDS = list(range(5001, 5031))
UP = [("R7.5", 0.03), ("R7.5", 0.045), ("R7.5", 0.06), ("R7.5", 0.08), ("R7.5", 0.1), ("R7.5", 0.2), ("R15", 0.045)]
LOW = [("R30", 0.03), ("R30", 0.08), ("R30", 0.2), ("holo", 0.06), ("holo", 0.08), ("holo", 0.1), ("holo", 0.2)]
NEW_UP, NEW_LOW = [0.9, 1.2], [0.05, 0.02]
EXTREME = {"up": 1.2, "low": 0.02}


def plan_doc(kind):
    name = "conf_tune_vfh_holo_plan.json" if kind == "holo" else "conf_tune_vfh_turn_plan.json"
    p = json.loads((CONF / name).read_text(encoding="utf-8"))
    st = [s for s in p["stages"] if s["stage"] == "conf_tune"][0]
    return p, st["cfgs"]


def eval_cfg(dyn, gamma):
    name = "conf_eval_vfh_holo_plan.json" if dyn == "holo" else "conf_eval_vfh_turn_plan.json"
    p = json.loads((CONF / name).read_text(encoding="utf-8"))
    ids = {s["cfgs"][0]["cfg_id"] for s in p["stages"] if s["stage"] == "conf_eval" and s["dyn"] == [dyn]
           and s["gamma"] == [gamma] and s["mission_sets"] == ["inside"]}
    assert len(ids) == 1, (dyn, gamma, ids)
    return ids.pop()


def new_cfgs(kind, new_vals):
    _, orig = plan_doc(kind)
    base_th = min(c["params"]["tau_high"] for c in orig)
    combos = [c for c in orig if c["params"]["tau_high"] == base_th]
    out = []
    for v in new_vals:
        for c in combos:
            p = json.loads(json.dumps(c["params"]))
            p["tau_high"] = v
            out.append(dict(cfg_id=plans.cfg_id_from_params("vfh3d", p), params=plans._norm(p)))
    ids = {c["cfg_id"] for c in orig}
    assert not ids & {c["cfg_id"] for c in out}, "new config collides with the original bank"
    assert len(out) == (24 if kind == "holo" else 48), len(out)
    for c in orig[:20]:
        assert plans.cfg_id_from_params("vfh3d", c["params"]) == c["cfg_id"], c
    return out


def cells():
    for side, lst in (("up", UP), ("low", LOW)):
        for d, g in lst:
            yield side, d, g


def plan():
    base, _ = plan_doc("turn")
    stages = []
    for side, d, g in cells():
        kind = "holo" if d == "holo" else "turn"
        stages.append(dict(stage="conf_tune", method="vfh3d", cfgs=new_cfgs(kind, NEW_UP if side == "up" else NEW_LOW),
                           dyn=[d], gamma=[g], seeds=TUNE_SEEDS, mission_sets=["inside"]))
    doc = dict(name="r15_r5_tune", max_steps=base["max_steps"], sense_radius=base["sense_radius"], stages=stages)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r5_tune_plan.json").write_text(json.dumps(doc, indent=1), encoding="ascii")
    n = len(runner.expand_plan(doc))
    print("tune jobs", n)
    assert n == 5760, n


def select():
    old_turn = runner.load_records(CONF / "conf_tune_vfh_turn", "conf_tune")
    old_holo = runner.load_records(CONF / "conf_tune_vfh_holo", "conf_tune")
    new = runner.load_records(OUT / "r5_tune", "conf_tune")
    doc, stages = {}, []
    for side, d, g in cells():
        kind = "holo" if d == "holo" else "turn"
        _, orig = plan_doc(kind)
        nc = new_cfgs(kind, NEW_UP if side == "up" else NEW_LOW)
        bank_old = [dict(cfg_id=c["cfg_id"], bank_index=i, params=c["params"]) for i, c in enumerate(orig)]
        bank = bank_old + [dict(cfg_id=c["cfg_id"], bank_index=len(orig) + i, params=c["params"])
                           for i, c in enumerate(nc)]
        recs_old = [r for r in (old_holo if kind == "holo" else old_turn) if (r["key"]["dyn"], r["key"]["gamma"]) == (d, g)]
        recs_new = [r for r in new if (r["key"]["dyn"], r["key"]["gamma"]) == (d, g)]
        sel = runner.select_tuning(recs_old + recs_new, bank, expected_seeds=TUNE_SEEDS, expected_cells=[(d, g)])[(d, g)]
        before = runner.select_tuning(recs_old, bank_old, expected_seeds=TUNE_SEEDS, expected_cells=[(d, g)])[(d, g)]
        stored = eval_cfg(d, g)
        assert before["cfg_id"] == stored, ("re-selection with the old bank differs from the stored evaluation config",
                                            d, g, before["cfg_id"], stored)
        changed = sel["cfg_id"] != before["cfg_id"]
        row = dict(side=side, dyn=d, gamma=g, old_cfg=before["cfg_id"], old_tau_high=before["params"]["tau_high"],
                   old_reached=before["totals"]["reached"], new_cfg=sel["cfg_id"], new_tau_high=sel["params"]["tau_high"],
                   new_reached=sel["totals"]["reached"], uavs=sel["totals"]["uavs"], params=sel["params"],
                   changed=changed, at_new_extreme=(sel["params"]["tau_high"] == EXTREME[side]),
                   n_configs=sel["n_configs"], n_tied=sel["tie"]["n_tied"])
        doc[f"{d}|{g}"] = row
        print(f"{d:5s} g={g:<6} tau_high {row['old_tau_high']:g} -> {row['new_tau_high']:g} reached "
              f"{row['old_reached']} -> {row['new_reached']} / {row['uavs']} changed={changed} "
              f"at_new_extreme={row['at_new_extreme']} tied={row['n_tied']}")
        if changed:
            stages.append(dict(stage="r15_h_eval", method="vfh3d", cfgs=[dict(cfg_id=sel["cfg_id"], params=sel["params"])],
                               dyn=[d], gamma=[g], seeds=EVAL_SEEDS, mission_sets=["inside"]))
    (OUT / "r5_select.json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="ascii")
    ev = dict(name="r15_r5_eval", max_steps=700, sense_radius=30.0, stages=stages)
    (OUT / "r5_eval_plan.json").write_text(json.dumps(ev, indent=1, sort_keys=True), encoding="ascii")
    print("changed cells", len(stages), "eval jobs", len(runner.expand_plan(ev)) if stages else 0)


def episode_vecs(dirs, method, stage, d, g, cfg_id=None):
    """Per seed: reached_first_contact share and the share with sampled-rule exits counted as reached."""
    import glob
    out = {}
    for dd in dirs:
        for f in glob.glob(str(Path(dd) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k = r["key"]
            if (k["stage"] != stage or k["method"] != method or k["dyn"] != d or float(k["gamma"]) != g
                    or k["mission_set"] != "inside" or (cfg_id and k["cfg_id"] != cfg_id)):
                continue
            x = r["result"]
            exits = sum(1 for o in x["outcomes"] if o["outcome"] == "boundary_failure" and o["first_contact_step"] < 0)
            out[k["seed"]] = (x["reached_first_contact_count"] / x["n_uav"],
                              (x["reached_first_contact_count"] + exits) / x["n_uav"])
    assert sorted(out) == EVAL_SEEDS, (dirs, d, g, len(out))
    return np.array([out[s] for s in EVAL_SEEDS])


def summarize():
    sys.path.insert(0, str(V))
    import r10_confirm_judge as J
    sel = json.loads((OUT / "r5_select.json").read_text(encoding="utf-8"))
    rows = []
    for ci, (side, d, g) in enumerate(cells(), 1):
        s = sel[f"{d}|{g}"]
        vdir = CONF / ("conf_eval_vfh_holo" if d == "holo" else "conf_eval_vfh_turn")
        before = episode_vecs([vdir], "vfh3d", "conf_eval", d, g)
        after = episode_vecs([OUT / "r5_eval"], "vfh3d", "r15_h_eval", d, g, s["new_cfg"]) if s["changed"] else before
        kmpl = episode_vecs([CONF / "conf_eval_kmpl"], "kmpl", "conf_eval", d, g)[:, 0]
        dif = kmpl - after[:, 0]
        r1, r3 = (np.random.default_rng([J.RNG_SEED, 15000 + ci, 0, k]) for k in (1, 3))
        lo, hi = J.boot_ci(dif, r3)
        dup = kmpl - after[:, 1]
        r4 = np.random.default_rng([J.RNG_SEED, 15000 + ci, 0, 4])
        rows.append(dict(side=side, dyn=d, gamma=g, tau_high_before=s["old_tau_high"], tau_high_after=s["new_tau_high"],
                         changed=s["changed"], at_new_extreme=s["at_new_extreme"],
                         tune_reached_before=s["old_reached"], tune_reached_after=s["new_reached"], tune_uavs=s["uavs"],
                         eval_vfh_before=float(before[:, 0].mean()), eval_vfh_after=float(after[:, 0].mean()),
                         eval_kmpl=float(kmpl.mean()), diff_kmpl_minus_vfh_after=float(dif.mean()), diff_ci95=[lo, hi],
                         p_greater=J.perm_p(dif, True, r1),
                         vfh_upper_exits_as_reach_after=float(after[:, 1].mean()),
                         diff_kmpl_minus_vfh_upper_after=float(dup.mean()), diff_upper_ci95=list(J.boot_ci(dup, r4)),
                         diff_before=float((kmpl - before[:, 0]).mean())))
    rej = J.holm(np.array([r["p_greater"] for r in rows]))
    order = np.argsort([r["p_greater"] for r in rows])
    m = len(rows)
    adj, run = [None] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * rows[i]["p_greater"]))
        adj[i] = run
    for r, rj, a in zip(rows, rej, adj):
        r["holm14_reject_at_0.05"], r["holm14_adjusted_p"] = bool(rj), float(a)
    doc = dict(script="r15_vfh_hhigh_extension.py", n_cells=m, n_changed=sum(r["changed"] for r in rows),
               n_unchanged=sum(not r["changed"] for r in rows), n_perm=J.N_PERM, n_boot=J.N_BOOT,
               rng_seed=J.RNG_SEED, rows=rows,
               cell_30m_0p08=[r for r in rows if r["dyn"] == "R30" and r["gamma"] == 0.08][0])
    (V / "r15_vfh_hhigh_extension_2026-11-21.json").write_text(json.dumps(doc, indent=1), encoding="ascii")
    for r in rows:
        print(f"{r['dyn']:5s} {r['gamma']:<6} th {r['tau_high_before']:g}->{r['tau_high_after']:g} "
              f"tune {r['tune_reached_before']}->{r['tune_reached_after']}/{r['tune_uavs']} "
              f"eval {r['eval_vfh_before']:.3f}->{r['eval_vfh_after']:.3f} kmpl {r['eval_kmpl']:.3f} "
              f"diff {r['diff_kmpl_minus_vfh_after']:+.3f} [{r['diff_ci95'][0]:+.3f},{r['diff_ci95'][1]:+.3f}] "
              f"holm_p {r['holm14_adjusted_p']:.2g} upper_diff {r['diff_kmpl_minus_vfh_upper_after']:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "select", "summarize"])
    a = ap.parse_args()
    {"plan": plan, "select": select, "summarize": summarize}[a.mode]()
