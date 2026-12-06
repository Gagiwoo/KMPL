"""Strong-cluster layout run plans (post hoc; scope fixed before any geometry or result).
  r14_cluster KMPL (fixed settings), VFH+ and surface-distance APF x R15, R30 x gamma 0.06/0.10/0.15 x seeds 5001-5030 on
               mission set inside_cluster_strong = 540 episodes. Each stage is the r11_shape stage of the same
               (method, dyn, gamma) with only stage name and mission set changed, so the reactive configs are the
               ones selected for the uniform layout in that cell (no retuning); this is also cross-checked against
               the confirmatory eval plans.
  r14_clear KMPL-clear (clearance sqrt(9.5^2 + 0.5^2) - 9.5 m, as r11_clear / N1) on the same cells = 180 episodes.
    python r14_plans.py -> <runs>/r14/r14_{cluster,clear}_plan.json
"""
import json
import math
from pathlib import Path

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
C = R / "confirm"
MS = "inside_cluster_strong"
CLEAR = math.sqrt(9.5 ** 2 + 0.5 ** 2) - 9.5
SEEDS = list(range(5001, 5031))
CELLS = [(dy, g) for dy in ("R15", "R30") for g in (0.06, 0.1, 0.15)]


def pick(plan, dyn, g):
    """The single registered cfg used for (dyn, gamma, inside) in a confirmatory eval plan (as r12_freeze_plans)."""
    hits = []
    for s in plan["stages"]:
        if dyn in s["dyn"] and any(abs(float(x) - g) < 1e-9 for x in s["gamma"]) and "inside" in s["mission_sets"]:
            hits.append((s["method"], s["cfgs"]))
    assert len(hits) == 1 and len(hits[0][1]) == 1, (plan["name"], dyn, g, hits)
    return hits[0][0], hits[0][1][0]


def main():
    assert abs(CLEAR - 0.013148795) < 1e-9, CLEAR
    shape = json.loads((R / "r11/r11_shape_plan.json").read_text())
    conf = {m: json.loads((C / f"{n}_plan.json").read_text())
            for m, n in (("kmpl", "conf_eval_kmpl"), ("vfh3d", "conf_eval_vfh_turn"), ("surface_apf", "conf_eval_surface"))}
    st, seen = [], set()
    for s in shape["stages"]:
        assert len(s["dyn"]) == 1 and len(s["gamma"]) == 1 and len(s["cfgs"]) == 1
        key = (s["method"], s["dyn"][0], float(s["gamma"][0]))
        assert key not in seen and (key[1], key[2]) in CELLS and s["seeds"] == SEEDS
        seen.add(key)
        m, c = pick(conf[s["method"]], key[1], key[2])
        assert m == s["method"] and c == s["cfgs"][0], (key, c, s["cfgs"][0])
        st.append(dict(stage="r14_cs", method=s["method"], cfgs=s["cfgs"], dyn=s["dyn"], gamma=s["gamma"],
                       seeds=SEEDS, mission_sets=[MS]))
    assert len(seen) == 18
    plan = dict(name="r14_cluster", max_steps=shape["max_steps"], sense_radius=shape["sense_radius"], stages=st)
    assert plan["max_steps"] == 700 and plan["sense_radius"] == 30.0
    clr = [dict(stage="r14_clear", method="kmpl_clear", cfgs=[dict(cfg_id="clear_geom", params=dict(clearance=CLEAR))],
                dyn=[dy], gamma=[g], seeds=SEEDS, mission_sets=[MS]) for dy, g in CELLS]
    n1 = json.loads((R / "r12/r12_n1_plan.json").read_text())
    assert all(a["cfgs"] == b["cfgs"] and a["method"] == b["method"] and a["dyn"] == b["dyn"] and a["gamma"] == b["gamma"]
               for a, b in zip(clr, n1["stages"])) and len(n1["stages"]) == len(clr)
    plan2 = dict(name="r14_clear", max_steps=700, sense_radius=30.0, stages=clr)
    out = R / "r14"
    out.mkdir(exist_ok=True)
    (out / "r14_cluster_plan.json").write_text(json.dumps(plan), encoding="ascii")
    (out / "r14_clear_plan.json").write_text(json.dumps(plan2), encoding="ascii")
    n_a = sum(len(s["seeds"]) * len(s["mission_sets"]) for s in st)
    n_b = sum(len(s["seeds"]) * len(s["mission_sets"]) for s in clr)
    assert (n_a, n_b) == (540, 180)
    print("r14_cluster episodes", n_a, "r14_clear episodes", n_b, "clearance", CLEAR)
    for s in st + clr:
        print(s["stage"], s["method"], s["dyn"], s["gamma"], s["cfgs"][0]["cfg_id"])


if __name__ == "__main__":
    main()
