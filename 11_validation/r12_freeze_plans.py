"""Run plans X1 and M1 (scope fixed before any r12 result).
  X1 fresh seeds 6001-6030 (not used in any other run), R30 x gamma 0.06/0.08/0.10/0.15, inside:
      KMPL, KMPL-clear, VFH+ and surface APF with the configs selected in the confirmatory run.
  M1 same-condition DWA family: registered DWA s1, DWA s2 and KMPL-K75 configs with the same geometric rollout
      clearance as KMPL-clear, 6 cells x seeds 5001-5030, inside.
    python r12_freeze_plans.py -> <runs>/r12/r12_{x1,m1}_plan.json
"""
import json
import math
from pathlib import Path

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
C = R / "confirm"
CLEAR = math.sqrt(9.5 ** 2 + 0.5 ** 2) - 9.5
X1_SEEDS = list(range(6001, 6031))
X1_G = [0.06, 0.08, 0.1, 0.15]


def load(name):
    return json.loads((C / f"{name}_plan.json").read_text())


def pick(plan, dyn, g):
    """The single registered cfg used for (dyn, gamma, inside) in a confirmatory eval plan."""
    hits = []
    for s in plan["stages"]:
        if dyn in s["dyn"] and any(abs(float(x) - g) < 1e-9 for x in s["gamma"]) and "inside" in s["mission_sets"]:
            hits.append((s["method"], s["cfgs"]))
    assert len(hits) == 1 and len(hits[0][1]) == 1, (plan["name"], dyn, g, hits)
    return hits[0][0], hits[0][1][0]


def stage(name, method, cfg, dyn, g, seeds):
    return dict(stage=name, method=method, cfgs=[cfg], dyn=[dyn], gamma=[g], seeds=seeds, mission_sets=["inside"])


def main():
    out = R / "r12"
    out.mkdir(exist_ok=True)
    km, vf, sa = load("conf_eval_kmpl"), load("conf_eval_vfh_turn"), load("conf_eval_surface")
    st = []
    for g in X1_G:
        m, c = pick(km, "R30", g)
        assert m == "kmpl"
        st.append(stage("r12_x1", "kmpl", c, "R30", g, X1_SEEDS))
        st.append(stage("r12_x1", "kmpl_clear", dict(cfg_id="clear_geom", params=dict(clearance=CLEAR)), "R30", g, X1_SEEDS))
        for p in (vf, sa):
            m, c = pick(p, "R30", g)
            st.append(stage("r12_x1", m, c, "R30", g, X1_SEEDS))
    x1 = dict(name="r12_x1", max_steps=700, sense_radius=30.0, stages=st)
    (out / "r12_x1_plan.json").write_text(json.dumps(x1), encoding="ascii")
    st = []
    seeds = list(range(5001, 5031))
    cells = [("R15", 0.06), ("R15", 0.1), ("R15", 0.15), ("R15", 0.2), ("R30", 0.1), ("R30", 0.15)]
    for name, newm in (("conf_eval_dwa_s1", "dwa_clear"), ("conf_eval_dwa_s2", "dwa_clear"), ("conf_eval_kmpl_k75", "kmpl_k75_clear")):
        p = load(name)
        for dy, g in cells:
            m, c = pick(p, dy, g)
            assert m in ("dwa", "kmpl_k75"), m
            c2 = dict(cfg_id=c["cfg_id"] + "-clear", params=dict(c["params"], clearance=CLEAR))
            st.append(stage("r12_m1_" + name.split("_")[-1], newm, c2, dy, g, seeds))
    m1 = dict(name="r12_m1", max_steps=700, sense_radius=30.0, stages=st)
    (out / "r12_m1_plan.json").write_text(json.dumps(m1), encoding="ascii")
    n1 = sum(len(s["seeds"]) for s in x1["stages"])
    n2 = sum(len(s["seeds"]) for s in m1["stages"])
    print("x1 episodes", n1, "m1 episodes", n2, "clearance", CLEAR)
    for s in x1["stages"] + m1["stages"]:
        print(s["stage"], s["method"], s["dyn"], s["gamma"], s["cfgs"][0]["cfg_id"], s["cfgs"][0]["params"])


if __name__ == "__main__":
    main()
