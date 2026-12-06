"""KMPL with the margin on the clustered and chained scenes.
kmpl_clear (clearance from geometry) x inside_cluster, inside_chain x R15, R30 x gamma 0.06/0.10/0.15 x seeds 5001-5030
= 360 episodes. Reactive arms reuse the r11_shape records (no rerun).
    python r12_n1_plan.py -> <runs>/r12/r12_n1_plan.json
"""
import json
import math
from pathlib import Path

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
CLEAR = math.sqrt(9.5 ** 2 + 0.5 ** 2) - 9.5
seeds = list(range(5001, 5031))
st = [dict(stage="r12_n1", method="kmpl_clear", cfgs=[dict(cfg_id="clear_geom", params=dict(clearance=CLEAR))],
           dyn=[dy], gamma=[g], seeds=seeds, mission_sets=["inside_cluster", "inside_chain"])
      for dy in ("R15", "R30") for g in (0.06, 0.1, 0.15)]
plan = dict(name="r12_n1", max_steps=700, sense_radius=30.0, stages=st)
(R / "r12" / "r12_n1_plan.json").write_text(json.dumps(plan), encoding="ascii")
print("n1 episodes", sum(len(s["seeds"]) * len(s["mission_sets"]) for s in st), "clearance", CLEAR)
