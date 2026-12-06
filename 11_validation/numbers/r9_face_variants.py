"""Values for File S2 section 10 placeholders from stored json (no simulation).
[S2-NR a] r13_face_goals_variants_2026-11-21.json 'reach' (48 of 450 missions per cell with a goal within 4 m of a workspace face excluded)
[S2-NR b] same json 'variants' (first terminating event per rollout variant, 450 missions per cell). Run: python -I r9_face_variants.py"""
import json
from pathlib import Path
D = json.loads(Path((__import__("pathlib").Path(__file__).resolve().parents[2].as_posix() + "/11_validation/r13_face_goals_variants_2026-11-21.json")).read_text())
R = D["reach"]
print("n_total", D["n_missions_total"], "n_near_face", D["n_near_face"], "n per cell excluded", {x["kmpl"]["n"] for x in R})
dens18 = {0.03, 0.045, 0.06, 0.08, 0.10, 0.15}
cells = [x for x in R]
print("cells", len(cells))
def mx(sel):
    best = (0, None)
    for x in sel:
        for m in ("kmpl", "vfh", "surface"):
            d = abs(x[m]["excluded"] - x[m]["all"])
            if d > best[0]: best = (d, (x["dyn"], x["gamma"], m, x[m]["all"], x[m]["excluded"]))
    return best
print("max |change| all cells:", mx(cells))
c18 = [x for x in R if x["dyn"] != "holo" and x["gamma"] in dens18]
print("n cells in 18:", len(c18), "max |change| 18 cells:", mx(c18))
print("max |change| per method over 18 cells:", {m: max(abs(x[m]["excluded"] - x[m]["all"]) for x in c18) for m in ("kmpl", "vfh", "surface")})
print("18-cell gap (KMPL minus the higher of VFH+, APF) all vs excluded and per-baseline diffs")
out = []
for x in c18:
    ga = min(x["kmpl"]["all"] - x["vfh"]["all"], x["kmpl"]["all"] - x["surface"]["all"])
    ge = min(x["kmpl"]["excluded"] - x["vfh"]["excluded"], x["kmpl"]["excluded"] - x["surface"]["excluded"])
    dv_a = x["kmpl"]["all"] - x["vfh"]["all"]; dv_e = x["kmpl"]["excluded"] - x["vfh"]["excluded"]
    out.append(dict(dyn=x["dyn"], gamma=x["gamma"], vfh_diff_all=dv_a, vfh_diff_excl=dv_e, min_gap_all=ga, min_gap_excl=ge, ge010_all=ga >= 0.1 - 1e-9, ge010_excl=ge >= 0.1 - 1e-9))
    print(x["dyn"], x["gamma"], f"KMPL-VFH+ {dv_a:+.3f} -> {dv_e:+.3f}  min gap {ga:+.3f} -> {ge:+.3f}", "ge0.10:", ga >= 0.1 - 1e-9, ge >= 0.1 - 1e-9)
print("cells with min gap >=0.10 all:", [(o["dyn"], o["gamma"]) for o in out if o["ge010_all"]], " excluded:", [(o["dyn"], o["gamma"]) for o in out if o["ge010_excl"]])
print("any cell whose >=0.10 status differs:", [(o["dyn"], o["gamma"]) for o in out if o["ge010_all"] != o["ge010_excl"]])
print("\n[S2-NR b] first terminating event per variant (450 missions per cell)")
V = D["variants"]
for v in V: print(v)
Path(__file__).with_name("r9_face_variants.json").write_text(json.dumps(dict(cells18=out), indent=1), encoding="ascii")
