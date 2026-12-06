"""Post hoc count of missions in which all five 10 m/s methods make an obstacle contact within the first steps after the start.

Reads stored evaluation records only (per-UAV outcomes of inside missions, seeds 5001-5030, 15 UAVs each); no simulation, no status files.
Methods: KMPL, VFH+, surface-distance APF, center-distance APF with wall term, center-distance APF without wall term.
A mission (seed, uav) counts when for every one of the five methods 0 <= first_contact_step <= LIMIT (LIMIT = 10, 20, 30 steps = 1, 2, 3 s).
Outputs r13_start_contacts_2026-11-21.json: per cell (dyn, gamma) counts and shares, contact-free reach of KMPL, VFH+ and surface APF with and
without those missions, the share of KMPL failures that are such missions, the Hybrid A* cross table (R30, gamma 0.15 and 0.20) and the
contact-free reach of the rollout variants on those missions.
    python r13_start_contacts.py
"""
import glob
import json
import re
import statistics
from pathlib import Path

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
OUT = Path(__file__).resolve().parent / "r13_start_contacts_2026-11-21.json"
SEEDS = range(5001, 5031)
LIMITS = (10, 20, 30)
PAT = re.compile(r"__(holo|R7\.5|R15|R30)__([\d.]+)__(\d+)__inside\.json$")
FOLDERS = {"kmpl": ["conf_eval_kmpl"], "vfh": ["conf_eval_vfh_turn", "conf_eval_vfh_holo"], "surface": ["conf_eval_surface"],
           "cw": ["conf_eval_center_wall"], "legacy": ["conf_eval_legacy"], "dwa_s1": ["conf_eval_dwa_s1"], "dwa_s2": ["conf_eval_dwa_s2"],
           "k75": ["conf_eval_kmpl_k75"]}


def index(method):
    idx = {}
    for f in FOLDERS[method]:
        for p in glob.glob(str(CONF / f / "records" / "*__inside.json")):
            m = PAT.search(p)
            if m:
                idx[(m.group(1), float(m.group(2)), int(m.group(3)))] = p
    return idx


def per_uav(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))["result"]
    assert len(r["outcomes"]) == 15 and r["mission_set"] == "inside"
    return {o["uav"]: (o["first_contact_step"], o["outcome"], bool(o["reached_first_contact"])) for o in r["outcomes"]}


def main():
    idx = {m: index(m) for m in FOLDERS}
    astar = {(round(r["gamma"], 3), r["seed"], r["uav"]): r for r in json.loads((CONF / "diag_astar_R30.json").read_text(encoding="utf-8"))["rows"]}
    cells = sorted({(d, g) for (d, g, s) in idx["kmpl"]}, key=lambda k: (["holo", "R7.5", "R15", "R30"].index(k[0]), k[1]))
    out = dict(script="r13_start_contacts.py", seeds="5001-5030", limits_steps=list(LIMITS), step_s=0.1, post_hoc=True, cells=[])
    for (d, g) in cells:
        rec = {}
        for m in ("kmpl", "vfh", "surface", "cw", "legacy"):
            rec[m] = {}
            for s in SEEDS:
                rec[m][s] = per_uav(idx[m][(d, g, s)])
        extra = {}
        for m in ("dwa_s1", "dwa_s2", "k75"):
            if (d, g, 5001) in idx[m]:
                extra[m] = {s: per_uav(idx[m][(d, g, s)]) for s in SEEDS}
        keys = [(s, u) for s in SEEDS for u in range(15)]
        row = dict(dyn=d, gamma=g, n=len(keys), count={}, share={}, reach_all={}, reach_excl={})
        sets = {}
        for L in LIMITS:
            sel = [k for k in keys if all(0 <= rec[m][k[0]][k[1]][0] <= L for m in rec)]
            sets[L] = sel
            row["count"][str(L)] = len(sel)
            row["share"][str(L)] = len(sel) / len(keys)
        sel = set(sets[20])
        for m in ("kmpl", "vfh", "surface"):
            ok_all = sum(rec[m][s][u][2] for s, u in keys)
            ok_ex = sum(rec[m][s][u][2] for s, u in keys if (s, u) not in sel)
            assert all(not rec[m][s][u][2] for s, u in sel)
            row["reach_all"][m] = ok_all / len(keys)
            row["reach_excl"][m] = ok_ex / (len(keys) - len(sel))
        row["n_remaining"] = len(keys) - len(sel)
        failed = [k for k in keys if not rec["kmpl"][k[0]][k[1]][2]]
        row["kmpl_failed"] = len(failed)
        row["kmpl_failed_in_set"] = sum(1 for k in failed if k in sel)
        if extra:
            row["variants_reached_in_set"] = {m: sum(extra[m][s][u][2] for s, u in sel) for m in extra}
        if d == "R30" and abs(g - 0.15) < 1e-9 or d == "R30" and abs(g - 0.20) < 1e-9:
            gg = round(g, 3)
            cert = [(s, u) for s, u in keys if astar[(gg, s, u)]["certified"]]
            unc = [(s, u) for s, u in keys if not astar[(gg, s, u)]["certified"]]
            ex = lambda k: astar[(gg, k[0], k[1])].get("expand_pass1", 0) + astar[(gg, k[0], k[1])].get("expand_pass2", 0)
            row["astar"] = dict(certified=len(cert), uncertified=len(unc), set_certified=sum(1 for k in sel if k in set(cert)),
                                set_uncertified=sum(1 for k in sel if k in set(unc)),
                                median_expansions_uncertified=statistics.median(ex(k) for k in unc),
                                median_expansions_certified=statistics.median(ex(k) for k in cert),
                                uncertified_le10=sum(1 for k in unc if ex(k) <= 10), certified_le10=sum(1 for k in cert if ex(k) <= 10),
                                kmpl_reached_among_uncertified=sum(1 for k in unc if rec["kmpl"][k[0]][k[1]][2]),
                                subset_median_expansions=statistics.median(ex(k) for k in sel), subset_max_expansions=max(ex(k) for k in sel),
                                subset_only_start_node=sum(1 for k in sel if astar[(gg, k[0], k[1])].get("expand_pass1", 0) == 1 and astar[(gg, k[0], k[1])].get("expand_pass2", 0) == 1),
                                uncertified_search_exhausted=sum(1 for k in unc if astar[(gg, k[0], k[1])].get("expand_pass1", 0) < 60000 and astar[(gg, k[0], k[1])].get("expand_pass2", 0) < 60000),
                                median_expansions_search_exhausted=statistics.median(ex(k) for k in unc if astar[(gg, k[0], k[1])].get("expand_pass1", 0) < 60000 and astar[(gg, k[0], k[1])].get("expand_pass2", 0) < 60000))
        out["cells"].append(row)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
