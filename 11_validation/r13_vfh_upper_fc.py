"""VFH+ upper bound (boundary exits counted as reaches) under first-contact termination.

r10_confirm_ub.py, r11_clear_judge.py and r12_summary.py (x1) added boundary_failure_count / n_uav, which also
counts UAVs that exited the workspace AFTER an obstacle contact (the engine keeps a UAV until its fourth
contact step). Under first-contact termination such a mission ended at the contact. Corrected exits:
  sampled rule outcome == boundary_failure and first_contact_step < 0 (from the records)
  segment rule additionally no segment contact before the exit (r10_contact_check.py segment test over every
                executed step of the UAV; the exit step itself is skipped as in that script, because the
                engine does not test contacts for a UAV that has just left the workspace) (replay needed)
Upper bound = first-contact reach of the same rule + corrected exits / n_uav.
Everything else (KMPL side, tests, rng keys, Holm families, labels) is exactly as in the three original scripts;
each original family is first recomputed with the "old" upper bound and must reproduce the stored JSON.

    python r13_vfh_upper_fc.py replay --records DIR --stage-prefix P --gammas... --seeds... --out JSONL
        [--workers 8] (cwd: crescent directory of the code version that wrote DIR: D for confirm/, H for r12/r12_x1)
    python r13_vfh_upper_fc.py summarize (writes r13_vfh_upper_fc_2026-11-21.json)
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
V = Path(__file__).resolve().parent
sys.path.insert(0, str(V))
RUNS = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
C = RUNS / "confirm"
OUT = RUNS / "r13_measure"
TMP = OUT / "tmp_vfh"
REP_CONF = OUT / "vfh_seg_conf_eval.jsonl"
REP_X1 = OUT / "vfh_seg_r12_x1.jsonl"


def job(path):
    from validation_r8.engine import original
    from validation_r10.engine import episode_r10
    from validation_r10.runner import make_policy
    from validation_r10.scenes import make_scene_r10
    from r10_contact_check import seg_point_dist
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    k = rec["key"]
    scene = make_scene_r10(k["gamma"], k["seed"], k["mission_set"])
    pol = make_policy(k["method"], rec["params"], k["dyn"])
    TMP.mkdir(parents=True, exist_ok=True)
    tpath = TMP / (Path(path).stem + f".{os.getpid()}.jsonl")
    if tpath.exists():
        tpath.unlink()
    try:
        res = episode_r10(scene, k["dyn"], pol, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"],
                          trace_path=tpath)
        rows = [json.loads(x) for x in tpath.read_text(encoding="utf-8").splitlines()]
    finally:
        if tpath.exists():
            tpath.unlink()
    new = json.loads(json.dumps(res, sort_keys=True, allow_nan=False))
    diff = sorted(f for f in set(rec["result"]) | set(new) if f != "elapsed_seconds" and rec["result"].get(f) != new.get(f))
    init = rows[0]
    obstacles = np.asarray(init["obstacles"], float).reshape(-1, 3)
    rsum = np.asarray(init["radii"], float) + original.R_DR
    n = len(init["pos"])
    seg = np.zeros(n, dtype=bool)
    prev = init
    for row in rows[1:]:
        p0, p1 = np.asarray(prev["pos"], float), np.asarray(row["pos"], float)
        active = np.asarray(row["active"], bool)
        for i in np.flatnonzero(active):
            if row["failed_boundary"][i]:
                continue
            if len(obstacles) and (seg_point_dist(p0[i], p1[i], obstacles) < rsum).any():
                seg[i] = True
        prev = row
    out = new["outcomes"]
    rfc = np.array([o["reached_first_contact"] for o in out])
    bnd = np.array([o["outcome"] == "boundary_failure" for o in out])
    nocontact = np.array([o["first_contact_step"] < 0 for o in out])
    return dict(file=os.path.basename(path), method=k["method"], dyn=k["dyn"], gamma=float(k["gamma"]),
                seed=int(k["seed"]), mission_set=k["mission_set"], n_uav=n, identical_to_record=not diff,
                differing_fields=diff, reach_nc_point=float(rfc.mean()), reach_nc_continuous=float((rfc & ~seg).mean()),
                exits_all=int(bnd.sum()), exits_fc_sampled=int((bnd & nocontact).sum()),
                exits_fc_segment=int((bnd & nocontact & ~seg).sum()))


def replay(a):
    files = []
    for f in sorted(glob.glob(str(Path(a.records) / "records" / "*.json"))):
        k = json.loads(Path(f).read_text(encoding="utf-8"))["key"]
        if (k["stage"].startswith(a.stage_prefix) and k["method"] == "vfh3d" and k["mission_set"] == "inside"
                and float(k["gamma"]) in a.gammas and k["seed"] in a.seeds):
            files.append(f)
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["file"])
            except json.JSONDecodeError:
                pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print(f"episodes {len(files)}, todo {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, a.workers)) as ex, out.open("a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(job, f) for f in todo]):
            fh.write(json.dumps(fu.result()) + "\n")
            fh.flush()


def read(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[r["file"]] = r
    return rows


def records(dirs, method, stage_prefix, ms="inside"):
    out = defaultdict(dict)
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k, x = r["key"], r["result"]
            if k["stage"].startswith(stage_prefix) and k["method"] == method and k["mission_set"] == ms:
                out[(k["dyn"], round(float(k["gamma"]), 4))][k["seed"]] = x
    return out


def fam_ub(vfh_old, vfh_new):
    """r10_confirm_ub.py main(), with the VFH+ upper-bound vector supplied. Returns rows."""
    import r10_confirm_judge as J
    seeds = list(range(5001, 5031))
    K = J.load([C / "conf_eval_kmpl"], "kmpl", "conf_eval")
    S = J.load([C / "conf_eval_surface"], "surface_apf", "conf_eval")
    res = {}
    for tag, VV in (("old", vfh_old), ("fc", vfh_new)):
        rows = []
        for ci, dy in enumerate(J.RULE_DYN):
            for gi, g in enumerate(J.RULE_DENS):
                key = ("inside", dy, g)
                k, s = J.vec(K, key, seeds), J.vec(S, key, seeds)
                v = np.array([VV[(dy, round(g, 4))][x] for x in seeds], float)
                st = {}
                for j, (name, b) in enumerate({"surface_apf": s, "vfh3d_ub": v}.items()):
                    d = k - b
                    r1 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 1])
                    r2 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 2])
                    r3 = np.random.default_rng([J.RNG_SEED, 1011, ci, gi, j, 3])
                    st[name] = dict(mean=float(d.mean()), p_greater=J.perm_p(d, True, r1),
                                    p_less=J.perm_p(d, False, r2), ci95=list(J.boot_ci(d, r3)))
                beh = min(st, key=lambda n: st[n]["p_less"])
                rows.append(dict(dyn=dy, gamma=g, kmpl=float(k.mean()), surface_apf=float(s.mean()),
                                 vfh3d_ub=float(v.mean()), gap_ub=float(k.mean() - max(s.mean(), v.mean())),
                                 p_ahead=max(st[n]["p_greater"] for n in st), min_mean_ahead=min(st[n]["mean"] for n in st),
                                 p_behind=st[beh]["p_less"], behind_mean=-st[beh]["mean"],
                                 under010=any(-J.TH < st[n]["ci95"][0] and st[n]["ci95"][1] < J.TH for n in st),
                                 tests=st))
        ra = J.holm(np.array([r["p_ahead"] for r in rows]))
        rb = J.holm(np.array([r["p_behind"] for r in rows]))
        for r, x, y in zip(rows, ra, rb):
            if x and r["min_mean_ahead"] >= J.TH - J.EPS:
                r["label"] = "ahead"
            elif y and r["behind_mean"] >= J.TH - J.EPS:
                r["label"] = "behind"
            elif r["under010"]:
                r["label"] = "under010"
            else:
                r["label"] = "undecided"
        res[tag] = rows
    return res


def seg_family(kmpl_vec, vfh_seg, bnd, cells, rng_base, fam_mask):
    """Upper-bound part of r11_clear_judge.py / r12_summary.x1 (labels need the main-test fields, passed in
    via kmpl_vec rows). Returns per-cell d_vfh3d_upper, pg and Holm over the family."""
    import r10_revision_tables as rt
    out = []
    for ci, (dy, g) in enumerate(cells):
        k, v, b = kmpl_vec[(dy, g)], vfh_seg[(dy, g)], bnd[(dy, g)]
        up = v + b
        du = k - up
        out.append(dict(dyn=dy, gamma=g, vfh3d_upper=float(up.mean()), d_vfh3d_upper=float(du.mean()),
                        pg_vfh3d_upper=rt.perm_p(du, True, np.random.default_rng([rt.RNG_SEED, rng_base(ci), 5, 1])),
                        ci95_d_vfh3d_upper=rt.boot_ci(du, np.random.default_rng([rt.RNG_SEED, rng_base(ci), 5, 3]))))
    fam = [r for r, m in zip(out, fam_mask) if m]
    for r, a in zip(fam, rt.holm_adj([r["pg_vfh3d_upper"] for r in fam])):
        r["pg_vfh3d_upper_holm"] = float(a)
    return out


def relabel(stored_rows, ub_rows):
    """Recompute label_vfh3d of the stored judge rows with a new upper-bound part (same rule as the scripts)."""
    import r10_revision_tables as rt
    out = []
    for r, u in zip(stored_rows, ub_rows):
        if "pg_vfh3d_holm" not in r:
            out.append(None)
            continue
        up_ok = u["pg_vfh3d_upper_holm"] < rt.ALPHA and u["d_vfh3d_upper"] >= 0.10 - 1e-9
        if r["pg_vfh3d_holm"] < rt.ALPHA and r["d_vfh3d"] >= 0.10 and up_ok:
            lab = "ahead"
        elif r["pl_vfh3d_holm"] < rt.ALPHA:
            lab = "behind"
        elif -0.10 < r["ci_vfh3d"][0] and r["ci_vfh3d"][1] < 0.10:
            lab = "within_0.10"
        else:
            lab = "undetermined"
        out.append(lab)
    return out


def summarize():
    seeds5 = list(range(5001, 5031))
    seeds6 = list(range(6001, 6031))
    doc = dict(script="r13_vfh_upper_fc.py")
    rec = records([C / "conf_eval_vfh_turn"], "vfh3d", "conf_eval")
    old_v, new_v, exits = {}, {}, {}
    for key, cell in rec.items():
        old_v[key] = {s: (x["reached_first_contact_count"] + x["boundary_failure_count"]) / x["n_uav"] for s, x in cell.items()}
        new_v[key] = {s: (x["reached_first_contact_count"] + sum(o["outcome"] == "boundary_failure" and
                      o["first_contact_step"] < 0 for o in x["outcomes"])) / x["n_uav"] for s, x in cell.items()}
        exits[key] = (sum(x["boundary_failure_count"] for x in cell.values()),
                      sum(sum(o["outcome"] == "boundary_failure" and o["first_contact_step"] >= 0 for o in x["outcomes"])
                          for x in cell.values()))
    f1 = fam_ub(old_v, new_v)
    stored = json.loads((V / "r10_confirm_ub_2026-11-18.json").read_text())["rows"]
    repro1 = all(a == b for a, b in zip(json.loads(json.dumps(f1["old"])), stored))
    doc["family_r10_confirm_ub_sampled"] = dict(
        reproduces_stored_json=repro1,
        rows=[dict(dyn=o["dyn"], gamma=o["gamma"], kmpl=o["kmpl"], exits_all=exits[(o["dyn"], round(o["gamma"], 4))][0],
                   exits_after_contact=exits[(o["dyn"], round(o["gamma"], 4))][1],
                   vfh3d_ub_old=o["vfh3d_ub"], vfh3d_ub_fc=n["vfh3d_ub"],
                   d_kmpl_minus_ub_old=o["tests"]["vfh3d_ub"]["mean"], d_kmpl_minus_ub_fc=n["tests"]["vfh3d_ub"]["mean"],
                   p_greater_fc=n["tests"]["vfh3d_ub"]["p_greater"], ci95_fc=n["tests"]["vfh3d_ub"]["ci95"],
                   label_old=o["label"], label_fc=n["label"]) for o, n in zip(f1["old"], f1["fc"])])
    rc, rx = read(REP_CONF), read(REP_X1)
    diag = {r["file"]: r for r in json.loads((C / "diag_contact_check.json").read_text())["rows"]}
    x1c = {r["file"]: r for r in json.loads((RUNS / "r12/r12_x1_contact.json").read_text())["rows"]}
    checks = dict(conf_eval_replayed=len(rc), conf_eval_identical=sum(r["identical_to_record"] for r in rc.values()),
                  conf_eval_seg_reach_equals_contact_file=sum(r["reach_nc_continuous"] == diag[f]["reach_nc_continuous"]
                                                              for f, r in rc.items()),
                  x1_replayed=len(rx), x1_identical=sum(r["identical_to_record"] for r in rx.values()),
                  x1_seg_reach_equals_contact_file=sum(r["reach_nc_continuous"] == x1c[f]["reach_nc_continuous"]
                                                       for f, r in rx.items()))
    doc["replay_checks"] = checks

    def tab(rows, seeds):
        t = defaultdict(dict)
        for r in rows.values():
            t[(r["dyn"], round(r["gamma"], 4))][r["seed"]] = r
        def vec(key, f, n=False):
            c = t[key]
            assert set(c) == set(seeds), (key, len(c))
            return np.array([c[s][f] / (c[s]["n_uav"] if n else 1) for s in seeds], float)
        return t, vec
    import r10_revision_tables as rt
    _, vc = tab(rc, seeds5)
    clr = defaultdict(dict)
    for r in json.loads((RUNS / "r11/r11_clear_contact.json").read_text())["rows"]:
        clr[(r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r["reach_nc_continuous"]
    cells = [(dy, g) for dy in rt.DYNS for g in [0.06, 0.08, 0.1, 0.15, 0.2]]
    kv = {c: np.array([clr[c][s] for s in seeds5]) for c in cells}
    seg = {c: vc(c, "reach_nc_continuous") for c in cells}
    mask = [dy != "holo" and g <= 0.15 for dy, g in cells]
    st2 = json.loads((V / "r11_clear_judge_2026-11-19.json").read_text())["rows"]
    res2 = {}
    for tag, f in (("old", "exits_all"), ("fc", "exits_fc_segment")):
        res2[tag] = seg_family(kv, seg, {c: vc(c, f, True) for c in cells}, cells, lambda ci: 1100 + ci + 1, mask)
    keys = ("vfh3d_upper", "d_vfh3d_upper", "pg_vfh3d_upper")
    repro2 = all(all(a[k] == b[k] for k in keys) and a.get("pg_vfh3d_upper_holm") == b.get("pg_vfh3d_upper_holm")
                 for a, b in zip(res2["old"], st2))
    lab_old, lab_fc = relabel(st2, res2["old"]), relabel(st2, res2["fc"])
    repro2 = repro2 and all(lo == r.get("label_vfh3d") for lo, r in zip(lab_old, st2))
    doc["family_r11_clear_judge_segment"] = dict(
        reproduces_stored_json=repro2, kmpl_arm="kmpl_clear (segment rule)",
        rows=[dict(dyn=o["dyn"], gamma=o["gamma"], tested=m, kmpl_clear=float(kv[(o["dyn"], o["gamma"])].mean()),
                   exits_all=int(sum(rc_["exits_all"] for rc_ in rc.values() if (rc_["dyn"], round(rc_["gamma"], 4)) == (o["dyn"], o["gamma"]))),
                   exits_fc_segment=int(sum(rc_["exits_fc_segment"] for rc_ in rc.values() if (rc_["dyn"], round(rc_["gamma"], 4)) == (o["dyn"], o["gamma"]))),
                   vfh3d_upper_old=o["vfh3d_upper"], vfh3d_upper_fc=n["vfh3d_upper"],
                   d_upper_old=o["d_vfh3d_upper"], d_upper_fc=n["d_vfh3d_upper"], ci95_d_upper_fc=n["ci95_d_vfh3d_upper"],
                   pg_upper_holm_old=o.get("pg_vfh3d_upper_holm"), pg_upper_holm_fc=n.get("pg_vfh3d_upper_holm"),
                   label_vfh3d_old=lo, label_vfh3d_fc=lf)
              for o, n, m, lo, lf in zip(res2["old"], res2["fc"], mask, lab_old, lab_fc)])
    diagt = defaultdict(dict)
    for r in diag.values():
        diagt[(r["method"], r["dyn"], round(float(r["gamma"]), 4))][r["seed"]] = r["reach_nc_continuous"]
    fr = []
    for ci, c in enumerate(cells):
        k = np.array([diagt[("kmpl",) + c][s] for s in seeds5])
        for tag, f in (("old", "exits_all"), ("fc", "exits_fc_segment")):
            du = k - (seg[c] + vc(c, f, True))
            fr.append(dict(dyn=c[0], gamma=c[1], rule=tag, kmpl_frozen=float(k.mean()), d_upper=float(du.mean()),
                           ci95=rt.boot_ci(du, np.random.default_rng([rt.RNG_SEED, 1100 + ci + 1, 6, 3]))))
    doc["kmpl_frozen_vs_segment_upper_descriptive"] = fr
    _, vx = tab(rx, seeds6)
    x1rows = {}
    for r in json.loads((RUNS / "r12/r12_x1_contact.json").read_text())["rows"]:
        x1rows.setdefault((r["method"], round(float(r["gamma"]), 4)), {})[r["seed"]] = r["reach_nc_continuous"]
    cells3 = [("R30", g) for g in [0.06, 0.08, 0.1, 0.15]]
    kv3 = {c: np.array([x1rows[("kmpl_clear", c[1])][s] for s in seeds6]) for c in cells3}
    seg3 = {c: vx(c, "reach_nc_continuous") for c in cells3}
    st3 = json.loads((V / "r12_x1_summary_2026-11-20.json").read_text())["rows"]
    res3 = {}
    for tag, f in (("old", "exits_all"), ("fc", "exits_fc_segment")):
        res3[tag] = seg_family(kv3, seg3, {c: vx(c, f, True) for c in cells3}, cells3, lambda ci: 1200 + ci, [True] * 4)
    repro3 = all(all(a[k] == b[k] for k in keys + ("pg_vfh3d_upper_holm",)) for a, b in zip(res3["old"], st3))
    lab3o, lab3f = relabel(st3, res3["old"]), relabel(st3, res3["fc"])
    repro3 = repro3 and all(lo == r["label_vfh3d"] for lo, r in zip(lab3o, st3))
    doc["family_r12_x1_segment"] = dict(
        reproduces_stored_json=repro3, seeds="6001-6030", kmpl_arm="kmpl_clear (segment rule)",
        rows=[dict(dyn=o["dyn"], gamma=o["gamma"], kmpl_clear=float(kv3[(o["dyn"], o["gamma"])].mean()),
                   exits_all=int(sum(r["exits_all"] for r in rx.values() if round(r["gamma"], 4) == o["gamma"])),
                   exits_fc_segment=int(sum(r["exits_fc_segment"] for r in rx.values() if round(r["gamma"], 4) == o["gamma"])),
                   vfh3d_upper_old=o["vfh3d_upper"], vfh3d_upper_fc=n["vfh3d_upper"],
                   d_upper_old=o["d_vfh3d_upper"], d_upper_fc=n["d_vfh3d_upper"], ci95_d_upper_fc=n["ci95_d_vfh3d_upper"],
                   pg_upper_holm_old=o["pg_vfh3d_upper_holm"], pg_upper_holm_fc=n["pg_vfh3d_upper_holm"],
                   label_vfh3d_old=lo, label_vfh3d_fc=lf)
              for o, n, lo, lf in zip(res3["old"], res3["fc"], lab3o, lab3f)])
    p = V / "r13_vfh_upper_fc_2026-11-21.json"
    p.write_text(json.dumps(doc, indent=1), encoding="ascii")
    print(json.dumps(checks))
    print("repro", repro1, repro2, repro3)
    for r in doc["family_r10_confirm_ub_sampled"]["rows"]:
        print(f"UB {r['dyn']:5s} {r['gamma']:<5} exits {r['exits_all']} after-contact {r['exits_after_contact']} "
              f"ub {r['vfh3d_ub_old']:.4f}->{r['vfh3d_ub_fc']:.4f} d {r['d_kmpl_minus_ub_old']:+.4f}->{r['d_kmpl_minus_ub_fc']:+.4f} "
              f"{r['label_old']}->{r['label_fc']}")
    for name in ("family_r11_clear_judge_segment", "family_r12_x1_segment"):
        for r in doc[name]["rows"]:
            print(f"{name[7:10]} {r['dyn']:5s} {r['gamma']:<5} exits {r['exits_all']}->{r['exits_fc_segment']} "
                  f"up {r['vfh3d_upper_old']:.4f}->{r['vfh3d_upper_fc']:.4f} d {r['d_upper_old']:+.4f}->{r['d_upper_fc']:+.4f} "
                  f"pH {r['pg_upper_holm_old']}->{r['pg_upper_holm_fc']} {r['label_vfh3d_old']}->{r['label_vfh3d_fc']}")
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["replay", "summarize"])
    ap.add_argument("--records")
    ap.add_argument("--stage-prefix")
    ap.add_argument("--gammas", nargs="+", type=float)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "replay":
        replay(a)
    else:
        summarize()


if __name__ == "__main__":
    main()
