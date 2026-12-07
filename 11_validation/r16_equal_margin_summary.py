"""Equal-margin comparison (runs/r16): descriptive summary (script and rules written before any of the runs).
No tests, no p-values: paired differences with a
percentile bootstrap 95% CI over episode pairs (10000 resamples, fixed RNG seed) only.

Sets
  A_in evaluation seeds 5001-5030, inside, gamma.06.08.10.15.20, 4 dynamics
         base confirm/diag_contact_check.json (kmpl, vfh3d, surface_apf)
         delta r16c_kmplH (KMPL+delta, code version H), r16a_in (vfh3d, surface_apf + delta)
  A_out evaluation seeds, outside, gamma.03.10, 4 dynamics
         base confirm/diag_contact_check_outside.json; delta r16a_out (kmpl_clear, vfh3d, surface_apf + delta)
  B_x1 seeds 6001-6030, R30, inside, gamma.06.08.10.15
         base r12/r12_x1_contact.json (kmpl, vfh3d, surface_apf); delta kmpl_clear rows of the same file,
         r16b_x1 (vfh3d, surface_apf + delta)
  C KMPL+delta inside, code version H (r16c_kmplH records) against code version F (r11/r11_clear records), UAV by UAV.
Per set, arm, cell (dynamics x gamma), then pooled per dynamics and overall:
  point and segment rule "reached without contact" mean for base and delta, delta - base with bootstrap CI,
  share of episodes whose result is identical to the base record (all fields except elapsed_seconds and policy name),
  and KMPL+delta minus VFH+/APF+delta (both rules) with CI.
    python r16_equal_margin_summary.py -> r16_equal_margin_summary_2026-11-21.json and.txt (this folder)
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_revision_tables as rt

R = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
R16 = R / "r16"
OUT = Path(__file__).resolve().parent
ARMS = ("kmpl", "vfh3d", "surface_apf")
DYNS = ("holo", "R7.5", "R15", "R30")
WRAP = "r16_equal_margin_policy:MarginView"


def arm_of_row(r):
    m = r["method"]
    if m in ARMS:
        return m
    if m in ("kmpl_clear",):
        return "kmpl"
    f = r["file"].lower()
    if "vfh3d" in f:
        return "vfh3d"
    if "surface-apf" in f or "surface_apf" in f:
        return "surface_apf"
    raise ValueError(f"cannot assign arm: {r['file']}")


def load_contact(path, delta_only=False, base_only=False):
    """Rows of one contact-check json -> {(arm, dyn, gamma, seed): (point, segment)} (mismatches must be empty)."""
    D = json.loads(Path(path).read_text(encoding="ascii"))
    assert D["mismatches"] == [], (path, len(D["mismatches"]))
    out = {}
    for r in D["rows"]:
        is_delta = r["method"] == "kmpl_clear" or r["method"] == WRAP
        if (delta_only and not is_delta) or (base_only and is_delta):
            continue
        key = (arm_of_row(r), r["dyn"], round(float(r["gamma"]), 4), int(r["seed"]))
        assert key not in out, key
        out[key] = (float(r["reach_nc_point"]), float(r["reach_nc_continuous"]))
    return out


def load_records(dirs, kind=None):
    """{(arm, mission, dyn, gamma, seed): result without elapsed_seconds and policy name} from runner record folders."""
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "records" / "*.json")):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            k = r["key"]
            m = k["method"]
            is_delta = m in (WRAP, "kmpl_clear")
            if (kind == "delta" and not is_delta) or (kind == "base" and is_delta):
                continue
            arm = r["params"]["inner_method"] if m == WRAP else ("kmpl" if m == "kmpl_clear" else m)
            res = dict(r["result"])
            res.pop("elapsed_seconds", None)
            res.pop("policy", None)
            key = (arm, k["mission_set"], k["dyn"], round(float(k["gamma"]), 4), int(k["seed"]))
            assert key not in out, key
            out[key] = json.dumps(res, sort_keys=True)
    return out


def ci(d, *key):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [float("nan")] * 2
    return rt.boot_ci(d, np.random.default_rng([rt.RNG_SEED, 1600, *key]))


def stat(base, delta, seeds_key_fn):
    """base, delta: {key: (pt, seg)}; paired on equal keys. Returns arrays."""
    keys = sorted(set(base) & set(delta))
    b = np.array([base[k] for k in keys]).reshape(-1, 2)
    d = np.array([delta[k] for k in keys]).reshape(-1, 2)
    return keys, b, d


def block(tag, base, delta, rec_base, rec_delta, mission, cid):
    """One set: per arm and cell/dyn/pooled rows of base vs delta."""
    rows = []
    for ai, arm in enumerate(ARMS):
        bb = {k: v for k, v in base.items() if k[0] == arm}
        dd = {k: v for k, v in delta.items() if k[0] == arm}
        if not dd:
            continue
        keys, b, d = stat(bb, dd, None)
        cells = sorted({(k[1], k[2]) for k in keys}, key=lambda c: (DYNS.index(c[0]), c[1]))
        groups = [(f"{dy} g={g}", [i for i, k in enumerate(keys) if (k[1], k[2]) == (dy, g)]) for dy, g in cells]
        groups += [(f"{dy} all", [i for i, k in enumerate(keys) if k[1] == dy]) for dy in DYNS
                   if any(k[1] == dy for k in keys)]
        groups.append(("overall", list(range(len(keys)))))
        for gi, (name, idx) in enumerate(groups):
            if not idx:
                continue
            same = [rec_base.get((arm, mission) + keys[i][1:]) == rec_delta.get((arm, mission) + keys[i][1:])
                    and (arm, mission) + keys[i][1:] in rec_base for i in idx]
            dp, ds = d[idx, 0] - b[idx, 0], d[idx, 1] - b[idx, 1]
            rows.append(dict(set=tag, arm=arm, group=name, n=len(idx),
                             base_point=float(b[idx, 0].mean()), base_seg=float(b[idx, 1].mean()),
                             delta_point=float(d[idx, 0].mean()), delta_seg=float(d[idx, 1].mean()),
                             diff_point=float(dp.mean()), diff_point_ci=ci(dp, cid, ai, gi, 0),
                             diff_seg=float(ds.mean()), diff_seg_ci=ci(ds, cid, ai, gi, 1),
                             identical_share=float(np.mean(same))))
    return rows


def between(tag, delta, base, cid):
    """KMPL+delta minus VFH+/APF+delta (and the same for the base arms), paired on (dyn, gamma, seed)."""
    rows = []
    for oi, other in enumerate(("vfh3d", "surface_apf")):
        for ti, (label, src) in enumerate((("delta", delta), ("base", base))):
            kk = {k[1:]: v for k, v in src.items() if k[0] == "kmpl"}
            oo = {k[1:]: v for k, v in src.items() if k[0] == other}
            keys = sorted(set(kk) & set(oo))
            if not keys:
                continue
            a = np.array([kk[k] for k in keys])
            o = np.array([oo[k] for k in keys])
            groups = [(dy, [i for i, k in enumerate(keys) if k[0] == dy]) for dy in DYNS]
            groups.append(("overall", list(range(len(keys)))))
            for gi, (name, idx) in enumerate(groups):
                if not idx:
                    continue
                dpt, dsg = a[idx, 0] - o[idx, 0], a[idx, 1] - o[idx, 1]
                rows.append(dict(set=tag, contrast=f"kmpl-{other}", footing=label, group=name, n=len(idx),
                                 diff_point=float(dpt.mean()), diff_point_ci=ci(dpt, cid, 50 + oi, ti, gi, 0),
                                 diff_seg=float(dsg.mean()), diff_seg_ci=ci(dsg, cid, 50 + oi, ti, gi, 1)))
    return rows


def f_vs_h():
    """(c): KMPL+delta inside, evaluation seeds, code version H vs code version F, UAV by UAV."""
    fr = {}
    for f in glob.glob(str(R / "r11" / "r11_clear" / "records" / "*.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        k = r["key"]
        fr[(k["dyn"], round(float(k["gamma"]), 4), int(k["seed"]))] = r["result"]
    hr = {}
    for f in glob.glob(str(R16 / "r16c_kmplH" / "records" / "*.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        k = r["key"]
        hr[(k["dyn"], round(float(k["gamma"]), 4), int(k["seed"]))] = r["result"]
    keys = sorted(set(fr) & set(hr))
    ep_same = uav_n = uav_diff = 0
    for k in keys:
        a, b = fr[k]["outcomes"], hr[k]["outcomes"]
        assert len(a) == len(b)
        d = sum(1 for x, y in zip(a, b) if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True))
        ep_same += int(d == 0 and fr[k]["path_length_sum"] == hr[k]["path_length_sum"]
                       and fr[k]["episode_steps"] == hr[k]["episode_steps"])
        uav_n += len(a)
        uav_diff += d
    return dict(n_episodes_F=len(fr), n_episodes_H=len(hr), n_paired=len(keys), episodes_identical=ep_same,
                uavs_compared=uav_n, uavs_with_different_outcome=uav_diff)


def main():
    C = R / "confirm"
    res = dict(rule="descriptive; paired difference with bootstrap 95% CI over episode pairs; no tests")
    rows, btw = [], []

    base = load_contact(C / "diag_contact_check.json")
    delta = {}
    c_ready = (R16 / "r16c_kmplH_contact.json").exists()
    if c_ready:
        delta.update(load_contact(R16 / "r16c_kmplH_contact.json"))
    delta.update(load_contact(R16 / "r16a_in_contact.json"))
    rec_b = load_records([C / "conf_eval_kmpl", C / "conf_eval_surface", C / "conf_eval_vfh_turn", C / "conf_eval_vfh_holo"])
    rec_d = load_records([R16 / "r16c_kmplH", R16 / "r16a_in"] if c_ready else [R16 / "r16a_in"])
    rows += block("A_in", base, delta, rec_b, rec_d, "inside", 1)
    btw += between("A_in", delta, base, 1)
    res["C_F_vs_H"] = f_vs_h() if (R16 / "r16c_kmplH_contact.json").exists() else "not available (r16c_kmplH_contact.json missing)"
    delta_f = load_contact(R / "r11" / "r11_clear_contact.json")
    rows += [dict(r, set="A_in_F_records") for r in block("A_in_F", base, {k: v for k, v in delta_f.items()},
                                                       rec_b, load_records([R / "r11" / "r11_clear"]), "inside", 2)
             if r["arm"] == "kmpl"]

    base = load_contact(C / "diag_contact_check_outside.json")
    delta = load_contact(R16 / "r16a_out_contact.json")
    rec_d = load_records([R16 / "r16a_out"])
    rows += block("A_out", base, delta, rec_b, rec_d, "outside", 3)
    btw += between("A_out", delta, base, 3)

    X = R / "r12" / "r12_x1_contact.json"
    base = load_contact(X, base_only=True)
    delta = load_contact(X, delta_only=True)
    delta.update(load_contact(R16 / "r16b_x1_contact.json"))
    rec_b2 = load_records([R / "r12" / "r12_x1"], kind="base")
    rec_d2 = load_records([R / "r12" / "r12_x1"], kind="delta")
    rec_d2.update(load_records([R16 / "r16b_x1"]))
    rows += block("B_x1", base, delta, rec_b2, rec_d2, "inside", 4)
    btw += between("B_x1", delta, base, 4)

    res["rows"] = rows
    res["between"] = btw
    (OUT / "r16_equal_margin_summary_2026-11-21.json").write_text(json.dumps(res, indent=1), encoding="ascii")
    lines = [res["rule"], "C (H vs F, UAV by UAV): " + json.dumps(res["C_F_vs_H"]),
             "A_in KMPL+delta rows (code version H run): " + ("included" if c_ready else "not available, omitted")]
    for r in rows:
        lines.append(f"{r['set']:8s} {r['arm']:12s} {r['group']:14s} n={r['n']:4d} "
                     f"seg base {r['base_seg']:.3f} delta {r['delta_seg']:.3f} d={r['diff_seg']:+.3f} "
                     f"[{r['diff_seg_ci'][0]:+.3f},{r['diff_seg_ci'][1]:+.3f}] | point d={r['diff_point']:+.3f} "
                     f"[{r['diff_point_ci'][0]:+.3f},{r['diff_point_ci'][1]:+.3f}] | identical {r['identical_share']:.2f}")
    for r in btw:
        lines.append(f"{r['set']:8s} {r['contrast']:20s} {r['footing']:5s} {r['group']:8s} n={r['n']:4d} "
                     f"seg d={r['diff_seg']:+.3f} [{r['diff_seg_ci'][0]:+.3f},{r['diff_seg_ci'][1]:+.3f}] | "
                     f"point d={r['diff_point']:+.3f} [{r['diff_point_ci'][0]:+.3f},{r['diff_point_ci'][1]:+.3f}]")
    (OUT / "r16_equal_margin_summary_2026-11-21.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    print("\n".join(lines[:3]), "...", len(lines), "lines")


if __name__ == "__main__":
    main()
