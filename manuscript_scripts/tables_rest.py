"""Tables 9-14 and appendix tables A1-A4."""
import glob
import re
from collections import defaultdict

import numpy as np

from common import *

PROV = {}
T = vload("r10_revision_tables_2026-11-19.json")
R11 = vload("r11_clear_judge_2026-11-19.json")["rows"]
DWAJ = vload("r10_confirm_dwa_judge_2026-11-18.json")
DWAC = vload("r11_dwa_contact_summary_2026-11-19.json")["rows"]
M1 = vload("r12_m1_summary_2026-11-20.json")["rows"]
M2 = vload("r12_m2_summary_2026-11-20.json")["rows"]
N1 = vload("r12_n1_summary_2026-11-20.json")["rows"]
SHAPE = vload("r11_shape_summary_2026-11-19.json")["rows"]
R14 = vload("r14_summary_2026-11-21.json")
R14SEL = vload("r14_cluster_select_2026-11-21.json")
CONF = RUNS / "confirm"
SPEED = vload("r13_dwa_speed_contrast_2026-11-21.json")
HEXT = vload("r15_vfh_hhigh_extension_2026-11-21.json")
H40 = vload("r15_h40_2026-11-21.json")
PAIR = vload("r13_pair_contacts_fc_2026-11-21.json")

CELLS6 = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]


def tab_rollout():
    configs = [("KMPL", None, None), ("KMPL with 75 directions", "kmpl_k75", "r12-m1-k75"),
               ("DWA with fixed speed", "dwa_s1", "r12-m1-s1"), ("DWA with speed sampling", "dwa_s2", "r12-m1-s2")]
    prim = DWAJ["primary"]
    assert len(prim) == 18 and len(DWAC) == 6 and len(M1) == 6
    out = [r"\begin{tabular}{@{}lll" + "c" * 4 + r"@{}}", r"\toprule",
           r"& & & \multicolumn{2}{c}{No margin} & \multicolumn{2}{c}{Margin 0.0131 m} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"$R_{\min}$ (m) & $\gamma$ & Configuration & \shortstack{Sampled rule\\(prespecified)} & \shortstack{Segment\\rule} & \shortstack{Sampled\\rule} & \shortstack{Segment\\rule} \\", r"\midrule"]
    n = 0
    for ci_, (d, g) in enumerate(CELLS6):
        pj = {a: pick(prim, dyn=d, gamma=g, arm=a) for a in ("kmpl_k75", "dwa_s1", "dwa_s2")}
        kmpl_s = {pj[a]["kmpl"] for a in pj}
        assert max(kmpl_s) - min(kmpl_s) < EPS
        dc, m1, r11 = pick(DWAC, dyn=d, gamma=g), pick(M1, dyn=d, gamma=g), pick(R11, dyn=d, gamma=g)
        same(pj["dwa_s2"]["kmpl"], dc["kmpl_frozen_point"], "judge/dwa-contact kmpl point")
        same(pj["dwa_s2"]["kmpl"], r11["kmpl_frozen_point"], "judge/R11 kmpl point")
        same(dc["kmpl_frozen_cont"], r11["kmpl_frozen"], "dwa-contact/R11 kmpl segment")
        same(dc["kmpl_clear_cont"], r11["kmpl_clear"], "dwa-contact/R11 kmpl margin segment")
        same(m1["kmpl_clear"], r11["kmpl_clear"], "R12 M1/R11 kmpl margin segment")
        vals = {"KMPL": (pj["dwa_s2"]["kmpl"], dc["kmpl_frozen_cont"], r11["kmpl_clear_point"], m1["kmpl_clear"])}
        for lab, a, mk in configs[1:]:
            same(pj[a]["arm_mean"], dc[a]["point"], f"judge/dwa-contact point {a}")
            vals[lab] = (pj[a]["arm_mean"], dc[a]["cont"], m1[mk]["point"], m1[mk]["seg"])
        for k, (lab, _, _) in enumerate(configs):
            v = vals[lab]
            out.append((DYN_LAB[d] if k == 0 else "") + (f" & {gfmt(g)}" if k == 0 else " &") + f" & {lab} & " + " & ".join(f3(x) for x in v) + r" \\")
            n += 1
        if ci_ < len(CELLS6) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 24
    cap = (r"Contact-free reach of KMPL and three rollout variants in six cells (inside missions, 30 evaluation seeds). "
           r"Rollouts per decision are 15 for KMPL and the fixed-speed DWA, 30 for the DWA with speed sampling and 75 for the 75-direction grid.")
    foot = (r"The segment-rule column and the columns with the margin are post hoc; the DWA weights are those selected without the margin and no variant was retuned after the margin was added.")
    write_tex("rollout", table_env("tab:rollout", cap, out, foot))
    PROV["tab_rollout"] = (
        "Table 9 (tab:rollout). 6 cells x 4 configurations = 24 rows. Columns: (1) sampled rule, no margin: r10_confirm_dwa_judge_2026-11-18.json primary[] (kmpl for KMPL; arm_mean for arms kmpl_k75, dwa_s1, dwa_s2); (2) segment rule, no margin: r11_dwa_contact_summary_2026-11-19.json rows[] (kmpl_frozen_cont; kmpl_k75.cont, dwa_s1.cont, dwa_s2.cont); (3) sampled rule with margin: KMPL r11_clear_judge kmpl_clear_point, arms r12_m1_summary_2026-11-20.json rows[] r12-m1-{k75,s1,s2}.point; (4) segment rule with margin: KMPL r12_m1 kmpl_clear, arms r12-m1-*.seg. 3 decimals. Assertions: 6 cells in each file; KMPL values equal across judge, r11_dwa_contact and r11_clear_judge (sampled, segment, margin segment) and r12_m1 kmpl_clear; judge arm_mean equals r11_dwa_contact.point for every arm. Configuration order and 'no margin' header wording follow the table layout fixed before generation; the DWA rollout counts (15, 30, 75) are the caption text fixed before generation (not re-derived).")


def tab_layouts():
    cells = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R30", 0.06), ("R30", 0.10), ("R30", 0.15)]
    ref_margin = {("inside_cluster", "R15"): [0.911, 0.869, 0.838], ("inside_cluster", "R30"): [0.858, 0.764, 0.596],
                  ("inside_chain", "R15"): [0.891, 0.813, 0.793], ("inside_chain", "R30"): [0.807, 0.718, 0.629]}
    assert len(M2) == 36 and len(N1) == 12 and len(SHAPE) == 12
    assert len(R14["m2"]) == 18 and len(R14["n1"]) == 6 and len(R14["shape"]) == 6
    assert all(r["variant"] == "inside_cluster_strong" for blk in ("m2", "n1", "shape") for r in R14[blk])
    assert R14SEL["selected"] == {"m": 48, "sigma": 20.0} and R14SEL["selection_same_under_ddof0"] is True
    geo = R14["geometry"]
    assert (geo["strong"]["m"], geo["strong"]["sigma"], geo["weak"]["m"], geo["weak"]["sigma"]) == (48, 20.0, 12, 20.0)
    layouts = [("inside_cluster", "Weakly clustered", M2, N1, SHAPE), ("inside_cluster_strong", "Strongly clustered", R14["m2"], R14["n1"], R14["shape"]),
               ("inside_chain", "Chains", M2, N1, SHAPE)]
    out = [r"\begin{tabular}{@{}lll" + "c" * 5 + r"@{}}", r"\toprule",
           r"& & & \multicolumn{3}{c}{KMPL} & VFH+ & \shortstack{Surface\\APF} \\", r"\cmidrule(lr){4-6}",
           r"Layout & $R_{\min}$ (m) & $\gamma$ & sampled & segment & \shortstack{margin,\\segment} & segment & segment \\", r"\midrule"]
    n, mx_other = 0, 0.0
    for vi, (var, vlab, M2_, N1_, SH_) in enumerate(layouts):
        for k, (d, g) in enumerate(cells):
            m = {meth: pick(M2_, variant=var, method=meth, dyn=d, gamma=g) for meth in ("kmpl", "vfh3d", "surface_apf")}
            nn = pick(N1_, variant=var, dyn=d, gamma=g)
            same(m["kmpl"]["point"], nn["frozen_pt"], "M2/N1 kmpl point")
            same(m["kmpl"]["seg"], nn["frozen_seg"], "M2/N1 kmpl seg")
            same(m["vfh3d"]["seg"], nn["vfh_seg"], "M2/N1 vfh seg")
            same(m["surface_apf"]["seg"], nn["apf_seg"], "M2/N1 apf seg")
            sh = pick(SH_, variant=var, dyn=d, gamma=g)
            same(m["kmpl"]["point"], sh["kmpl"], "M2/shape kmpl")
            same(m["vfh3d"]["point"], sh["vfh3d"], "M2/shape vfh")
            same(m["surface_apf"]["point"], sh["surface_apf"], "M2/shape apf")
            same(nn["C_pt"], nn["C_seg"], "margin variant point == segment")
            for meth in ("vfh3d", "surface_apf"):
                mx_other = max(mx_other, abs(m[meth]["point"] - m[meth]["seg"]))
            if (var, d) in ref_margin:
                ref = ref_margin[(var, d)][[0.06, 0.10, 0.15].index(g)]
                assert abs(nn["C_seg"] - ref) < 6e-4, (var, d, g, nn["C_seg"], ref)
            out.append((vlab if k == 0 else "") + f" & {DYN_LAB[d]} & {gfmt(g)} & " + " & ".join(
                [f3(m["kmpl"]["point"]), f3(m["kmpl"]["seg"]), f3(nn["C_seg"]), f3(m["vfh3d"]["seg"]), f3(m["surface_apf"]["seg"])]) + r" \\")
            n += 1
        if vi < len(layouts) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 18
    GK = ["0.06", "0.10", "0.15"]
    vmr_u = [R14SEL["reference"]["uniform"][x]["vmr_median"] for x in GK]
    vmr_w = [R14SEL["reference"]["existing_cluster_m12_s20"][x]["vmr_median"] for x in GK]
    vmr_s = [geo["strong"]["rows"][x]["vmr_median"] for x in GK]
    for a_, b_ in zip(vmr_u, [geo["uniform"]["rows"][x]["vmr_median"] for x in GK]):
        same(a_, b_, "VMR uniform select/summary")
    for a_, b_ in zip(vmr_w, [geo["weak"]["rows"][x]["vmr_median"] for x in GK]):
        same(a_, b_, "VMR weak select/summary")
    assert [round(v, 2) for v in vmr_u] == [0.61, 0.42, 0.27] and [round(v, 2) for v in vmr_w] == [3.33, 2.45, 1.22] and [round(v, 1) for v in vmr_s] == [11.4, 8.7, 5.1]
    cap = r"Contact-free reach on three non-uniform obstacle layouts with the same number of obstacles as the uniform layout (inside missions, 30 seeds per row)."
    foot = (r"Reactive settings are those selected on the uniform layout and were not retuned; the values are descriptive. "
            rf"For VFH+ and the surface-distance APF the two contact rules differed by at most {mx_other:.3f}. "
            r"The layouts and the margin column are post hoc; generation rules and dispersion ratios are given in Appendix~\ref{app:simulator}.")
    write_tex("layouts", table_env("tab:layouts", cap, out, foot))
    PROV["tab_layouts"] = (
        "Table 10 (tab:layouts). Source: r12_m2_summary_2026-11-20.json rows[] (variant inside_cluster = Clustered, inside_chain = Chains; method kmpl, vfh3d, surface_apf; point, seg), "
        "margin column r12_n1_summary_2026-11-20.json rows[].C_seg. 12 rows = 2 layouts x R_min 14.6, 30 m x gamma 0.06, 0.10, 0.15. 3 decimals. The KMPL sampled column is the original "
        "configuration (m2 'point'). Assertions: 36/12/12 rows; m2 kmpl point and seg equal n1 frozen_pt, frozen_seg; m2 vfh3d and surface_apf seg equal n1 vfh_seg, apf_seg; m2 points equal "
        "r11_shape_summary_2026-11-19.json kmpl, vfh3d, surface_apf; C_pt == C_seg for the margin variant; the 12 margin values equal the reference values fixed before generation within 0.0006. "
        f"Footnote 'at most {mx_other:.3f}' = max |point - seg| over VFH+ and surface APF in all 18 rows (0.002 before the strong layout was added; the largest is VFH+ at 14.6 m, gamma 0.06 in the strongly clustered layout). "
        "STRONGLY CLUSTERED ROWS: 6 rows from 11_validation/r14_summary_2026-11-21.json blocks m2 (point, seg; methods kmpl, vfh3d, surface_apf), n1 (C_seg, margin column) and shape (points), variant inside_cluster_strong; "
        "weak layout = former 'Clustered' rows (relabelled, not deleted). Reporting rule: planning file of 2026-11-21 section 'reporting rule' (rows added to the table, descriptive, post hoc, no test). "
        "Assertions: 18/6/6 rows in r14 blocks, all inside_cluster_strong; selection file selected m 48, sigma 20 and the same under ddof 0; geometry m and sigma (weak 12 and 20, strong 48 and 20); the dispersion ratios of the select file and the summary file agree and round to uniform 0.61, 0.42, 0.27, weak 3.33, 2.45, 1.22, strong 11.4, 8.7, 5.1 "
        "(4x4 horizontal quadrats, median over seeds 5001-5030, gamma 0.06, 0.10, 0.15); m2 points equal the shape-block points and m2 seg equal n1 frozen_seg, vfh_seg, apf_seg. Caption: 'two' became 'three'. "
        "Planned regeneration check: tab_layouts.tex must equal the hand-edited file byte for byte (strong rows 0.911/0.789/0.909/0.858/0.600, 0.853/0.656/0.851/0.764/0.409, 0.782/0.556/0.778/0.651/0.222 at 14.6 m and 0.829/0.651/0.827/0.689/0.498, 0.702/0.498/0.702/0.491/0.298, 0.587/0.353/0.578/0.324/0.173 at 30 m).")


def _parse_md_astar():
    txt = (V / "r10_hybrid_astar_result_2026-11-19.md").read_text(encoding="utf-8")
    cert = {}
    for m in re.finditer(r"^\|\s*(0\.\d+)\s*\|\s*(\d+)\s*/\s*(\d+)\s*\|", txt, re.M):
        cert[float(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    meth = {}
    for m in re.finditer(r"^\|\s*(KMPL|VFH\+|Surface-distance APF)\s*\|\s*(\d+) / (\d+) = [\d.]+ \(\d+\)\s*\|\s*(\d+) / (\d+) = [\d.]+ \(\d+\)\s*\|", txt, re.M):
        meth[m.group(1)] = {0.15: (int(m.group(2)), int(m.group(3))), 0.20: (int(m.group(4)), int(m.group(5)))}
    return cert, meth


def tab_astar():
    A = jload(CONF / "diag_astar_R30.json")["rows"]
    assert len(A) == 900
    cert_md, meth_md = _parse_md_astar()
    assert set(cert_md) == {0.15, 0.20} and len(meth_md) == 3, (cert_md, meth_md)
    certset = {(round(r["gamma"], 3), r["seed"], r["uav"]) for r in A if r["mission_set"] == "inside" and r["certified"]}
    allset = {(round(r["gamma"], 3), r["seed"], r["uav"]) for r in A if r["mission_set"] == "inside"}
    assert len(allset) == 900
    mdir = {"KMPL": "conf_eval_kmpl/records/conf-eval__kmpl__frozen__R30__{g}__{s}__inside.json",
            "VFH+": "conf_eval_vfh_turn/records/conf-eval__vfh3d__*__R30__{g}__{s}__inside.json",
            "SURF": "conf_eval_surface/records/conf-eval__surface-apf__*__R30__{g}__{s}__inside.json"}
    res = {}
    for g, gs in ((0.15, "0.15"), (0.20, "0.2")):
        c = sum(1 for k in certset if abs(k[0] - g) < 1e-6)
        assert c == cert_md[g][0], (g, c, cert_md[g])
        assert sum(1 for k in allset if abs(k[0] - g) < 1e-6) == cert_md[g][1] == 450
        res[g] = {"cert": (c, 450)}
        for name, pat in (("KMPL", mdir["KMPL"]), ("VFH+", mdir["VFH+"]), ("Surface-distance APF", mdir["SURF"])):
            failed = certified = 0
            for s in range(5001, 5031):
                files = glob.glob(str(CONF / pat.format(g=gs, s=s)))
                assert len(files) == 1, (name, g, s, files)
                rec = jload(files[0])["result"]
                assert rec["gamma"] == g and rec["seed"] == s and rec["dyn"] == "R30" and rec["mission_set"] == "inside" and rec["n_uav"] == 15
                for o in rec["outcomes"]:
                    if not o["reached_first_contact"]:
                        failed += 1
                        certified += (round(g, 3), s, o["uav"]) in certset
            res[g][name] = (certified, failed)
    md_names = {"KMPL": "KMPL", "VFH+": "VFH+", "Surface-distance APF": [k for k in meth_md if k not in ("KMPL", "VFH+")][0]}
    for name in ("KMPL", "VFH+", "Surface-distance APF"):
        for g in (0.15, 0.20):
            assert res[g][name] == meth_md[md_names[name]][g], (name, g, res[g][name], meth_md[md_names[name]][g])
    AS = vload("r15_astar_summary_2026-11-21.json")
    assert AS["not_available"] == [] and len(AS["rows"]) == 6
    key = {"KMPL": "KMPL", "VFH+": "VFH+", "Surface-distance APF": "surface_APF"}
    for g in (0.15, 0.20):
        q = pick(AS["rows"], dyn="R30", gamma=g)
        assert (q["certified"], q["missions"]) == res[g]["cert"]
        for n_ in key:
            assert (q["by_method"][key[n_]]["failed_with_certified_path"], q["by_method"][key[n_]]["failed"]) == res[g][n_]
    st = {(c_["dyn"], round(c_["gamma"], 3)): c_ for c_ in vload("r13_start_contacts_2026-11-21.json")["cells"]}
    out = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
           r"$R_{\min}$ (m) & $\gamma$ & \shortstack{Missions with\\a certified path} & KMPL & VFH+ & \shortstack{Surface-distance\\APF} & "
           r"\shortstack{Uncertified, all five\\in contact within 2 s} & \shortstack{Uncertified,\\KMPL reached} \\", r"\midrule"]
    seg_counts = []
    for i, (d, lab) in enumerate([("R30", "30"), ("R15", "14.6"), ("R7.5", "7.5")]):
        for g in (0.15, 0.20):
            q = pick(AS["rows"], dyn=d, gamma=g)
            assert q["missions"] == 450 and q["certified"] + q["uncertified"] == 450
            assert q["uncertified_all_five_contact_within_2s"] <= q["uncertified"] and q["uncertified_kmpl_reached"] <= q["uncertified"]
            assert q["uncertified_all_five_contact_within_2s"] <= st[(d, round(g, 3))]["count"]["20"]
            assert all(q["by_method"][key[n_]]["failed_with_certified_path"] <= q["by_method"][key[n_]]["failed"] for n_ in key)
            seg_counts.append(q["certified_segment_contact_free"])
            out.append((lab if g == 0.15 else "") + f" & {g:.2f} & {q['certified']}/{q['missions']} & " + " & ".join(
                f"{q['by_method'][key[n_]]['failed_with_certified_path']}/{q['by_method'][key[n_]]['failed']}" for n_ in key)
                + f" & {q['uncertified_all_five_contact_within_2s']}/{q['uncertified']} & {q['uncertified_kmpl_reached']}/{q['uncertified']} \\\\")
        if i < 2:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert seg_counts[:2] == [309, 264]
    cap = (r"Post hoc Hybrid A* path check with the dynamics and initial velocities of the evaluation (450 single-UAV missions per cell). "
           r"A mission without a certified path is undetermined, not infeasible.")
    foot = (r"For each method, the entry is the number of its failed missions (no contact-free reach, sampled rule) that have a certified path, "
            r"out of all its failed missions. The last two columns count, out of the uncertified missions of the cell, those in which all five methods of Table~\ref{tab:main} "
            r"made an obstacle contact within the first 2 s and those that KMPL reached. "
            rf"Of the certified paths, {seg_counts[0]} and {seg_counts[1]} at 30 m, {seg_counts[2]} and {seg_counts[3]} at 14.6 m and {seg_counts[4]} and {seg_counts[5]} at 7.5 m "
            r"are also contact-free under the segment rule (densities 0.15 and 0.20). "
            r"The holonomic model was not checked because the search primitives are built for the turn-constrained models.")
    write_tex("astar", table_env("tab:astar", cap, out, foot, size=r"\fontsize{7.5}{9}\selectfont", tabcolsep="2.4pt"))
    PROV["tab_astar"] = (
        "Table 11 (tab:astar). Counts recomputed by script and compared with the numbers printed in r10_hybrid_astar_result_2026-11-19.md. Certified paths: "
        "<runs>/confirm/diag_astar_R30.json rows[] (900 rows, certified == true, grouped by gamma; 348/450 and 306/450). Failed missions per method: "
        "per-UAV outcomes of the evaluation records conf_eval_kmpl, conf_eval_vfh_turn, conf_eval_surface (R30, inside, gamma 0.15 and 0.20, seeds 5001-5030, "
        "failed = reached_first_contact == false), matched to the A* rows by (gamma, seed, uav). Assertions: 900 A* rows; 450 per density; one record file per seed; every "
        "(certified, failed) pair equals the md table: " + "; ".join(
            f"g{g:.2f} {n}: {res[g][n][0]}/{res[g][n][1]}" for g in (0.15, 0.20) for n in ("KMPL", "VFH+", "Surface-distance APF"))
        + '. Status files were not opened. ROWS FOR 14.6 AND 7.5 m : 11_validation/r15_astar_summary_2026-11-21.json (script r15_astar_summary.py; six rows R30, R15, R7.5 at gamma 0.15 and 0.20; fields certified, by_method failed and failed_with_certified_path, uncertified_all_five_contact_within_2s, uncertified_kmpl_reached, certified_segment_contact_free; neither new search reached the cutoff). Assertions: 6 rows, none missing; the two 30 m rows equal the recount above; certified + uncertified = 450; the 2 s counts are subsets of the launch-contact counts of r13_start_contacts; segment-rule certified counts at 30 m are 309 and 264. Segment-rule certified counts, printed in the note only: ' + ", ".join(str(c_) for c_ in seg_counts) + " (30 m 0.15, 0.20; 14.6 m 0.15, 0.20; 7.5 m 0.15, 0.20). The note says that the holonomic model was not checked.")


def tab_threshold():
    t5 = T["T5_threshold"]
    SEG = vload("r13_segment_thresholds_2026-11-21.json")
    assert SEG["densities"] == [0.06, 0.08, 0.10, 0.15, 0.20] and len(SEG["rows"]) == 3 * 4 * 5
    taus = [0.40, 0.45, 0.50, 0.55, 0.60]
    out = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
           r"$R_{\min}$ (m) & $\tau$ & KMPL & \shortstack{KMPL,\\segment rule} & VFH+ & \shortstack{Surface-distance\\APF} \\", r"\midrule"]
    n, partial, seg_partial = 0, [], []

    def cell(c, below_key):
        if c["share_%s" % below_key] == 0 and False:
            pass
        if math.isinf(c["point"]):
            return r"$>0.20$"
        if c["point"] < 0:
            return r"$<0.06$"
        assert c["ci95_finite"] is not None
        if c["share_above_020"] == 0:
            return f"{c['point']:.3f} " + ci(*c["ci95_finite"])
        return f"{c['point']:.3f} ({c['share_above_020'] * 100:.1f}\\% $>0.20$)"

    for i, (d, lab) in enumerate(DYN):
        for j, tau in enumerate(taus):
            cells = []
            for arm in ("kmpl", "vfh", "surface_apf"):
                c = [r for r in t5 if r["arm"] == arm and r["dyn"] == d and abs(r["tau"] - tau) < EPS]
                assert len(c) == 1
                c = c[0]
                assert c["share_below_at_0"] == 0.0
                cells.append(cell(c, "below_at_0"))
                if not math.isinf(c["point"]) and c["share_above_020"] > 0:
                    partial.append((arm, d, tau, c["share_above_020"]))
                if arm == "kmpl":
                    sg_ = [r for r in SEG["rows"] if r["arm"] == "kmpl" and r["dyn"] == d and abs(r["tau"] - tau) < EPS]
                    assert len(sg_) == 1
                    sg_ = sg_[0]
                    assert sg_["share_below_at_first"] == 0.0
                    cells.append(cell(sg_, "below_at_first"))
                    if not math.isinf(sg_["point"]) and sg_["share_above_020"] > 0:
                        seg_partial.append((d, tau, sg_["share_above_020"]))
            out.append((lab if j == 0 else "") + f" & {tau:.2f} & " + " & ".join(cells) + r" \\")
            n += 1
        if i < len(DYN) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 20 and len(t5) == 100
    ref = {("R30", .40): .145, ("R30", .45): .132, ("R30", .50): .120, ("R30", .55): .107, ("R30", .60): .093, ("R15", .50): .199, ("R15", .55): .179, ("R15", .60): .158,
           ("holo", .50): .199, ("holo", .55): .176, ("holo", .60): .153}
    for (d, tau), v in ref.items():
        r_ = [x for x in SEG["rows"] if x["arm"] == "kmpl" and x["dyn"] == d and abs(x["tau"] - tau) < EPS][0]
        assert abs(r_["point"] - v) < 6e-4, (d, tau, r_["point"], v)
    assert all(math.isinf([x for x in SEG["rows"] if x["arm"] == "kmpl" and x["dyn"] == "R7.5" and abs(x["tau"] - t) < EPS][0]["point"]) for t in taus)
    chg = {}
    for arm in ("vfh", "surface_apf"):
        ch = []
        for r_ in SEG["rows"]:
            if r_["arm"] != arm:
                continue
            c = [x for x in t5 if x["arm"] == arm and x["dyn"] == r_["dyn"] and abs(x["tau"] - r_["tau"]) < EPS][0]
            if math.isfinite(r_["point"]) and r_["point"] >= 0 and math.isfinite(c["point"]):
                ch.append((abs(r_["point"] - c["point"]), r_["dyn"], r_["tau"]))
        chg[arm] = (max(ch) if ch else None, sum(1 for r_ in SEG["rows"] if r_["arm"] == arm and r_["point"] == -1.0))
    cap = (r"Density at which mean contact-free reach falls to the threshold $\tau$, by linear interpolation between tested densities (inside missions; post hoc).")
    foot = (r"Sampled rule unless stated. Brackets give 95\% bootstrap intervals over seeds; where some resamples do not cross within the tested range, their share (percentage of resamples above 0.20) is given in parentheses instead. "
            r"The curves include the missions in which every method made contact within 2 s of the start (Section~\ref{subsec:main-results}). "
            r"The segment rule was re-evaluated only at densities 0.06--0.20, so its column interpolates within that range.")
    write_tex("threshold", table_env("tab:threshold", cap, out, foot, size=r"\fontsize{7}{8.4}\selectfont", tabcolsep="1.6pt"))
    kseg = {(r_["dyn"], r_["tau"]): r_["point"] for r_ in SEG["rows"] if r_["arm"] == "kmpl"}
    vseg = {(r_["dyn"], r_["tau"]): r_["point"] for r_ in SEG["rows"] if r_["arm"] == "vfh"}
    PROV["tab_threshold"] = (
        "Table 12/11 (tab:threshold). Sampled-rule columns: r10_revision_tables_2026-11-19.json T5_threshold (100 rows; arms kmpl, vfh, surface_apf). Cell rule: point infinite -> '>0.20'; "
        "point finite and share_above_020 == 0 -> point [ci95_finite]; point finite and share_above_020 > 0 -> point with the share of resamples above 0.20 in parentheses, no interval. Partial-resample cells: "
        + (", ".join(f"{a} {d} tau {t:g} ({s * 100:.1f}%)" for a, d, t, s in partial) or "none")
        + ". New column 'KMPL, segment rule': per-seed reach_nc_continuous of confirm/diag_contact_check.json (1800 episodes, no mismatches), same construction as the sampled-rule table (first density below tau, linear interpolation, percentile bootstrap 10000 over seeds, rng [20261117, 3500+k]) on the five densities 0.06, 0.08, 0.10, 0.15, 0.20 only. KMPL segment-rule crossings at 30 m, tau 0.40-0.60: " + ", ".join(f"{kseg[('R30', t)]:.3f}" for t in taus) + "; at 14.6 m tau 0.50, 0.55, 0.60: " + ", ".join(f"{kseg[('R15', t)]:.3f}" for t in taus[2:])
        + "; holonomic: " + ", ".join(f"{kseg[('holo', t)]:.3f}" for t in taus[2:]) + ''
        + (", ".join(f"{d} tau {t:g} ({s * 100:.1f}%)" for d, t, s in seg_partial) or "none")
        + ". VFH+ segment-rule crossings at 30 m, tau 0.40-0.60: " + ", ".join(f"{vseg[('R30', t)]:.3f}" for t in taus) + "; 14.6 m tau 0.55, 0.60: " + ", ".join(f"{vseg[('R15', t)]:.3f}" for t in taus[3:])
        + f". Largest change of a crossing between the two rules where finite under both: VFH+ {chg['vfh'][0][0]:.3f} ({chg['vfh'][0][1]}, tau {chg['vfh'][0][2]:g}), surface APF {chg['surface_apf'][0][0]:.3f} ({chg['surface_apf'][0][1]}, tau {chg['surface_apf'][0][2]:g}); "
        f"cells already below tau at 0.06 under the segment rule (crossing not determinable, '<0.06'): VFH+ {chg['vfh'][1]}, surface APF {chg['surface_apf'][1]} of 20 each.")


def tab_pair():
    rows = PAIR["T6_fc"]
    assert len(rows) == 12
    assert PAIR["episodes_replayed"] == 1800 and PAIR["episodes_identical_to_record"] == 1800 and PAIR["not_identical"] == []
    assert len(PAIR["old_rule_reproduces_T6"]) == 12 and all(x["identical_to_T6"] for x in PAIR["old_rule_reproduces_T6"])
    assert PAIR["n_boot"] == 10000 and PAIR["rng_seed"] == 20261117 and PAIR["gammas"] == [0.06, 0.08, 0.1, 0.15, 0.2]
    out = [r"\begin{tabular}{@{}llrrrc@{}}", r"\toprule",
           r"Method & $R_{\min}$ (m) & \shortstack{Contact\\episodes} & \shortstack{Contact\\steps} & \shortstack{Pair\\exposure (s)} & \shortstack{Episodes per\\1000 s [95\% CI]} \\", r"\midrule"]
    for mi, (m, lab) in enumerate([("kmpl", "KMPL"), ("vfh3d", "VFH+"), ("surface_apf", "Surface-distance APF")]):
        for j, (d, dl) in enumerate(DYN):
            r = pick(rows, method=m, dyn=d)
            assert abs(sum(v["exposure_s"] for v in r["by_gamma"].values()) - r["exposure_s"]) < 1e-3
            assert sum(v["episodes"] for v in r["by_gamma"].values()) == r["episodes"]
            assert sorted(r["by_gamma"]) == ["0.06", "0.08", "0.1", "0.15", "0.2"]
            out.append((lab if j == 0 else "") + f" & {dl} & {r['episodes']} & {r['contact_steps_point']} & {r['exposure_s']:,.0f} & "
                       + val_ci(r["rate_per_1000s"], r["ci95"]) + r" \\")
        if mi < 2:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    cap = (r"Inter-UAV contacts at densities 0.06--0.20 (inside missions), counted up to the first obstacle contact of either UAV of a pair: distinct contact episodes and the rate per 1000 s during which both UAVs of a pair were active. "
           r"The normalization by exposure time is post hoc.")
    write_tex("pair", table_env("tab:pair", cap, out))
    PROV["tab_pair"] = (
        "CORRECTED SOURCE (counted up to the first obstacle contact of either UAV of a pair): 11_validation/r13_pair_contacts_fc_2026-11-21.json T6_fc (12 rows; script r13_pair_contacts_fc.py; same keys as the former T6_pair_contacts block). "
        "Assertions added: 1800 episodes replayed and identical to the stored records, no mismatch, the old counting rule reproduces the former T6 in all 12 rows (identical_to_T6), n_boot 10000, rng 20261117, gammas 0.06-0.20. "
        "Planned regeneration check: the regenerated tab_pair.tex must equal the hand-edited file (values and the caption with the first-contact clause). The former T6_pair_contacts values (episodes 23, 23, 18, 19 for KMPL etc.) are no longer printed. "
        "Table 13 (tab:pair). Source: r10_revision_tables_2026-11-19.json T6_pair_contacts (12 rows; episodes, contact_steps_point, exposure_s, rate_per_1000s, ci95) is replaced by T6_fc with identical structure. Exposure printed as integer seconds "
        "with a thousands comma ('{,}' not used; the comma is a plain separator). Rate and interval 3 decimals as stored (seed bootstrap). Assertions: 12 rows; by_gamma covers exactly gamma 0.06, 0.08, 0.10, 0.15, 0.20; "
        "by_gamma episodes sum to episodes and by_gamma exposure sums to exposure_s.")


def tab_timing():
    rows = T["T7_timing"]
    assert len(rows) == 33
    TM = vload("r13_dwa_timing_2026-11-21.json")
    comb = TM["combined"]
    assert len(comb) == 11 and all(len(c["repeats"]) == 3 for c in comb)
    assert all(r["includes_decisions_after_first_contact"] for r in TM["T7_rows"])
    cells = [("R15", 0.1), ("R15", 0.2), ("R30", 0.15), ("R30", 0.03)]
    meths = [("kmpl", "KMPL"), ("surface_apf", "Surface-distance APF"), ("vfh3d", "VFH+"), ("dwa", "DWA with speed sampling"), ("kmpl_k75", "KMPL with 75 directions")]
    light = ["light_rep1", "light_rep2", "light_rep3"]
    plan = jload(CONF / "conf_eval_dwa_s2_plan.json")
    s2ids = {(st["dyn"][0], st["gamma"][0]): st["cfgs"][0]["cfg_id"] for st in plan["stages"] if st["method"] == "dwa"}
    s1plan = jload(CONF / "conf_eval_dwa_s1_plan.json")
    s1ids = {(st["dyn"][0], st["gamma"][0]): st["cfgs"][0]["cfg_id"] for st in s1plan["stages"] if st["method"] == "dwa"}

    def fmt(lo, hi, kind):
        if kind == "ms":
            f = (lambda x: f"{x:.2f}") if hi < 10 else (lambda x: f"{x:.1f}")
        else:
            f = lambda x: f"{x * 100:.2f}"
        a_, b_ = f(lo), f(hi)
        return a_ if a_ == b_ else f"{a_}--{b_}"

    out = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
           r"Method & $R_{\min}$ (m), $\gamma$ & Median (ms) & 95th percentile (ms) & Share above 100 ms (\%) \\", r"\midrule"]
    allload, used_new, medians_dwa, shares_dwa, p95_dwa, medians_k75 = [], [], [], [], [], []
    for mi, (m, lab) in enumerate(meths):
        for j, (d, g) in enumerate(cells):
            c = [x for x in comb if x["method"] == m and x["dyn"] == d and abs(x["gamma"] - g) < EPS]
            if c:
                assert len(c) == 1
                c = c[0]
                if m == "dwa":
                    rk = (d, g) if (d, g) in s2ids else ("R30", 0.15)
                    assert c["cfg_id"] == s2ids[rk] and c["cfg_id"] != s1ids[rk]
                    medians_dwa.append(c["median_ms"]); shares_dwa.append(c["frac_over_100ms_range"][1]); p95_dwa.append(c["p95_ms_range"])
                if m == "kmpl_k75":
                    medians_k75.append(c["median_ms_range"])
                allload += c["load_before"] + c["load_after"]
                used_new.append((m, d, g))
                cellv = [fmt(*c["median_ms_range"], "ms"), fmt(*c["p95_ms_range"], "ms"), fmt(*c["frac_over_100ms_range"], "frac")]
            else:
                assert m in ("kmpl", "surface_apf", "vfh3d") and (d, g) != ("R30", 0.03), (m, d, g)
                rr = [r for r in rows if r["method"] == m and r["dyn"] == d and abs(r["gamma"] - g) < EPS and r["run"] in light]
                assert len(rr) == 3, (m, d, g, len(rr))
                allload += [x["load_before"] for x in rr] + [x["load_after"] for x in rr]
                v = lambda k: (min(x[k] for x in rr), max(x[k] for x in rr))
                cellv = [fmt(*v("median_ms"), "ms"), fmt(*v("p95_ms"), "ms"), fmt(*v("frac_over_100ms"), "frac")]
            out.append((lab if j == 0 else "") + f" & {DYN_LAB[d]}, {gfmt(g)} & " + " & ".join(cellv) + r" \\")
        if mi < len(meths) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert len(used_new) == 11
    lo, hi = min(allload), max(allload)
    assert hi < 10.0
    cap = (r"Computation time per decision on the desktop computer of Table~\ref{tab:sim-setup} (single process), in three cells of the rollout-variant set "
           r"($R_{\min}=14.6$ m at densities 0.10 and 0.20, 30 m at 0.15) and one low-density cell ($R_{\min}=30$ m, $\gamma=0.03$).")
    foot = (r"Ranges are minimum--maximum over three repeated runs. "
            rf"Background CPU load was below 10\% before and after each run (recorded {lo:.1f}--{hi:.1f}\%). "
            r"Decisions of a UAV after its first obstacle contact, made while the simulator keeps it in flight, are included.")
    write_tex("timing", table_env("tab:timing", cap, out, foot))
    PROV["tab_timing"] = (
        "Table 14 (tab:timing), rebuilt from three repeats . Sources: 11_validation/r13_dwa_timing_2026-11-21.json 'combined' (11 entries, each with three repeats: DWA with speed sampling and KMPL with 75 directions in the four cells, KMPL, surface APF and VFH+ at R30 gamma 0.03; "
        "ranges = min-max of the per-repeat median, 95th percentile and share above 100 ms) and, for KMPL, surface APF and VFH+ in the three dense cells, r10_revision_tables_2026-11-19.json T7_timing runs light_rep1..3 (33 rows). "
        "Cells 14.6 m gamma 0.10 and 0.20, 30 m gamma 0.15, plus 30 m gamma 0.03; 5 methods x 4 cells = 20 rows. Medians and 95th percentiles with 2 decimals below 10 ms and 1 decimal otherwise; share in percent with 2 decimals. "
        "Assertions: 11 combined entries with three repeats each; every T7_rows entry of the new file includes decisions after the first obstacle contact; the DWA cfg_id equals the speed-sampling (s2) evaluation plan and differs from the fixed-speed (s1) one in the three evaluated cells (R30 gamma 0.03 has no evaluation plan: its configuration id equals that of the evaluated 30 m cells); the load of every run used is below 10%. "
        f"Recorded CPU load over all runs used: {lo:.1f}--{hi:.1f}%. The note says 'three repeated runs' for all rows and that decisions after the first obstacle contact are included. The earlier remark that the DWA run was timed in a separate session no longer applies. "
        "Numbers for the text: DWA medians (min-max over repeats) per cell " + "; ".join(f"{m_:.1f}" for m_ in medians_dwa) + " ms (median over repeats; range of the per-repeat medians in the table), share above 100 ms up to "
        + f"{max(shares_dwa) * 100:.2f}%; K75 medians per-repeat range " + "; ".join(f"{a_:.0f}--{b_:.0f}" for a_, b_ in medians_k75) + " ms.")


def tab_A_banks():
    plans = {"surface": jload(CONF / "conf_tune_surface_plan.json"), "center": jload(CONF / "conf_tune_center_wall_plan.json"),
             "vfht": jload(CONF / "conf_tune_vfh_turn_plan.json"), "vfhh": jload(CONF / "conf_tune_vfh_holo_plan.json"),
             "legacy": jload(CONF / "conf_tune_legacy_plan.json")}
    nset = {k: len(p["stages"][0]["cfgs"]) for k, p in plans.items()}
    assert nset == {"surface": 212, "center": 72, "vfht": 96, "vfhh": 48, "legacy": 18}, nset

    def edge(fn):
        d = vload(fn)
        ins = [r for r in d["rows"] if r["mission_set"] == "inside"]
        assert all(r["gamma"] > 0 and r["n_tied"] == 1 for r in ins)
        return len(ins), sum(1 for r in ins if r["open_edge"]), d["axes"]
    es, ec, evt, evh = (edge("r10_confirm_edge_surface.json"), edge("r10_confirm_edge_center_wall.json"),
                        edge("r10_confirm_edge_vfh_turn.json"), edge("r10_confirm_edge_vfh_holo.json"))
    cwd = vload("r10_confirm_edge_center_wall.json")
    etamax = max(cwd["axes"]["eta"])
    open_cw = sorted((r["dyn"], r["gamma"]) for r in cwd["rows"] if r["mission_set"] == "inside"
                     and (r["params"]["eta"] == etamax or abs(r["params"]["k_wall"] / r["params"]["eta"] - 4.0) < 1e-9))
    assert open_cw == sorted([("R7.5", 0.03), ("R7.5", 0.06), ("R30", 0.03)]), open_cw
    hh = [r["params"]["tau_high"] for fn in ("r10_confirm_edge_vfh_turn.json", "r10_confirm_edge_vfh_holo.json")
          for r in vload(fn)["rows"] if r["mission_set"] == "inside"]
    assert len(hh) == 28 and hh.count(0.8) == 7 and hh.count(0.1) == 7, (hh.count(0.8), hh.count(0.1))
    assert (es[0], es[1]) == (28, 8) and (ec[0], ec[1]) == (28, 2) and evt[1] == 0 and evh[1] == 0 and evt[0] + evh[0] == 28
    sed = vload("r10_confirm_edge_surface.json")
    ins_s = [r for r in sed["rows"] if r["mission_set"] == "inside"]
    out_s = [r for r in sed["rows"] if r["mission_set"] == "outside"]
    assert len(ins_s) == 28 and all(r["params"]["rho0"] == 20.5 for r in ins_s)
    rho_out = sum(1 for r in out_s if r["params"]["rho0"] == 20.5)
    assert len(out_s) == 12 and rho_out == 11, rho_out
    vt = [r for r in vload("r10_confirm_edge_vfh_turn.json")["rows"] if r["mission_set"] == "inside"]
    assert len(vt) == 21 and all(r["params"]["margin"] == 0.0 for r in vt)
    ax = plans["surface"]["bank_meta"]["axes"]
    LL = lambda xs: ", ".join(f"{x:g}" for x in xs)
    sa = (rf"$k_{{\mathrm{{rep}}}}$: {LL(ax['eta'])}; $\rho_0$: {LL(ax['rho0'])} m; $\kappa=k_{{\mathrm{{rot}}}}/k_{{\mathrm{{rep}}}}$: {LL(ax['kappa'])}; $k_{{\mathrm{{wall}}}}$: {LL(ax['k_wall'])} (factorial of 180 settings with $\kappa\leq16$ and $k_{{\mathrm{{wall}}}}\leq64$, plus 32 settings with $\kappa=64$ or $k_{{\mathrm{{wall}}}}=512$)")
    cx = ec[2]
    ca = rf"$\beta_{{\mathrm{{mult}}}}$: {LL(sorted({c['params']['eta'] / 2 for c in plans['center']['stages'][0]['cfgs']}))}; $d_{{\mathrm{{safe}}}}=\rho_0$: {LL(cx['rho0'])} m; $g_{{\mathrm{{w}}}}$: 0, 0.25, 1, 4"
    assert sorted({c['params']['k_wall'] / c['params']['eta'] for c in plans['center']['stages'][0]['cfgs']}) == [0.0, 0.25, 1.0, 4.0]
    assert len(ax['eta']) * len(ax['rho0']) * 4 * 3 == 180 and 180 + 32 == nset['surface']
    va = evt[2]
    mus = "; ".join("(" + ", ".join(f"{x:g}" for x in m) + ")" for m in va["mu"])
    vfa = (rf"$r_{{\mathrm{{add}}}}$: {LL(va['margin'])} m; $h_{{\mathrm{{high}}}}$: {LL(va['tau_high'])}; $r_h$: {LL(va['tau_ratio'])}; "
           rf"$(\mu_1,\mu_2,\mu_3)$: {mus}; turn mask: {', '.join(va['turn_mask'])} (holonomic: off only)")
    lg = sorted({(c["params"]["beta_mult"], c["params"]["d_safe"]) for c in plans["legacy"]["stages"][0]["cfgs"]})
    bm = sorted({a for a, _ in lg}); ds = sorted({b for _, b in lg})
    assert len(bm) * len(ds) == 18
    la = rf"$\beta_{{\mathrm{{mult}}}}$: {LL(bm)}; $d_{{\mathrm{{safe}}}}$: {LL(ds)} m"
    out = [r"\begin{tabularx}{\textwidth}{@{}>{\RaggedRight\arraybackslash}p{0.15\textwidth}>{\RaggedRight\arraybackslash}X>{\RaggedRight\arraybackslash}p{0.09\textwidth}>{\RaggedRight\arraybackslash}p{0.12\textwidth}@{}}",
           r"\toprule", r"Method & Setting axes and values & Settings & Inside cells with a selected setting at an open end \\", r"\midrule",
           f"Surface-distance APF & {sa} & {nset['surface']} & {es[1]} of {es[0]} \\\\",
           r"\addlinespace",
           f"Center-distance APF with wall term & {ca} & {nset['center']} & {len(open_cw)} of {ec[0]} \\\\",
           r"\addlinespace",
           f"VFH+ & {vfa} & {nset['vfht']} ({nset['vfhh']} holonomic) & {evt[1] + evh[1]} of {evt[0] + evh[0]} ($r_{{\\mathrm{{add}}}}$) \\\\",
           r"\addlinespace",
           f"Center-distance APF without wall term & {la} & {nset['legacy']} & not assessed \\\\",
           r"\bottomrule", r"\end{tabularx}"]
    cap = (r"Setting ranges of the reactive methods and the number of inside cells whose selected setting lay at an open end of a range.")
    foot = (r"Cells are the four dynamics models at densities 0.03--0.20 (seven densities); no selection was tied on the tuning seeds in any of these cells. "
            r"The upper end of $\rho_0$ (20.5 m) is the sensing limit and is not counted as open, although it was selected in all 28 cells. "
            r"The VFH+ threshold $h_{\mathrm{high}}$ was selected at its largest value (0.8) in seven of the 28 cells and at its smallest value (0.1) in seven; its range was not extended. The enlargement margin $r_{\mathrm{add}}$ was selected at 0 in all 21 turn-constrained cells.")
    write_tex("A_banks", table_env("tab:A-banks", cap, out, foot))
    PROV["tab_A_banks"] = (
        '')


def _perm_p(d, n_perm=200000, seed=20261117):
    """One-sided sign-flip permutation p for mean(d) > 0 (same construction as the judge scripts: (count >= obs + 1)/(n_perm + 1))."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    obs = d.mean()
    cnt = 0
    for _ in range(n_perm // 20000):
        s = rng.choice([-1.0, 1.0], size=(20000, d.size))
        cnt += int(((s * d).mean(axis=1) >= obs - 1e-12).sum())
    return (cnt + 1) / (n_perm + 1)


def tab_A_edge():
    sel = jload(CONF / "r5_2" / "r5_2_select.json")
    md = (V / "r10_r5_2_result_2026-11-19.md").read_text(encoding="utf-8")
    mdrows = {}
    for m in re.finditer(r"^\|\s*(\S+)\s+γ([\d.]+)\s*\|\s*(\S+)\s*\|\s*(\S+) -> (\S+)(?:\s*\([^)]*\))?\s*\|\s*(\d+) -> (\d+)\s*\|\s*([\d.]+) -> ([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+\-][\d.]+)\s*\|", md, re.M):
        mdrows[(m.group(1), float(m.group(2)))] = dict(axis=m.group(3), old=float(m.group(4)), new=float(m.group(5)), tun_old=int(m.group(6)), tun_new=int(m.group(7)),
                                                      apf_old=float(m.group(8)), apf_new=float(m.group(9)), kmpl=float(m.group(10)), vfh=float(m.group(11)), diff=float(m.group(12)))
    assert len(mdrows) == 8 and len(sel) == 8
    t2 = T["T2_main_inside"]

    def per_seed(pattern):
        vals = []
        for s in range(5001, 5031):
            fs = glob.glob(pattern.format(s=s))
            assert len(fs) == 1, (pattern, s, fs)
            r = jload(fs[0])["result"]
            assert r["n_uav"] == 15
            vals.append(r["reached_first_contact_count"] / r["n_uav"])
        return np.array(vals)

    out = [r"\begin{tabular}{@{}llllllcl@{}}", r"\toprule",
           r"$R_{\min}$ (m) & $\gamma$ & Setting & \shortstack{Selected\\value} & \shortstack{Tuning\\reach} & \shortstack{Reach of\\the method} & KMPL & \shortstack{KMPL $-$ method\\and 95\% CI} \\", r"\midrule",
           r"\multicolumn{8}{@{}l}{\textit{Surface-distance APF}} \\"]
    order = sorted(mdrows, key=lambda k: ([d for d, _ in DYN].index(k[0]), k[1]))
    ps, diffs = [], []
    new_edge = []
    for (d, g) in order:
        key = f"{d}|{g:g}"
        s = sel[key]
        m = mdrows[(d, g)]
        assert s["axis"] == m["axis"] and abs(s["old_value"] - m["old"]) < EPS and abs(s["new_value"] - m["new"]) < EPS
        assert s["old_reached"] == m["tun_old"] and s["new_reached"] == m["tun_new"] and s["uavs"] == 150
        tr = pick(t2, dyn=d, gamma=g)
        assert abs(tr["surface_apf"] - m["apf_old"]) < 6e-4 and abs(tr["kmpl"] - m["kmpl"]) < 6e-4 and abs(tr["vfh"] - m["vfh"]) < 6e-4
        gs = f"{g:g}"
        a_new = per_seed(str(CONF / "r5_2" / "r5_2_eval" / "records" / f"r5-2-eval__surface-apf__*__{d}__{gs}__{{s}}__inside.json").replace("{s}", "{s}"))
        k = per_seed(str(CONF / "conf_eval_kmpl" / "records" / f"conf-eval__kmpl__frozen__{d}__{gs}__{{s}}__inside.json"))
        assert abs(a_new.mean() - m["apf_new"]) < 6e-4, (d, g, a_new.mean(), m["apf_new"])
        assert abs(k.mean() - tr["kmpl"]) < 1e-9
        dd = k - a_new
        assert abs(dd.mean() - m["diff"]) < 6e-4
        ps.append(_perm_p(dd))
        diffs.append(dd.mean())
        axis_sym = {"kappa": r"$\kappa$", "k_wall": r"$k_{\mathrm{wall}}$"}[s["axis"]]
        mark = "$^{a}$" if s["at_new_edge"] else ""
        if s["at_new_edge"]:
            new_edge.append((d, g))
        same_sel = abs(s["old_value"] - s["new_value"]) < EPS
        sel_txt = f"{s['old_value']:g} $\\to$ {s['new_value']:g}{mark}" if not same_sel else f"{s['old_value']:g} (kept)"
        out.append(f"{DYN_LAB[d]} & {gfmt(g)} & {axis_sym} & {sel_txt} & {s['old_reached']} $\\to$ {s['new_reached']} & {tr['surface_apf']:.3f} $\\to$ {a_new.mean():.3f} & {tr['kmpl']:.3f} & {sg(dd.mean())} \\\\")
    assert HEXT["n_cells"] == 14 and len(HEXT["rows"]) == 14 and HEXT["n_changed"] == 4 and HEXT["n_unchanged"] == 10
    assert HEXT["n_perm"] == 200000 and HEXT["n_boot"] == 10000 and HEXT["rng_seed"] == 20261117
    hrows = sorted(HEXT["rows"], key=lambda r_: ([d_ for d_, _ in DYN].index(r_["dyn"]), r_["gamma"]))
    out.append(r"\midrule")
    out.append(r"\multicolumn{8}{@{}l}{\textit{VFH+}} \\")
    ev_ch, n_rej, hmark = [], 0, []
    for q in hrows:
        tq = pick(t2, dyn=q["dyn"], gamma=q["gamma"])
        same(q["eval_kmpl"], tq["kmpl"], f"HEXT/T2 kmpl {q['dyn']} {q['gamma']}")
        same(q["eval_vfh_before"], tq["vfh"], f"HEXT/T2 vfh before {q['dyn']} {q['gamma']}")
        assert q["tune_uavs"] == 150 and abs(q["eval_kmpl"] - q["eval_vfh_after"] - q["diff_kmpl_minus_vfh_after"]) < 1e-9
        assert q["side"] == ("up" if q["tau_high_before"] == 0.8 else "low") and q["changed"] == (q["tau_high_before"] != q["tau_high_after"])
        if not q["changed"]:
            assert q["eval_vfh_after"] == q["eval_vfh_before"] and q["tune_reached_after"] == q["tune_reached_before"]
        else:
            ev_ch.append(q["eval_vfh_after"] - q["eval_vfh_before"])
        n_rej += int(q["holm14_reject_at_0.05"])
        mk = "$^{b}$" if q["at_new_extreme"] else ""
        if q["at_new_extreme"]:
            hmark.append((q["dyn"], q["gamma"]))
        st = f"{q['tau_high_before']:g} $\\to$ {q['tau_high_after']:g}{mk}" if q["changed"] else f"{q['tau_high_before']:g} (kept)"
        out.append(f"{DYN_LAB[q['dyn']]} & {gfmt(q['gamma'])} & $h_{{\\mathrm{{high}}}}$ & {st} & {q['tune_reached_before']} $\\to$ {q['tune_reached_after']} & "
                   f"{q['eval_vfh_before']:.3f} $\\to$ {q['eval_vfh_after']:.3f} & {q['eval_kmpl']:.3f} & {val_ci(q['diff_kmpl_minus_vfh_after'], q['diff_ci95'], signed=True)} \\\\")
    c8 = pick(HEXT["rows"], dyn="R30", gamma=0.08)
    assert c8["changed"] and HEXT["cell_30m_0p08"]["diff_kmpl_minus_vfh_after"] == c8["diff_kmpl_minus_vfh_after"]
    assert hmark == [("R30", 0.2)] and n_rej == 8
    assert (round(min(ev_ch), 3), round(max(ev_ch), 3)) == (-0.016, 0.002), (min(ev_ch), max(ev_ch))
    assert sorted((q["dyn"], q["gamma"]) for q in HEXT["rows"] if q["changed"]) == sorted([("R7.5", 0.1), ("R30", 0.03), ("R30", 0.08), ("R30", 0.2)])
    out += [r"\bottomrule", r"\end{tabular}"]
    hp = holm(ps)
    assert max(hp) < 0.001, hp
    assert (round(min(diffs), 3), round(max(diffs), 3)) == (0.053, 0.527), (min(diffs), max(diffs))
    assert new_edge == [("holo", 0.06)]
    chg = [(d, g) for (d, g) in order if sel[f"{d}|{g:g}"]["changed"]]
    assert len(chg) == 3 and all(3 <= sel[f"{d}|{g:g}"]["new_reached"] - sel[f"{d}|{g:g}"]["old_reached"] <= 4 for d, g in chg)
    ev_delta = [mdrows[k]["apf_new"] - mdrows[k]["apf_old"] for k in chg]
    assert min(ev_delta) > -0.0155 and max(ev_delta) < -0.0015, ev_delta
    assert all(sel[f"{d}|{g:g}"]["axis"] == "k_wall" for d, g in chg)
    cap = (r"Re-selection after extending the range in the eight surface-distance APF cells and the 14 VFH+ cells with a selection at an end of a range (same tuning seeds and selection rule; post hoc).")
    foot = (r"Selected value, tuning reach (of 150 UAVs) and reach of the method are given before $\to$ after the extension; ``kept'' means that the setting did not change; "
            r"the last column is KMPL minus the method after the extension, with a 95\% interval for VFH+. "
            r"The difference KMPL minus surface-distance APF after the extension was positive in all eight cells (one-sided sign-flip permutation test, 200{,}000 resamples, Holm over the eight cells, "
            r"$p_{\mathrm{Holm}}<0.001$). Five cells kept the same setting after the extension; in the three cells with a changed $k_{\mathrm{wall}}$ the tuning reach rose by 3--4 of 150 UAVs "
            r"while the reach on the evaluation seeds fell by 0.002--0.015. $^{a}$The new selected value is again the upper end of the extended range; the extension was done once. "
            r"For VFH+, $h_{\mathrm{high}}\in\{0.9,1.2\}$ was added in the seven cells that had selected 0.8 and $\{0.05,0.02\}$ in the seven that had selected 0.1, all other settings over their full ranges. "
            rf"Ten cells kept their setting; in the four others the reach of VFH+ on the evaluation seeds changed by {num(min(ev_ch))} to {sg(max(ev_ch))}. "
            r"$^{b}$In one cell the new selected value is the new extreme 0.02; the extension was done once. "
            r"The VFH+ differences are for the sampled rule (one-sided sign-flip permutation test, Holm over the 14 cells, $p_{\mathrm{Holm}}<0.05$ in eight of them). "
            rf"At $R_{{\min}}=30$ m and $\gamma=0.08$ the difference was {c8['diff_kmpl_minus_vfh_after']:.3f} {ci(*c8['diff_ci95'])} after the extension "
            rf"({c8['diff_kmpl_minus_vfh_upper_after']:.3f} {ci(*c8['diff_upper_ci95'])} with boundary exits counted as reaches when no contact preceded them).")
    write_tex("A_edge", table_env("tab:A-edge", cap, out, foot, size=r"\fontsize{7}{8.4}\selectfont", tabcolsep="1.8pt"))
    PROV["tab_A_edge"] = (
        "Table A2 (tab:A-edge). 8 rows. Sources: <runs>/confirm/r5_2/r5_2_select.json (axis, old_value, new_value, old_reached, new_reached, at_new_edge), the 8x30 evaluation records in confirm/r5_2/r5_2_eval/records "
        "(APF after, per-seed reached_first_contact_count/15), confirm/conf_eval_kmpl records (KMPL per seed), r10_revision_tables T2_main_inside (APF before, KMPL). The result markdown "
        "r10_r5_2_result_2026-11-19.md is the transcription of the same table and was parsed for cross-checking only. Assertions: 8 rows in md and json; axis and selected values, tuning reach (of 150) in md equal the json; "
        "T2 surface_apf/kmpl/vfh equal the md values within 0.0006; per-seed recomputed APF-after mean equals the md value within 0.0006; KMPL per-seed mean equals T2 exactly; recomputed KMPL - APF(after) equals the md difference within 0.0006. "
        f"Footnote p-value: recomputed one-sided sign-flip permutation (200000 resamples, rng 20261117, construction (count+1)/(n+1)) on the 30 paired seeds; raw p-values "
        + ", ".join(f"{p:.2g}" for p in ps) + "; Holm over 8: max " + f"{max(hp):.2g}" + " (< 0.001; the md reports 4e-05 as the Monte Carlo floor). The tuning-reach and evaluation-change statements in the footnote "
        "(+3 to +4 UAVs, 0.002-0.015 lower) are the md text; they equal the json/records: tuning reach changes " + ", ".join(f"{sel[f'{d}|{g:g}']['old_reached']}->{sel[f'{d}|{g:g}']['new_reached']}" for d, g in order)
        + '. VFH+ rows are described below. VFH+ ROWS : 14 rows from 11_validation/r15_vfh_hhigh_extension_2026-11-21.json (script r15_vfh_hhigh_extension.py; fields tau_high_before/after, tune_reached_before/after of 150, eval_vfh_before/after, eval_kmpl, diff_kmpl_minus_vfh_after with diff_ci95, p_greater, holm14_adjusted_p, diff_kmpl_minus_vfh_upper_after with diff_upper_ci95), sampled rule, one-sided sign-flip permutation 200000, bootstrap 10000, rng 20261117. Assertions: 14 cells, 4 changed and 10 unchanged; eval_kmpl and eval_vfh_before equal T2 (KMPL, VFH+) in every cell; difference = eval_kmpl - eval_vfh_after; unchanged cells have equal before and after values; changed cells are R7.5 0.10, R30 0.03, R30 0.08, R30 0.20; evaluation reach of the changed cells changes by -0.016 to +0.002; only R30 0.20 selected the new extreme (0.02); Holm(14) adjusted p < 0.05 in 8 cells (R7.5 0.20, R30 0.03/0.08/0.20, holonomic 0.06/0.08/0.10/0.20). R30 0.08: difference ' + f"{c8['diff_kmpl_minus_vfh_after']:.3f} {ci(*c8['diff_ci95'])}, raw p {c8['p_greater']:.1g}, Holm(14) {c8['holm14_adjusted_p']:.1g}; with boundary exits counted as reaches (exit = first_contact_step < 0 and boundary_failure) {c8['diff_kmpl_minus_vfh_upper_after']:.3f} {ci(*c8['diff_upper_ci95'])}. "
        "Record checks (done by hand, since the automatic first-record check of the run failed with an IndexError): evaluation record r15-h-eval__vfh3d__vfh3d-1f53c3024c__R30__0.03__5001__inside.json: sense_radius 30.0, max_steps 700, wall_mode arc, tau_high 0.05, key R30 / 0.03 / seed 5001 correct; "
        "tuning record conf-tune__vfh3d__vfh3d-02e4a50199__R30__0.03__3001__inside.json: sense_radius 30.0, max_steps 700, wall_mode arc, new value tau_high 0.02, key R30 / 0.03 / seed 3001 correct; 5760 tuning records (10 turn-constrained cells x 480 + 4 holonomic cells x 240) and 120 evaluation records (4 changed cells x 30 seeds).")


def tab_A_horizon():
    H = jload(RUNS / "r11" / "r11_h_summary.json")
    keys = ["R15_0.1", "R15_0.15", "R30_0.1", "R30_0.15"]
    assert list(H.keys()) == keys
    t2 = T["T2_main_inside"]
    assert len(H40["rows"]) == 4 and H40["n_boot"] == 10000
    two = lambda v, c: (r"\shortstack{" + sg(v) + r"\\{[}" + num(c[0]) + ", " + num(c[1]) + r"{]}}")
    out = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
           r"$R_{\min}$ (m) & $\gamma$ & $H=10$ & $H=20$ & $H=30$ & \shortstack{$H=30$,\\40 m sensing} & \shortstack{$H=10$ minus\\$H=20$ [95\% CI]} & \shortstack{$H=30$ minus\\$H=20$ [95\% CI]} & \shortstack{$H=30$ (40 m) minus\\$H=20$ [95\% CI]} \\", r"\midrule"]
    for k in keys:
        d, g = k.split("_")
        g = float(g)
        h = H[k]
        t = pick(t2, dyn=d, gamma=g)
        assert abs(h["H20"] - t["kmpl"]) < 6e-4, (k, h["H20"], t["kmpl"])
        assert abs(h["H10"] - h["H20"] - h["H10_diff"]) < 2.1e-3 and abs(h["H30"] - h["H20"] - h["H30_diff"]) < 2.1e-3
        x = pick(H40["rows"], dyn=d, gamma=g)
        assert abs(x["h20"] - h["H20"]) < 6e-4 and abs(x["h30_30m"] - h["H30"]) < 6e-4, (k, x["h20"], h["H20"], x["h30_30m"], h["H30"])
        same(x["h30_40m"] - x["h20"], x["diff_h30_40m_minus_h20"], f"H40 difference {k}")
        out.append(f"{DYN_LAB[d]} & {gfmt(g)} & {h['H10']:.3f} & {h['H20']:.3f} & {h['H30']:.3f} & {x['h30_40m']:.3f} & {two(h['H10_diff'], h['H10_ci'])} & {two(h['H30_diff'], h['H30_ci'])} & {two(x['diff_h30_40m_minus_h20'], x['ci95'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert [round(r_["diff_h30_40m_minus_h20"], 3) for r_ in H40["rows"]] == [-0.058, -0.073, -0.038, -0.007]
    assert [r_["excludes_zero"] for r_ in H40["rows"]] == [True, True, True, False]
    cap = r"Contact-free reach of KMPL for three horizons (inside missions, sampled rule, 30 seeds; 30 m sensing radius unless stated; post hoc)."
    foot = r"The reactive methods were not run with 40 m sensing, so the 40 m column is not used for comparisons between methods."
    write_tex("A_horizon", table_env("tab:A-horizon", cap, out, foot, size=r"\fontsize{7}{8.4}\selectfont", tabcolsep="1.8pt"))
    PROV["tab_A_horizon"] = (
        'Table A3 (tab:A-horizon). Source: <runs>/r11/r11_h_summary.json keys R15_0.1, R15_0.15, R30_0.1, R30_0.15: H10, H20, H30, H10_diff, H10_ci, H30_diff, H30_ci (stored with 3 decimals; the *_ms keys were not read into any output). Assertions: 4 cells; H20 equals the T2 KMPL mean of the same cell within 0.0006 (stored rounding); stored differences equal the difference of the stored means within 0.0021 (rounding of three stored 3-decimal numbers). Printed values are the stored 3-decimal values, not recomputed. NEW COLUMNS : 11_validation/r15_h40_2026-11-21.json (script r15_h40.py; KMPL with H = 30 and 40 m sensing, same four cells, 30 seeds): h30_40m, diff_h30_40m_minus_h20 with ci95 (seed bootstrap, 10000). Assertions: 4 rows; h20 and h30_30m equal the stored H20 and H30 of r11_h_summary within 0.0006; diff = h30_40m - h20; the printed differences are -0.058, -0.073, -0.038, -0.007 and only the last interval contains zero. Control (from the run, not printed): KMPL with H = 20 and 40 m sensing matched the stored H = 20 records in 450 of 450 UAVs (30 seeds, R30 gamma 0.15). The note says that the reactive methods were not run with 40 m sensing. Layout: 9 columns, type 7 pt, column padding 1.8 pt (compile check pending).')


def tab_A_rollout_diff():
    prim, sec = DWAJ["primary"], DWAJ["secondary"]
    assert len(prim) == 18 and len(sec) == 6
    hp = holm([r["p"] for r in prim])
    hs = holm([r["p"] for r in sec])
    hp_d = {(r["dyn"], r["gamma"], r["arm"]): a for r, a in zip(prim, hp)}
    hs_d = {(r["dyn"], r["gamma"]): a for r, a in zip(sec, hs)}
    arms = [("dwa_s1", "DWA with fixed speed $-$ KMPL"), ("dwa_s2", "DWA with speed sampling $-$ KMPL"), ("kmpl_k75", "KMPL with 75 directions $-$ KMPL")]
    out = [r"\begin{tabular}{@{}lllcc@{}}", r"\toprule", r"$R_{\min}$ (m) & $\gamma$ & Comparison & Difference [95\% CI] & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    n = 0
    for ci_, (d, g) in enumerate(CELLS6):
        for k, (a, lab) in enumerate(arms):
            r = pick(prim, dyn=d, gamma=g, arm=a)
            same(r["mean_diff"], r["arm_mean"] - r["kmpl"], f"primary diff {d} {g} {a}")
            out.append((DYN_LAB[d] if k == 0 else "") + (f" & {gfmt(g)}" if k == 0 else " &") + f" & {lab} & {val_ci(r['mean_diff'], r['ci95'], signed=True)} & {fp(hp_d[(d, g, a)])} \\\\")
            n += 1
        s = pick(sec, dyn=d, gamma=g)
        s2 = pick(prim, dyn=d, gamma=g, arm="dwa_s2")["arm_mean"]
        k75 = pick(prim, dyn=d, gamma=g, arm="kmpl_k75")["arm_mean"]
        same(s["s2_minus_k75"], s2 - k75, f"secondary diff {d} {g}")
        out.append(f" & & DWA with speed sampling $-$ 75 directions & {val_ci(s['s2_minus_k75'], s['ci95'], signed=True)} & {fp(hs_d[(d, g)])} \\\\")
        n += 1
        sp = pick(SPEED["rows"], dyn=d, gamma=g)
        same(sp["s2"], s2, f"speed contrast s2 mean {d} {g}")
        same(sp["s1"], pick(prim, dyn=d, gamma=g, arm="dwa_s1")["arm_mean"], f"speed contrast s1 mean {d} {g}")
        out.append(f" & & DWA with speed sampling $-$ DWA with fixed speed$^{{a}}$ & {val_ci(sp['diff'], sp['ci95'], signed=True)} & {fp(sp['p_holm'])} \\\\")
        n += 1
        if ci_ < len(CELLS6) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 30
    cap = (r"Paired differences from KMPL for the three rollout variants under the sampled rule, and the difference between speed sampling and the 75-direction grid "
           r"(two-sided sign-flip permutation test, Holm-adjusted).")
    foot = (r"Holm adjustment over the 18 comparisons with KMPL and, separately, over the six comparisons of speed sampling with the 75-direction grid. "
            r"$^{a}$The contrast between the two DWA variants was not in the analysis plan (post hoc; Holm adjustment over its six cells). "
            r"At $R_{\min}=14.6$ m and $\gamma=0.10$ the two variants also differ in their selected weights. "
            r"The speed-sampling variant uses 30 rollouts per decision and the fixed-speed variant 15, so this contrast also changes the number of rollouts.")
    assert [r['dyn'] + str(r['gamma']) for r in SPEED['rows'] if r['weights_differ']] == ['R150.1']
    write_tex("A_rollout_diff", table_env("tab:A-rollout-diff", cap, out, foot))
    PROV["tab_A_rollout_diff"] = (
        " additions (C13): sixth row per cell, DWA with speed sampling minus DWA with fixed speed, from 11_validation/r13_dwa_speed_contrast_2026-11-21.json (script r13_dwa_speed_contrast.py: evaluation records conf_eval_dwa_s1 and conf_eval_dwa_s2, seeds 5001-5030, two-sided sign-flip permutation 200000, bootstrap 10000, rng stream [20261117, 1010, cell, j], Holm over its own six cells; the weights differ only at 14.6 m, gamma 0.10 (asserted); arm means equal the judge file's). Values: " + "; ".join(f"{r['dyn']} g{r['gamma']:g} {r['diff']:+.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] p_Holm {r['p_holm']:.4f}" for r in SPEED['rows']) + '' + "; ".join(f"{k[0]} g{k[1]:g} {k[2]}: {v:.3g}" for k, v in hp_d.items()) + ". Secondary: " + "; ".join(f"{k[0]} g{k[1]:g}: {v:.3g}" for k, v in hs_d.items()) + ".")


def build_all():
    for fn in (tab_rollout, tab_layouts, tab_astar, tab_threshold, tab_pair, tab_timing, tab_A_banks, tab_A_edge, tab_A_horizon, tab_A_rollout_diff):
        fn()


if __name__ == "__main__":
    build_all()
    print("ok")
