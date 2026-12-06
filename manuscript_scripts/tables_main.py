"""Tables 3-8 (main results, paired tests, outside missions, outcome shares, contact rules, new seeds)."""
from common import *

PROV = {}
SMALL = r"\fontsize{7.5}{9}\selectfont"

T = vload("r10_revision_tables_2026-11-19.json")
JUDGE = vload("r10_confirm_judge_2026-11-18.json")
UB = vload("r10_confirm_ub_2026-11-18.json")
R11 = vload("r11_clear_judge_2026-11-19.json")["rows"]
X1 = vload("r12_x1_summary_2026-11-20.json")["rows"]
START = vload("r13_start_contacts_2026-11-21.json")
VUB = vload("r13_vfh_endpoint_upper_2026-11-21.json")
UBFC = vload("r13_vfh_upper_fc_2026-11-21.json")
G10 = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]


def _main_like(rows, dyns, gammas, label, caption, foot, mark=None, extra=None):
    """extra: optional dict (dyn, gamma) -> text of one added column (KMPL, segment rule) placed after the KMPL column."""
    out = [r"\begin{tabular}{@{}" + ("llcccccc" if extra else "llccccc") + r"@{}}", r"\toprule",
           r"$R_{\min}$ (m) & $\gamma$ & KMPL [95\% CI] & " + (r"\shortstack{KMPL,\\segment rule} & " if extra else "")
           + r"VFH+ [95\% CI] & \shortstack{Surface-distance\\APF [95\% CI]} "
           r"& \shortstack{Center-distance\\APF with\\wall term} & \shortstack{Center-distance\\APF without\\wall term} \\", r"\midrule"]
    n = 0
    for i, (d, lab) in enumerate(dyns):
        for j, g in enumerate(gammas):
            r = pick(rows, dyn=d, gamma=g)
            k = val_ci(r["kmpl"], r["ci_kmpl"])
            if mark and (d, g) == mark:
                k = f"{r['kmpl']:.3f}$^{{a}}$ " + ci(*r["ci_kmpl"])
            cells = [k] + ([extra[(d, g)]] if extra else []) + [val_ci(r["vfh"], r["ci_vfh"]), val_ci(r["surface_apf"], r["ci_surface_apf"]),
                     f3(r["center_wall_apf"]), f3(r["submitted_apf"])]
            out.append((lab if j == 0 else "") + f" & {gfmt(g)} & " + " & ".join(cells) + r" \\")
            n += 1
        if i < len(dyns) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    if extra:
        return table_env(label, caption, out, foot, size=r"\fontsize{6.5}{7.8}\selectfont", tabcolsep="1.4pt"), n
    return table_env(label, caption, out, foot, size=SMALL, tabcolsep="1.6pt"), n


def tab_main():
    rows = T["T2_main_inside"]
    assert len(rows) == 40 and all(r["mission_set"] == "inside" for r in rows)
    for r in JUDGE["rows"]:
        if r["mission_set"] != "inside":
            continue
        t = pick(rows, dyn=r["dyn"], gamma=r["gamma"])
        same(r["kmpl"], t["kmpl"], f"judge/T2 kmpl {r['dyn']} {r['gamma']}")
        same(r["surface_apf"], t["surface_apf"], f"judge/T2 surface {r['dyn']} {r['gamma']}")
        same(r["vfh3d"], t["vfh"], f"judge/T2 vfh {r['dyn']} {r['gamma']}")
    fl = vload("r10_gamma0_kmpl_R15_failures_2026-11-19.json")
    c = pick(rows, dyn="R15", gamma=0.0)
    assert abs(c["kmpl"] - 440 / 450) < 1e-9 and len(fl) == 10
    assert all(x["outcome"] == "boundary_failure" and x["goal_to_wall"] <= 4.0 + 1e-9 for x in fl)
    t4 = [r for r in T["T4_failure"] if r["arm"] == "kmpl" and r["mission_set"] == "inside" and r["dyn"] == "R15" and r["gamma"] == 0.0][0]
    same(t4["boundary"], 10 / 450, "T4 boundary R15 gamma0")
    cap = (r"Contact-free reach for inside missions under the sampled contact rule (mean over 30 evaluation seeds, 15 UAVs per seed; "
           r"95\% bootstrap intervals over seeds in brackets). Reactive methods were tuned per condition on 10 separate seeds.")
    k_b = [pick(T["T4_failure"], arm="kmpl", mission_set="inside", dyn="R15", gamma=g)["boundary"] * 450 for g in G10]
    v_b = [pick(T["T4_failure"], arm="vfh", mission_set="inside", dyn="R15", gamma=g)["boundary"] * 450 for g in G10]
    assert all(abs(x - round(x)) < 1e-6 for x in k_b + v_b)
    assert (min(round(x) for x in k_b), max(round(x) for x in k_b)) == (8, 11) and (min(round(x) for x in v_b), max(round(x) for x in v_b)) == (0, 2), (k_b, v_b)
    foot = (r"$^{a}$At $R_{\min}=14.6$ m and $\gamma=0$, the ten KMPL failures were boundary exits of missions whose goal lay within 4 m of a workspace face (post hoc check); "
            r"KMPL rollouts do not stop at the goal radius (Section~\ref{subsubsec:rollout-scoring}). "
            r"Between 8 and 11 KMPL missions ended at the boundary at every density in this model, against 0 to 2 for VFH+. "
            r"The center-distance APF without wall term has 18 settings per condition and receives all obstacles. "
            r"Rows at $\gamma<0.03$ use the setting selected at $\gamma=0.03$ in the same model.")
    tex, n = _main_like(rows, DYN, G10, "tab:main", cap, foot, mark=("R15", 0.0))
    assert n == 40
    write_tex("main", tex)
    PROV["tab_main"] = (
        'Table 3 (tab:main). Source: r10_revision_tables_2026-11-19.json T2_main_inside (40 rows: kmpl, ci_kmpl, vfh, ci_vfh, surface_apf, ci_surface_apf, center_wall_apf, submitted_apf). All rows kept, 4 dynamics x 10 densities. Rounding: 3 decimals, intervals as stored (seed bootstrap, 10000 resamples, rng 20261117; no CI recomputed). Intervals are printed for the first three methods only, the stored intervals of the last two are not shown. Assertions: 40 rows; means of the 18 prespecified cells plus the secondary inside cells in r10_confirm_judge (kmpl, surface_apf, vfh3d) equal T2 (kmpl, surface_apf, vfh); footnote claim checked against r10_gamma0_kmpl_R15_failures_2026-11-19.json (10 records, all boundary_failure, max goal_to_wall = 4.0 m) and T4_failure (boundary share 10/450). Footnote C31: boundary exits per density at 14.6 m from T4_failure boundary x 450: KMPL ' + str([round(x) for x in k_b]) + ", VFH+ " + str([round(x) for x in v_b]) + " (densities 0 to 0.20); asserted 8--11 and 0--2.")


def tab_outside():
    rows = T["T3_outside"]
    assert len(rows) == 12 and all(r["mission_set"] == "outside" for r in rows)
    for r in JUDGE["rows"]:
        if r["mission_set"] != "outside":
            continue
        t = pick(rows, dyn=r["dyn"], gamma=r["gamma"])
        same(r["kmpl"], t["kmpl"], "outside judge/T3 kmpl")
        same(r["surface_apf"], t["surface_apf"], "outside judge/T3 surface")
        same(r["vfh3d"], t["vfh"], "outside judge/T3 vfh")
    OS = vload("r15_outside_summary_2026-11-21.json")
    assert OS["n_rows"] == 720 and OS["mismatches_with_stored_records"] == []
    seg = {}
    for d, _lab in DYN:
        for g in (0.0, 0.03, 0.10):
            t = pick(rows, dyn=d, gamma=g)
            key = f"kmpl|{d}|{g}"
            if key in OS["table"]:
                e = OS["table"][key]
                same(e["point"], t["kmpl"], f"outside segment file/T3 kmpl {key}")
                if g == 0.0:
                    assert abs(e["change"]) < 1e-12
                seg[(d, g)] = f3(e["segment"])
            else:
                assert (d, g) == ("holo", 0.0)
                seg[(d, g)] = f3(t["kmpl"])
    for m_, k_ in (("vfh3d", "vfh"), ("surface_apf", "surface_apf")):
        for e in [v for kk, v in OS["table"].items() if kk.startswith(m_ + "|")]:
            same(e["point"], pick(rows, dyn=e["dyn"], gamma=e["gamma"])[k_], f"outside segment file/T3 {m_} {e['dyn']} {e['gamma']}")
    chg = [v["change"] for kk, v in OS["table"].items() if kk.startswith("kmpl|") and v["gamma"] > 0]
    assert len(chg) == 8 and abs(min(chg) - OS["kmpl_change_range_gamma_gt0"][0]) < 1e-12 and abs(max(chg) - OS["kmpl_change_range_gamma_gt0"][1]) < 1e-12
    assert round(OS["kmpl_change_range_gamma_gt0"][0], 2) == -0.25 and round(OS["kmpl_change_range_gamma_gt0"][1], 2) == -0.04
    mx_v, mx_a = OS["max_abs_change_vfh3d"], OS["max_abs_change_surface_apf"]
    assert round(mx_v, 3) == 0.002 and round(mx_a, 3) == 0.002
    tc = OS["turn_cells_kmpl_minus_vfh_segment"]
    n_seg = sum(1 for c in tc if c["diff"] <= -0.10 + 1e-9); n_smp = sum(1 for c in tc if c["diff_sampled"] <= -0.10 + 1e-9)
    assert len(tc) == 9 and n_seg == OS["n_cells_kmpl_at_least_0p10_below_vfh"] == 8 and n_smp == 5, (n_seg, n_smp)
    r30 = [round(c["diff"], 2) for c in OS["r30_cells"]]
    assert r30 == [-0.07, -0.16, -0.14], r30
    cap = (r"Contact-free reach for missions whose straight start--goal direction lies outside the $\pm15^\circ$ climb envelope "
           r"(sampled rule unless stated, 30 seeds). Reactive methods were tuned separately on outside missions.")
    foot = (r"The segment-rule column is a post hoc recount of the stored episodes; without obstacles ($\gamma=0$) the two rules are identical. "
            rf"For VFH+ and the surface-distance APF the segment rule changed the reach by at most {max(mx_v, mx_a):.3f}; the two center-distance APF forms were not recounted.")
    tex, n = _main_like(rows, DYN, [0.0, 0.03, 0.10], "tab:outside", cap, foot, extra=seg)
    assert n == 12
    write_tex("outside", tex)
    PROV["tab_outside_segment"] = (
        "Table 5 segment-rule column : 11_validation/r15_outside_summary_2026-11-21.json (script r15_outside_summary.py): 720 outside episodes replayed, 0 mismatches with the stored records; table block 'kmpl|dyn|gamma' segment values for the 11 cells with a record (holonomic at gamma 0 has no obstacles and was not replayed: the sampled value is printed). Assertions: the stored sampled means in the file equal T3 for KMPL, VFH+ and the surface APF; KMPL change 0 at gamma 0; KMPL change over the eight cells with obstacles ranges from -0.25 to -0.04 (holonomic included); largest VFH+ and surface-APF change 0.002 (0.0022); KMPL minus VFH+ under the segment rule is at least 0.10 below in 8 of the 9 turn-constrained cells (5 under the sampled rule); at 30 m (gamma 0, 0.03, 0.10) the segment-rule differences are -0.07, -0.16, -0.14 (sampled: -0.07, -0.02, -0.03). Type size 6.5 pt (one more column; compile check pending). No test is run (post hoc, descriptive). ")
    PROV["tab_outside"] = (
        "Table 5 (tab:outside). Source: r10_revision_tables_2026-11-19.json T3_outside (12 rows, same keys as T2). 4 dynamics x gamma 0, 0.03, 0.10. "
        "3 decimals; intervals as stored for the first three methods. Assertions: 12 rows, all mission_set == outside; kmpl, surface_apf, vfh3d means of the "
        "12 outside rows in r10_confirm_judge equal T3.")
    PROV["tab_outside"] += " " + PROV.pop("tab_outside_segment")


def tab_diff():
    r18 = [r for r in JUDGE["rows"] if r["holm_family"] == "rule18" and r["mission_set"] == "inside"]
    assert len(r18) == 18
    assert JUDGE["n_perm"] == 200000 and JUDGE["rng_seed"] == 20261117
    assert len(UB["rows"]) == 18
    rule_dyn = ["R7.5", "R15", "R30"]
    rule_g = [0.03, 0.045, 0.06, 0.08, 0.10, 0.15]
    p_s = [r["tests"]["surface_apf"]["p_greater"] for r in r18]
    p_v = [r["tests"]["vfh3d"]["p_greater"] for r in r18]
    h_s, h_v = holm(p_s), holm(p_v)
    ub_new = {}
    for r in VUB["rows"]:
        ub_new[(r["dyn"], r["gamma"])] = r["diff_exits"]
    for r in r18:
        k = (r["dyn"], r["gamma"])
        same(pick(VUB["rows"], dyn=k[0], gamma=k[1])["kmpl"], r["kmpl"], f"VUB/judge kmpl {k}")
        same(pick(VUB["rows"], dyn=k[0], gamma=k[1])["diff_plain"], r["tests"]["vfh3d"]["mean"], f"VUB/judge plain diff {k}")
        if k[0] != "R30":
            u_old = pick(UB["rows"], dyn=k[0], gamma=k[1])["tests"]["vfh3d_ub"]["mean"]
            assert abs(ub_new[k] - u_old) < 6e-4 or abs(round(ub_new[k], 3) - round(u_old, 3)) <= 0.001, (k, ub_new[k], u_old)
    ubfc10 = UBFC["family_r10_confirm_ub_sampled"]["rows"]
    assert len(ubfc10) == 18 and UBFC["family_r10_confirm_ub_sampled"]["reproduces_stored_json"] is True
    for q in ubfc10:
        same(ub_new[(q["dyn"], q["gamma"])], q["d_kmpl_minus_ub_fc"], f"VUB/UBFC first-contact upper bound {q['dyn']} {q['gamma']}")
        same(pick(UB["rows"], dyn=q["dyn"], gamma=q["gamma"])["tests"]["vfh3d_ub"]["mean"], q["d_kmpl_minus_ub_old"], f"UB/UBFC old bound {q['dyn']} {q['gamma']}")
    r30 = [round(ub_new[("R30", g)], 3) for g in (0.03, 0.045, 0.06, 0.08, 0.10, 0.15)]
    assert r30 == [0.044, 0.073, 0.111, 0.151, 0.216, 0.282], r30
    r30t = [round(pick(VUB["rows"], dyn="R30", gamma=g)["diff_exits_timeouts"], 3) for g in (0.03, 0.045, 0.06, 0.08, 0.10, 0.15)]
    assert r30t == [0.011, 0.042, 0.073, 0.107, 0.198, 0.282], r30t
    pre = {(r["dyn"], r["gamma"]): r["tests"]["vfh3d_ub"]["mean"] for r in UB["rows"]}
    pre30 = [round(pre[("R30", g)], 3) for g in (0.03, 0.045, 0.06, 0.08, 0.10, 0.15)]
    assert pre30 == [0.044, 0.071, 0.107, 0.142, 0.209, 0.278], pre30
    hub = holm([r["tests"]["vfh3d_ub"]["p_greater"] for r in UB["rows"]])
    hub_d = {(r["dyn"], r["gamma"]): a for r, a in zip(UB["rows"], hub)}
    assert len(UB["rows"]) == 18 and all(hub_d[("R30", g)] < 0.001 for g in (0.06, 0.08, 0.10, 0.15))
    assert [round(hub_d[("R30", g)], 5) for g in (0.03, 0.045, 0.06)] == [0.00104, 0.00028, 0.00009]
    old_ahead = sorted((r["dyn"], r["gamma"]) for r in UB["rows"] if r["label"] == "ahead")
    new_ahead = sorted(k for k in ub_new if pick(VUB["rows"], dyn=k[0], gamma=k[1])["p_holm18_exits"] < 0.05
                       and min(ub_new[k], pick(VUB["rows"], dyn=k[0], gamma=k[1])["diff_plain"]) >= 0.10
                       and pick(r18, dyn=k[0], gamma=k[1])["tests"]["surface_apf"]["mean"] >= 0.10)
    assert old_ahead == new_ahead == [("R30", 0.06), ("R30", 0.08), ("R30", 0.10), ("R30", 0.15)], (old_ahead, new_ahead)
    assert all(v >= s for v, s in zip(p_v, p_s))
    hs = {(r["dyn"], r["gamma"]): a for r, a in zip(r18, h_s)}
    hv = {(r["dyn"], r["gamma"]): a for r, a in zip(r18, h_v)}
    out = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
           r"& & \multicolumn{2}{c}{KMPL $-$ surface-distance APF} & \multicolumn{2}{c}{KMPL $-$ VFH+} & "
           r"\shortstack{KMPL $-$ VFH+,\\exits counted\\as reaches\\(post hoc recount)} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"$R_{\min}$ (m) & $\gamma$ & difference [95\% CI] & $p_{\mathrm{Holm}}$ & difference [95\% CI] & $p_{\mathrm{Holm}}$ & difference \\", r"\midrule"]
    n = 0
    for i, d in enumerate(rule_dyn):
        for j, g in enumerate(rule_g):
            r = pick(r18, dyn=d, gamma=g)
            u = pick(UB["rows"], dyn=d, gamma=g)
            same(r["kmpl"], u["kmpl"], f"judge/ub kmpl {d} {g}")
            same(r["tests"]["surface_apf"]["mean"], r["kmpl"] - r["surface_apf"], "surface diff")
            same(r["tests"]["vfh3d"]["mean"], r["kmpl"] - r["vfh3d"], "vfh diff")
            ts, tv = r["tests"]["surface_apf"], r["tests"]["vfh3d"]
            out.append((DYN_LAB[d] if j == 0 else "") + f" & {gfmt(g)} & " + " & ".join([
                val_ci(ts["mean"], ts["ci95"], signed=True), fp(hs[(d, g)]),
                val_ci(tv["mean"], tv["ci95"], signed=True), fp(hv[(d, g)]),
                sg(ub_new[(d, g)])]) + r" \\")
            n += 1
        if i < len(rule_dyn) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 18
    cap = (r"Paired differences in contact-free reach for the 18 prespecified cells (inside missions, sampled rule, 30 seeds). "
           r"$p_{\mathrm{Holm}}$ is the one-sided sign-flip permutation $p$-value after Holm adjustment over the 18 cells.")
    foot = (r"Last column: a VFH+ boundary exit counts as a reach when no obstacle contact preceded it, in line with first-contact termination (post hoc recount; difference without interval). "
            r"The check script fixed before the evaluation counted every UAV whose simulated flight ended at the boundary, including those with an earlier contact; it gave "
            r"0.044, 0.071, 0.107, 0.142, 0.209 and 0.278 at $R_{\min}=30$ m (Holm-adjusted $p<0.001$ at densities 0.06--0.15) and the same values as this column in the other two models. "
            r"Both counts label the same four cells as higher.")
    write_tex("diff", table_env("tab:diff", cap, out, foot, size=SMALL, tabcolsep="2.2pt"))
    ref_s = 9.0e-5
    ref_v = {("R7.5", g): 1.0 for g in rule_g[:5]}
    ref_v[("R7.5", 0.15)] = 0.053
    for g, v in zip(rule_g, [1, 1, 1, 1, 0.053, 0.00042]):
        ref_v[("R15", g)] = v
    for g, v in zip(rule_g, [0.00013, 9.0e-5, 9.0e-5, 9.0e-5, 9.0e-5, 9.0e-5]):
        ref_v[("R30", g)] = v
    diffs = []
    for k, v in ref_v.items():
        got = hv[k]
        rel = abs(got - v) / max(v, 1e-12)
        if rel > 0.03 and abs(got - v) > 5e-4:
            diffs.append((k, got, v))
    s_all = sorted(set(round(a, 7) for a in h_s))
    PROV["tab_diff"] = (
        "Table 4 (tab:diff). Source: r10_confirm_judge_2026-11-18.json rows with holm_family == 'rule18' (18 rows): tests.surface_apf.{mean, ci95, p_greater}, "
        "tests.vfh3d.{mean, ci95, p_greater}; last column: 11_validation/r13_vfh_endpoint_upper_2026-11-21.json (script r13_vfh_endpoint_upper.py, reads conf_eval_kmpl and conf_eval_vfh_turn records; exit counted when first_contact_step < 0 and outcome boundary_failure); the former r10_confirm_ub values are no longer printed. p_Holm: Holm step-down over the 18 stored one-sided "
        "sign-flip permutation p-values (n_perm 200000, rng_seed 20261117 as stored in the judge file; the p-values are the stored ones, the permutation was not re-run) "
        "separately for each comparator; capped at 1; values below 0.001 printed as <0.001. Assertions: 18 rows in both files; kmpl equal in judge and ub files; "
        "mean difference equals kmpl minus comparator; the r13 file's kmpl and plain VFH+ difference equal the judge file's for all 18 cells; R7.5 and R14.6 values equal the former upper-bound values to within 0.001; the check values fixed before the evaluation (from r10_confirm_ub) are 0.044, 0.071, 0.107, 0.142, 0.209, 0.278 at 30 m with Holm(18) adjusted p 0.00104, 0.00028 and 0.00009 for gamma 0.03, 0.045 and 0.06-0.15 (asserted); both counts label exactly four cells higher (R30 gamma 0.06, 0.08, 0.10, 0.15; recount: Holm(18) of one-sided permutation p from r13_vfh_endpoint_upper, both VFH+ differences and the surface difference >= 0.10; asserted); the six R30 values equal 0.044, 0.073, 0.111, 0.151, 0.216, 0.282 (gamma 0.03, 0.045, 0.06, 0.08, 0.10, 0.15), and with contact-free VFH+ timeouts also counted 0.011, 0.042, 0.073, 0.107, 0.198, 0.282 (not printed in the table; for the text); VFH+ p >= surface p in all 18 cells (so the prespecified 'larger of two p' rule equals the VFH+ column). "
        f"Computed Holm values, surface-distance APF: all 18 equal {s_all} (reference 9.0e-5, agrees). VFH+: "
        + "; ".join(f"{k[0]} g{k[1]:g}: {hv[k]:.5g}" for k in sorted(hv, key=lambda x: (rule_dyn.index(x[0]), x[1])))
        + ". Reference values from the manuscript tables (APF 9.0e-5 x18; VFH+ 7.5 m 1,1,1,1,1,0.053 / 14.6 m 1,1,1,1,0.053,0.00042 / 30 m 0.00013, 9.0e-5 x5): "
        + ("all agree to the printed precision." if not diffs else "DIFFERENCES: " + str(diffs)))
    return diffs


def _first_event_shares():
    """Per UAV first terminating event, read from the evaluation records (inside missions, 30 seeds x 15 UAVs per cell)."""
    import glob
    CONF = RUNS / "confirm"
    pats = {"kmpl": ("conf_eval_kmpl", "kmpl__frozen"), "surface_apf": ("conf_eval_surface", "surface-apf__*"),
            "vfh": ("conf_eval_vfh_turn", "vfh3d__*"), "vfh_holo": ("conf_eval_vfh_holo", "vfh3d__*")}
    out = {}
    for d, _ in DYN:
        for g in (0.06, 0.08, 0.10, 0.15, 0.20):
            for arm in ("kmpl", "vfh", "surface_apf"):
                folder, stem = pats["vfh_holo" if (arm == "vfh" and d == "holo") else arm]
                cnt = dict(contact=0, exit=0, timeout=0, reach=0, n=0)
                for sd in range(5001, 5031):
                    fs = glob.glob(str(CONF / folder / "records" / f"conf-eval__{stem}__{d}__{g:g}__{sd}__inside.json"))
                    assert len(fs) == 1, (arm, d, g, sd, fs)
                    rec = jload(fs[0])["result"]
                    assert rec["dyn"] == d and abs(rec["gamma"] - g) < EPS and rec["seed"] == sd and rec["mission_set"] == "inside" and len(rec["outcomes"]) == 15
                    for o in rec["outcomes"]:
                        cnt["n"] += 1
                        if o["first_contact_step"] >= 0:
                            cnt["contact"] += 1
                        elif o["outcome"] == "boundary_failure":
                            cnt["exit"] += 1
                        elif o["outcome"] == "timeout":
                            cnt["timeout"] += 1
                        else:
                            assert o["outcome"] == "reached" and o["reached_first_contact"]
                            cnt["reach"] += 1
                assert cnt["n"] == 450 and cnt["contact"] + cnt["exit"] + cnt["timeout"] + cnt["reach"] == 450
                out[(d, g, arm)] = cnt
    return out


_REF6 = {
    ("holo", 0.10): [(.076, 0, 0), (.162, .009, .009), (.369, .018, 0)], ("holo", 0.15): [(.136, 0, 0), (.269, .002, 0), (.647, .067, 0)],
    ("holo", 0.20): [(.204, 0, 0), (.322, .007, 0), (.769, .109, 0)], ("R7.5", 0.10): [(.038, 0, 0), (.029, 0, 0), (.369, .007, 0)],
    ("R7.5", 0.15): [(.078, .002, 0), (.116, 0, 0), (.536, .007, 0)], ("R7.5", 0.20): [(.131, 0, 0), (.222, 0, 0), (.711, .004, 0)],
    ("R15", 0.10): [(.071, .020, 0), (.124, .002, .009), (.473, .013, 0)], ("R15", 0.15): [(.136, .022, 0), (.238, 0, .007), (.729, .022, 0)],
    ("R15", 0.20): [(.213, .020, 0), (.464, .004, 0), (.858, .020, 0)], ("R30", 0.10): [(.142, .013, 0), (.353, .089, .018), (.649, .033, 0)],
    ("R30", 0.15): [(.291, .022, .002), (.598, .071, 0), (.840, .022, 0)], ("R30", 0.20): [(.460, .018, 0), (.733, .033, 0), (.900, .047, 0)]}


def tab_outcomes():
    sh = _first_event_shares()
    t2 = T["T2_main_inside"]
    arms = [("kmpl", "kmpl"), ("vfh", "vfh"), ("surface_apf", "surface_apf")]
    G = [0.06, 0.08, 0.10, 0.15, 0.20]
    out = [r"\begin{tabular}{@{}ll" + "ccc" * 3 + r"@{}}", r"\toprule",
           r"& & \multicolumn{3}{c}{KMPL} & \multicolumn{3}{c}{VFH+} & \multicolumn{3}{c}{Surface-distance APF} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
           r"$R_{\min}$ (m) & $\gamma$ & contact & exit & timeout & contact & exit & timeout & contact & exit & timeout \\", r"\midrule"]
    n = 0
    for i, (d, lab) in enumerate(DYN):
        for j, g in enumerate(G):
            cells = []
            for k, (arm, t2key) in enumerate(arms):
                c = sh[(d, g, arm)]
                same(c["reach"] / 450, pick(t2, dyn=d, gamma=g)[t2key], f"first-event reach vs T2 {arm} {d} {g}")
                vals = [c["contact"] / 450, c["exit"] / 450, c["timeout"] / 450]
                if (d, g) in _REF6:
                    ref = _REF6[(d, g)][k]
                    for v, rv in zip(vals, ref):
                        assert abs(round(v, 3) - rv) < 1e-9, (arm, d, g, vals, ref)
                cells += [f3(v) for v in vals]
            out.append((lab if j == 0 else "") + f" & {gfmt(g)} & " + " & ".join(cells) + r" \\")
            n += 1
        if i < len(DYN) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 20
    c = sh[("R30", 0.06, "vfh")]
    assert (round(c["contact"] / 450, 3), round(c["exit"] / 450, 3), round(c["timeout"] / 450, 3)) == (0.156, 0.067, 0.038)
    assert round(sh[("R30", 0.08, "vfh")]["timeout"] / 450, 3) == 0.044
    cs = {(c_["dyn"], round(c_["gamma"], 3)): c_["share"]["20"] for c_ in START["cells"]}
    l20 = {d_: [cs[(d_, g_)] for g_ in (0.10, 0.15, 0.20)] for d_ in ("R7.5", "R15", "R30")}
    f2 = lambda xs: ", ".join(f"{x:.2f}" for x in xs)
    assert [round(x, 2) for x in l20["R30"]] == [0.10, 0.19, 0.24] and [round(x, 2) for x in l20["R7.5"]] == [0.02, 0.05, 0.06] and [round(x, 2) for x in l20["R15"]] == [0.06, 0.10, 0.13]
    cap = r"Share of the 450 inside missions per cell by first terminating event: obstacle contact, boundary exit or timeout (sampled rule)."
    foot = (r"Timeout: not finished within 700 steps. Each mission is classified by its first terminating event, so the three shares and the contact-free reach of "
            r"Table~\ref{tab:main} sum to one in each cell. "
            rf"Missions in which all five methods of Table~\ref{{tab:main}} made an obstacle contact within the first 2 s (post hoc count): {l20['R7.5'][0]:.2f}, {l20['R7.5'][1]:.2f} and {l20['R7.5'][2]:.2f} at $R_{{\min}}=7.5$ m, "
            rf"{l20['R15'][0]:.2f}, {l20['R15'][1]:.2f} and {l20['R15'][2]:.2f} at 14.6 m and {l20['R30'][0]:.2f}, {l20['R30'][1]:.2f} and {l20['R30'][2]:.2f} at 30 m for $\gamma=0.10$, 0.15 and 0.20; "
            r"these are part of the contact share of every method.")
    write_tex("outcomes", table_env("tab:outcomes", cap, out, foot))
    PROV["tab_outcomes"] = (
        "Table 6 (tab:outcomes), first-event counting. Source: per-UAV outcomes[] of the evaluation records (inside, seeds 5001-5030, 15 UAVs) in <runs>/confirm/conf_eval_kmpl, conf_eval_surface, conf_eval_vfh_turn (7.5, 14.6, 30 m) and conf_eval_vfh_holo (holonomic): contact = first_contact_step >= 0; exit = first_contact_step < 0 and outcome == boundary_failure; timeout = first_contact_step < 0 and outcome == timeout; reach = first_contact_step < 0 and outcome == reached. 3 decimals. Assertions: one record per seed, 450 UAVs per cell and method, the four counts sum to 450; reach equals the T2 mean of the same cell and method (all 36); the 108 printed shares equal the adjudicator's reference values of section 4 (T-1) after rounding. The T4_failure block of r10_revision_tables is no longer used. No status.json was opened.")


def tab_contact_rules():
    rows = R11
    t1 = T["T1_continuous_tests"]
    G = [0.06, 0.08, 0.10, 0.15, 0.20]
    out = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
           r"& & \multicolumn{3}{c}{KMPL} & VFH+ & Surface APF \\ \cmidrule(lr){3-5}",
           r"$R_{\min}$ (m) & $\gamma$ & sampled & segment & \shortstack{margin,\\segment} & segment & segment \\", r"\midrule"]
    n = 0
    for i, (d, lab) in enumerate(DYN):
        for j, g in enumerate(G):
            r, c = pick(rows, dyn=d, gamma=g), pick(t1, dyn=d, gamma=g)
            for a, b in (("kmpl_frozen_point", "kmpl_point"), ("kmpl_frozen", "kmpl"), ("vfh3d", "vfh3d"), ("surface_apf", "surface_apf")):
                same(r[a], c[b], f"R11/T1 {a} {d} {g}")
            out.append((lab if j == 0 else "") + f" & {gfmt(g)} & " + " & ".join(
                f3(r[k]) for k in ("kmpl_frozen_point", "kmpl_frozen", "kmpl_clear", "vfh3d", "surface_apf")) + r" \\")
            n += 1
        if i < len(DYN) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 20 and len(rows) == 20 and len(t1) == 20
    t2 = T["T2_main_inside"]
    mx = 0.0
    for d, _ in DYN:
        for g in G:
            r = pick(rows, dyn=d, gamma=g)
            mx = max(mx, abs(pick(t2, dyn=d, gamma=g)["vfh"] - r["vfh3d"]), abs(pick(t2, dyn=d, gamma=g)["surface_apf"] - r["surface_apf"]))
    assert mx <= 0.01, mx
    cap = (r"Contact-free reach under the sampled and segment contact rules (inside missions, 30 evaluation seeds). "
           r"The segment rule and the margin variant ($\delta=0.0131$ m) were added after the evaluation and are post hoc.")
    foot = (r"The margin assumes exact state and a step of at most 1 m, and gives no guarantee at a step where every candidate rollout fails. "
            r"For VFH+ and the surface-distance APF the two rules differed by at most 0.01.")
    write_tex("contact_rules", table_env("tab:contact-rules", cap, out, foot))
    PROV["tab_contact_rules"] = (
        "Table 7 (tab:contact-rules). Source: r11_clear_judge_2026-11-19.json rows (20): kmpl_frozen_point (sampled), kmpl_frozen (segment), kmpl_clear (margin, segment), vfh3d, surface_apf "
        "(segment). 4 dynamics x gamma 0.06..0.20, 3 decimals. Assertions: 20 rows in both files; kmpl_frozen_point, kmpl_frozen, vfh3d, surface_apf equal "
        "T1_continuous_tests (kmpl_point, kmpl, vfh3d, surface_apf) of r10_revision_tables_2026-11-19.json; footnote 'at most 0.01' checked as the maximum "
        f"|T2 sampled - segment| over VFH+ and surface APF in the 20 cells = {mx:.4f}. 'No such contact occurred' (no all-candidates-fail step) is the the original wording "
        "and was not re-derived from raw records.")


def tab_newseeds():
    turn = [r for r in R11 if r["dyn"] != "holo" and r["gamma"] in (0.06, 0.08, 0.10, 0.15)]
    assert len(turn) == 12
    h12 = holm([r["pg_vfh3d"] for r in turn])
    h12d = {(r["dyn"], r["gamma"]): a for r, a in zip(turn, h12)}
    r30_eval = [h12d[("R30", g)] for g in (0.06, 0.08, 0.10, 0.15)]
    assert max(r30_eval) < 0.001, r30_eval
    x1h = [x["pg_vfh3d_holm"] for x in X1]
    assert len(x1h) == 4 and max(x1h) < 0.001, x1h
    HOLM_SENTENCE = (r"Holm-adjusted one-sided $p<0.001$ for the difference in every row (Holm adjustment over the 12 segment-rule cells on the evaluation seeds and over the four cells on the further seeds).")
    PROV["_newseeds_holm"] = (r30_eval, x1h)
    old_eval, old_new = [], []
    G = [0.06, 0.08, 0.10, 0.15]
    out = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
           r"& & \multicolumn{3}{c}{KMPL} & VFH+ & \shortstack{Surface\\APF} & \multicolumn{2}{c}{\shortstack{Margin variant $-$ VFH+,\\segment rule}} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){8-9}",
           r"Seeds & $\gamma$ & sampled & segment & \shortstack{margin,\\segment} & segment & segment & difference [95\% CI] & \shortstack{VFH+ exits\\as reaches} \\", r"\midrule"]
    n = 0
    for gi, g in enumerate(G):
        r = pick(R11, dyn="R30", gamma=g)
        same(r["kmpl_clear"] - r["vfh3d"], r["d_vfh3d"], "R11 d_vfh3d")
        same(r["kmpl_clear"] - r["vfh3d_upper"], r["d_vfh3d_upper"], "R11 d_vfh3d_upper")
        fc = pick(UBFC["family_r11_clear_judge_segment"]["rows"], dyn="R30", gamma=g)
        same(fc["kmpl_clear"], r["kmpl_clear"], "R11/UBFC kmpl_clear")
        same(fc["vfh3d_upper_old"], r["vfh3d_upper"], "R11/UBFC old upper bound")
        same(fc["kmpl_clear"] - fc["vfh3d_upper_fc"], fc["d_upper_fc"], "UBFC d_upper_fc (R11 family)")
        assert fc["pg_upper_holm_fc"] < 0.001, fc["pg_upper_holm_fc"]
        ub = sg(fc["d_upper_fc"])
        old_eval.append(fc["d_upper_old"])
        out.append(("5001--5030" if gi == 0 else "") + f" & {gfmt(g)} & " + " & ".join([
            f3(r["kmpl_frozen_point"]), f3(r["kmpl_frozen"]), f3(r["kmpl_clear"]), f3(r["vfh3d"]), f3(r["surface_apf"]),
            val_ci(r["d_vfh3d"], r["ci_vfh3d"], signed=True), ub]) + r" \\")
        n += 1
    out.append(r"\midrule")
    for gi, g in enumerate(G):
        x = pick(X1, dyn="R30", gamma=g)
        same(x["kmpl_clear"] - x["vfh3d"], x["d_vfh3d"], "X1 d_vfh3d")
        same(x["kmpl_clear"] - x["vfh3d_upper"], x["d_vfh3d_upper"], "X1 d_vfh3d_upper")
        fx = pick(UBFC["family_r12_x1_segment"]["rows"], dyn="R30", gamma=g)
        same(fx["kmpl_clear"], x["kmpl_clear"], "X1/UBFC kmpl_clear")
        same(fx["vfh3d_upper_old"], x["vfh3d_upper"], "X1/UBFC old upper bound")
        same(fx["kmpl_clear"] - fx["vfh3d_upper_fc"], fx["d_upper_fc"], "UBFC d_upper_fc (X1 family)")
        assert fx["pg_upper_holm_fc"] < 0.001, fx["pg_upper_holm_fc"]
        old_new.append(fx["d_upper_old"])
        out.append(("6001--6030" if gi == 0 else "") + f" & {gfmt(g)} & " + " & ".join([
            f3(x["kmpl_frozen_point"]), f3(x["kmpl_frozen"]), f3(x["kmpl_clear"]), f3(x["vfh3d"]), f3(x["surface_apf"]),
            val_ci(x["d_vfh3d"], x["ci_vfh3d"], signed=True), sg(fx["d_upper_fc"])]) + r" \\")
        n += 1
    out += [r"\bottomrule", r"\end{tabular}"]
    assert n == 8 and len(X1) == 4
    ref_ci = {0.06: [0.133, 0.204], 0.08: [0.180, 0.269], 0.10: [0.258, 0.351], 0.15: [0.296, 0.389]}
    for g, c in ref_ci.items():
        r = pick(R11, dyn="R30", gamma=g)
        assert abs(r["ci_vfh3d"][0] - c[0]) < 6e-4 and abs(r["ci_vfh3d"][1] - c[1]) < 6e-4, (g, r["ci_vfh3d"], c)
    ref_d = {(5001, 0.06): .169, (5001, 0.08): .224, (5001, 0.10): .304, (5001, 0.15): .342,
             (6001, 0.06): .178, (6001, 0.08): .236, (6001, 0.10): .293, (6001, 0.15): .340}
    for (s, g), v in ref_d.items():
        d = (pick(R11, dyn="R30", gamma=g) if s == 5001 else pick(X1, dyn="R30", gamma=g))["d_vfh3d"]
        assert abs(d - v) < 6e-4, (s, g, d, v)
    cap = (r"Contact-free reach at $R_{\min}=30$ m on the evaluation seeds and on 30 further seeds not used at any earlier stage (post hoc). "
           r"The last two columns give the margin variant minus VFH+ under the segment rule, without and with VFH+ boundary exits counted as reaches.")
    assert len(old_eval) == 4 and len(old_new) == 4
    assert old_eval[0] < 0.10 and all(v >= 0.10 for v in old_eval[1:]) and all(v >= 0.10 for v in old_new)
    f3_ = lambda xs: f"{xs[0]:.3f}, {xs[1]:.3f}, {xs[2]:.3f} and {xs[3]:.3f}"
    assert f3_(old_eval) == "0.098, 0.138, 0.209 and 0.267" and f3_(old_new) == "0.122, 0.156, 0.196 and 0.260"
    foot = (r"Last column: VFH+ boundary exits are counted as reaches only if no contact occurred before the exit. "
            + HOLM_SENTENCE
            + " The count fixed before the runs on the further seeds also credited exits after an earlier contact; it gives "
            + f3_(old_eval) + " on the evaluation seeds and " + f3_(old_new) + r" on the further seeds, so the cell at $\gamma=0.06$ on the evaluation seeds is below the 0.10 margin under that count.")
    write_tex("newseeds", table_env("tab:newseeds", cap, out, foot))
    PROV["tab_newseeds"] = (
        "Table 8 (tab:newseeds). Sources: seeds 5001-5030 rows from r11_clear_judge_2026-11-19.json (dyn R30; kmpl_frozen_point, kmpl_frozen, kmpl_clear, vfh3d, surface_apf, d_vfh3d, ci_vfh3d, d_vfh3d_upper); seeds 6001-6030 rows from r12_x1_summary_2026-11-20.json rows[] (same keys). 3 decimals, intervals as stored (seed bootstrap). The last column has no interval . Assertions: d_vfh3d == kmpl_clear - vfh3d and d_vfh3d_upper == kmpl_clear - vfh3d_upper in all 8 rows; the 5001-5030 intervals equal the reference values [0.133,0.204], [0.180,0.269], [0.258,0.351], [0.296,0.389] within 0.0006; all eight differences equal the 7.2 table within 0.0006. CORRECTED LAST COLUMN (first-contact upper bound): the last column is now d_upper_fc from 11_validation/r13_vfh_upper_fc_2026-11-21.json (script r13_vfh_upper_fc.py; report r13_recompute_report.md Task D parts 2 and 3): family_r11_clear_judge_segment rows (R30, seeds 5001-5030, Holm over 12; +0.102, +0.147, +0.216, +0.271 at gamma 0.06, 0.08, 0.10, 0.15) and family_r12_x1_segment rows (R30, seeds 6001-6030, Holm over 4; +0.124, +0.158, +0.207, +0.271). A VFH+ boundary exit counts as a reach only if no contact (segment rule, replayed) occurred before it. Assertions: kmpl_clear and the old upper bound in the JSON equal the old r11 and r12 files; d_upper_fc == kmpl_clear - vfh3d_upper_fc; Holm-adjusted p of the corrected bound < 0.001 in all 8 rows. Footnote a (0.098 below the 0.10 margin, not counted) no longer exists because the corrected value at 5001-5030, gamma 0.06 is +0.102; the footnote now reads 'Last column: VFH+ boundary exits are counted as reaches only if no contact occurred before the exit.' followed by the Holm sentence. Planned regeneration check: the regenerated tab_newseeds.tex must equal the hand-edited file byte for byte.")

    PROV["tab_newseeds"] += (''
                             + ", ".join(f"{v:.2g}" for v in PROV["_newseeds_holm"][0]) + "; stored pg_vfh3d_holm of the four 6001-6030 rows: " + ", ".join(f"{v:.2g}" for v in PROV["_newseeds_holm"][1])
                             + " (all < 0.001). The checked quantity is the margin-variant minus VFH+ difference under the segment rule (not the upper-bound column).")
    del PROV["_newseeds_holm"]


def build_all():
    tab_main()
    diffs = tab_diff()
    tab_outside()
    tab_outcomes()
    tab_contact_rules()
    tab_newseeds()
    return diffs


if __name__ == "__main__":
    build_all()
    print("ok")
