"""Write the equal-margin table (tab_equal_margin.tex) with seed-level bootstrap intervals.

Differences from r16_make_equal_margin_table.py:
  * Pooled-row intervals resample the 30 seeds with replacement and keep all densities (and, in the all-model
    row, all dynamics models) of a drawn seed together; the mean of a resample is the mean over all included
    episode pairs. This matches the analysis unit of Appendix E (the seed).
  * Random-number keys (base 20261122) and resampling unit are those of the seed-level recomputation
    from the records, so every interval printed here must equal the ci_seed value of r9_equal_margin_seedboot.json; the script
    checks this and stops if any limit differs.
  * The caption is one sentence; the other descriptive sentences are in the table note.

Reach values and mean differences are read from r16_equal_margin_summary_2026-11-21.json; the
seed-level intervals are computed from the stored contact-check jsons loaded with
r16_equal_margin_summary.load_contact (same pairing, mismatches == [] asserted there). No policy is run.

Printed facts used in the text: largest difference between seed-level and episode-level limits over the pooled
rows of the table, range of half-widths of the per-cell seed-level 95% intervals, KMPL delta effect over the 600
inside episodes with its seed-level interval.

    python -I r16_make_equal_margin_table_seed.py [output.tex]
Default output: reproduced/tables/tab_equal_margin.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r16_equal_margin_summary as S

SRC = HERE / "r16_equal_margin_summary_2026-11-21.json"
R9 = (HERE.parent / "11_validation" / "numbers"
      / "r9_equal_margin_seedboot.json")
DEFAULT_OUT = HERE.parent / "reproduced" / "tables" / "tab_equal_margin.tex"

NB = 10000
BASE_SEED = 20261122
RI_SEGMENT = 1

DYNS = ("holo", "R7.5", "R15", "R30")
DYN_LABEL = {"holo": "Holonomic", "R7.5": "7.5", "R15": "14.6", "R30": "30"}
G_IN = ("0.06", "0.08", "0.1", "0.15", "0.2")
G_X1 = ("0.06", "0.08", "0.1", "0.15")
G_LABEL = {"0.03": "0.03", "0.06": "0.06", "0.08": "0.08", "0.1": "0.10", "0.15": "0.15", "0.2": "0.20"}
ARMS = ("kmpl", "vfh3d", "surface_apf")


def hash_tag(s):
    return sum(ord(c) * (i + 1) for i, c in enumerate(s)) % 100000


def seed_boot(d, seeds, rng):
    """Resample unique seeds with replacement, keep all episode pairs of a seed; mean over all included pairs."""
    d = np.asarray(d, float)
    seeds = np.asarray(seeds)
    us = np.unique(seeds)
    sums = np.array([d[seeds == s].sum() for s in us])
    cnt = np.array([(seeds == s).sum() for s in us], float)
    idx = rng.integers(0, len(us), size=(NB, len(us)))
    m = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load_sets():
    R, R16, C = S.R, S.R16, S.R / "confirm"
    out = {}
    base = S.load_contact(C / "diag_contact_check.json")
    delta = {}
    delta.update(S.load_contact(R16 / "r16c_kmplH_contact.json"))
    delta.update(S.load_contact(R16 / "r16a_in_contact.json"))
    out["A_in"] = (base, delta)
    out["A_out"] = (S.load_contact(C / "diag_contact_check_outside.json"), S.load_contact(R16 / "r16a_out_contact.json"))
    X = R / "r12" / "r12_x1_contact.json"
    base = S.load_contact(X, base_only=True)
    delta = S.load_contact(X, delta_only=True)
    delta.update(S.load_contact(R16 / "r16b_x1_contact.json"))
    out["B_x1"] = (base, delta)
    return out


def seed_intervals():
    """{(tag, contrast, group): (mean, ci)} for pooled rows and {(tag, contrast, dyn, gamma): (mean, ci)} per cell,
    segment rule, KMPL minus VFH+ with delta for both ('kmpl_d-vfh_d') and for neither ('kmpl_0-vfh_0')."""
    pooled, percell = {}, {}
    for tag, (base, delta) in load_sets().items():
        kk = {k[1:]: v for k, v in delta.items() if k[0] == "kmpl"}
        vv = {k[1:]: v for k, v in delta.items() if k[0] == "vfh3d"}
        kb = {k[1:]: v for k, v in base.items() if k[0] == "kmpl"}
        vb = {k[1:]: v for k, v in base.items() if k[0] == "vfh3d"}
        for contrast, A, B in (("kmpl_d-vfh_d", kk, vv), ("kmpl_0-vfh_0", kb, vb)):
            keys = sorted(set(A) & set(B))
            ri = RI_SEGMENT
            d = np.array([A[k][ri] - B[k][ri] for k in keys])
            sd = np.array([k[2] for k in keys])
            dyn = np.array([k[0] for k in keys])
            gam = np.array([k[1] for k in keys])
            groups = [(dy, dyn == dy) for dy in DYNS if (dyn == dy).any()]
            groups.append(("ALL", np.ones(len(keys), bool)))
            for gi, (name, msk) in enumerate(groups):
                rng = np.random.default_rng([BASE_SEED, 2, hash_tag(tag), hash_tag(contrast), ri, gi])
                pooled[(tag, contrast, name)] = (float(d[msk].mean()), seed_boot(d[msk], sd[msk], rng))
            cells = sorted({(k[0], k[1]) for k in keys}, key=lambda c: (DYNS.index(c[0]), c[1]))
            for ci_, (dy, g) in enumerate(cells):
                msk = (dyn == dy) & (gam == g)
                rng = np.random.default_rng([BASE_SEED, 3, hash_tag(tag), hash_tag(contrast), ri, ci_])
                percell[(tag, contrast, dy, g)] = (float(d[msk].mean()), seed_boot(d[msk], sd[msk], rng))
        if tag == "A_in":
            keys = sorted(set(kk) & set(kb))
            d = np.array([kk[k][RI_SEGMENT] - kb[k][RI_SEGMENT] for k in keys])
            sd = np.array([k[2] for k in keys])
            dyn = np.array([k[0] for k in keys])
            groups = [(dy, dyn == dy) for dy in DYNS if (dyn == dy).any()] + [("ALL", np.ones(len(keys), bool))]
            gi = len(groups) - 1
            rng = np.random.default_rng([BASE_SEED, 5, hash_tag(tag), RI_SEGMENT, gi])
            pooled[("A_in", "kmpl_delta_effect", "ALL")] = (float(d.mean()), seed_boot(d, sd, rng))
    return pooled, percell


def num(x):
    return f"{x:.3f}"


def sgn(x):
    s = f"{abs(x):.3f}"
    if s == "0.000":
        return "0.000"
    return ("+" if x > 0 else "$-$") + s


def lim(x):
    s = f"{abs(x):.3f}"
    if s == "0.000":
        return "0.000"
    return ("$-$" if x < 0 else "") + s


def ci(d, ci_):
    return f"{sgn(d)} [{lim(ci_[0])}, {lim(ci_[1])}]"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    js = json.loads(SRC.read_text(encoding="utf-8"))
    rows = {(r["set"], r["arm"], r["group"]): r for r in js["rows"] if r["set"] != "A_in_F_records"}
    btw = {(b["set"], b["contrast"], b["footing"], b["group"]): b for b in js["between"]}
    pooled, percell = seed_intervals()

    r9 = json.loads(R9.read_text(encoding="ascii"))
    n_chk = 0
    for r in r9["pooled"]:
        k = (r["set"], r["contrast"], r["group"])
        if r["rule"] == "segment" and k in pooled:
            assert abs(pooled[k][0] - r["mean"]) < 1e-12 and np.allclose(pooled[k][1], r["ci_seed"], atol=1e-12), k
            n_chk += 1
    for r in r9["percell"]:
        k = (r["set"], r["contrast"], r["dyn"], r["gamma"])
        if r["rule"] == "segment" and k in percell:
            assert abs(percell[k][0] - r["mean"]) < 1e-12 and np.allclose(percell[k][1], r["ci_seed"], atol=1e-12), k
            n_chk += 1
    for r in r9["kmpl_delta_effect"]:
        if r["set"] == "A_in" and r["rule"] == "segment" and r["group"] == "ALL":
            p = pooled[("A_in", "kmpl_delta_effect", "ALL")]
            assert abs(p[0] - r["mean"]) < 1e-12 and np.allclose(p[1], r["ci_seed"], atol=1e-12)
            n_chk += 1

    bound = 0.0
    for (s, a, g), r in rows.items():
        bound = max(bound, abs(r["delta_seg"] - r["delta_point"]))
    for (s, c, f, g), b in btw.items():
        if f == "delta":
            bound = max(bound, abs(b["diff_seg"] - b["diff_point"]))

    r9_ep = {(r["set"], r["contrast"], r["group"]): r["ci_episode"] for r in r9["pooled"] if r["rule"] == "segment"}
    GRP_SEED = {"holo": "holo", "R7.5": "R7.5", "R15": "R15", "R30": "R30", "overall": "ALL"}
    lim_diff = 0.0
    lim_diff_where = None
    half_widths = []

    def cell_line(s, dy, g, first_label):
        k, v, a = (rows[(s, arm, f"{dy} g={g}")] for arm in ARMS)
        d_delta = k["delta_seg"] - v["delta_seg"]
        d_base = k["base_seg"] - v["base_seg"]
        for contrast, dd in (("kmpl_d-vfh_d", d_delta), ("kmpl_0-vfh_0", d_base)):
            m, c = percell[(s, contrast, dy, float(g))]
            assert abs(m - dd) < 1e-12, (s, contrast, dy, g)
            half_widths.append(((c[1] - c[0]) / 2, s, contrast, dy, g))
        return (f"{first_label} & {G_LABEL[g]} & {num(k['delta_seg'])} & {num(v['delta_seg'])} & "
                f"{num(a['delta_seg'])} & {sgn(d_delta)} & {sgn(d_base)} \\\\"), d_delta

    def pooled_line(s, grp_rows, grp_btw, label, glabel):
        nonlocal lim_diff, lim_diff_where
        k, v, a = (rows[(s, arm, grp_rows)] for arm in ARMS)
        cells = []
        for footing, contrast in (("delta", "kmpl_d-vfh_d"), ("base", "kmpl_0-vfh_0")):
            b = btw[(s, "kmpl-vfh3d", footing, grp_btw)]
            m, c = pooled[(s, contrast, GRP_SEED[grp_btw])]
            assert abs(m - b["diff_seg"]) < 1e-12, (s, contrast, grp_btw)
            e9 = r9_ep[(s, contrast, GRP_SEED[grp_btw])]
            dl = max(abs(c[0] - b["diff_seg_ci"][0]), abs(c[1] - b["diff_seg_ci"][1]),
                     abs(c[0] - e9[0]), abs(c[1] - e9[1]))
            if dl > lim_diff:
                lim_diff, lim_diff_where = dl, (s, contrast, grp_btw, b["diff_seg_ci"], c)
            cells.append(ci(m, c))
        return (f"{label} & {glabel} & {num(k['delta_seg'])} & {num(v['delta_seg'])} & {num(a['delta_seg'])} & "
                f"{cells[0]} & {cells[1]} \\\\")

    body = []
    cell_diffs = []
    body.append(r"\multicolumn{7}{@{}l}{\textit{Inside missions, evaluation seeds 5001--5030 (30 seeds per cell)}} \\")
    body.append(r"\midrule")
    for dy in DYNS:
        for j, g in enumerate(G_IN):
            line, d = cell_line("A_in", dy, g, DYN_LABEL[dy] if j == 0 else "")
            body.append(line)
            cell_diffs.append((dy, g, d))
        body.append(pooled_line("A_in", f"{dy} all", dy, "", r"0.06--0.20"))
        body.append(r"\midrule")
    body.append(pooled_line("A_in", "overall", "overall", "All models", r"0.06--0.20"))
    body.append(r"\midrule")
    body.append(r"\multicolumn{7}{@{}l}{\textit{Inside missions, further seeds 6001--6030 (30 seeds per cell)}} \\")
    body.append(r"\midrule")
    for j, g in enumerate(G_X1):
        line, _ = cell_line("B_x1", "R30", g, DYN_LABEL["R30"] if j == 0 else "")
        body.append(line)
    body.append(pooled_line("B_x1", "R30 all", "R30", "", r"0.06--0.15"))
    body.append(r"\midrule")
    body.append(r"\multicolumn{7}{@{}l}{\textit{Outside missions, evaluation seeds 5001--5030 (30 seeds, two densities per row)}} \\")
    body.append(r"\midrule")
    for dy in DYNS:
        body.append(pooled_line("A_out", f"{dy} all", dy, DYN_LABEL[dy], r"0.03, 0.10"))

    hw = sorted(half_widths)
    hw_lo, hw_hi = f"{hw[0][0]:.3f}", f"{hw[-1][0]:.3f}"
    bound_txt = f"{bound:.4f}"
    lim_txt = f"{lim_diff:.3f}"
    tex = []
    tex.append(r"\begin{table}[H]")
    tex.append(r"\caption{Contact-free reach under the segment rule when every method receives the same margin "
               r"$\delta=0.0131$ m of Equation~\eqref{eq:margin} (post hoc, descriptive, no tests).}")
    tex.append(r"\label{tab:equal-margin}")
    tex.append(r"\centering")
    tex.append(r"\fontsize{8}{9.6}\selectfont")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{@{}llccccc@{}}")
    tex.append(r"\toprule")
    tex.append(r"& & \multicolumn{3}{c}{All methods with $\delta$} & \multicolumn{2}{c}{KMPL $-$ VFH+} \\")
    tex.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}")
    tex.append(r"$R_{\min}$ (m) & $\gamma$ & KMPL & VFH+ & \shortstack{Surface\\APF} & "
               r"\shortstack{both with $\delta$\\difference [95\% CI]} & "
               r"\shortstack{both without $\delta$\\difference [95\% CI]} \\")
    tex.append(r"\midrule")
    tex.extend(body)
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\begin{flushleft}\footnotesize")
    tex.append(r"KMPL adds $\delta$ to the contact radius of its rollout check; VFH+ and the surface-distance APF "
               r"receive obstacle radii $r_o+\delta$; no method was retuned. Under the sampled rule every value and "
               r"every difference with $\delta$ in the table changes by at most " + bound_txt + r"; the last column, "
               r"without $\delta$, applies to the segment rule only. Differences are computed before rounding. "
               r"Intervals (pooled rows only) are percentile bootstrap intervals over the 30 seeds, with all densities "
               r"of a drawn seed (and all models in the all-model row) kept together (10,000 resamples); intervals that "
               r"resample the paired episodes independently, as planned before these runs, differ from these by at most " + lim_txt + r" at either "
               r"limit. The per-cell differences have 95\% intervals over seeds with half-widths of " + hw_lo + r"--"
               + hw_hi + r". $\delta$ assumes exact state and a step of at most 1 m and gives no guarantee at a step "
               r"where every candidate rollout fails. The reactive methods were not run with $\delta$ on the "
               r"non-uniform layouts.")
    tex.append(r"\end{flushleft}")
    tex.append(r"\end{table}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(("\n".join(tex) + "\n").encode("utf-8"))

    eff = pooled[("A_in", "kmpl_delta_effect", "ALL")]
    print(f"wrote {out}")
    print(f"checked against json: {n_chk} intervals identical")
    print(f"max |segment - sampled| over delta values and delta contrasts: {bound:.4f}")
    print(f"max |seed-level limit - episode-level limit| over pooled rows: {lim_diff:.4f} at {lim_diff_where}")
    print(f"per-cell half-widths: {hw[0][0]:.4f} {hw[0][1:]}.. {hw[-1][0]:.4f} {hw[-1][1:]}")
    print(f"KMPL delta effect, segment rule, 600 inside episodes: {eff[0]:+.4f} [{eff[1][0]:.4f}, {eff[1][1]:.4f}]")
    for (s, c, g), (m, c_) in sorted(pooled.items()):
        print(f"  pooled {s:5s} {c:18s} {g:5s} {m:+.4f} [{c_[0]:+.4f}, {c_[1]:+.4f}]")


if __name__ == "__main__":
    main()
