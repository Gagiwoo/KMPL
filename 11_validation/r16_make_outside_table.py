"""Write the appendix table of paired differences for outside missions (tab_outside_diff.tex).

Source: r10_confirm_judge_2026-11-18.json (52 rows: 40 inside, 12 outside). For each outside row the table gives
the mean paired seed difference KMPL minus VFH+ and KMPL minus surface-distance APF under the sampled rule, with the
stored 95% percentile bootstrap interval over the 30 seeds, and the Holm-adjusted one-sided p-value: for VFH+ the
p-value for KMPL lower (p_less), for the APF the p-value for KMPL higher (p_greater). The json stores the raw
p-values and the labels but not the adjusted values, so they are recomputed here with Holm's step-down rule over
all 52 rows, separately for each of the two columns (the family of Appendix E for the remaining reported cells;
the same computation as _scripts/r9_outside_labels.py, which is checked below).
No number is typed by hand. No policy is run.

    python -I r16_make_outside_table.py [output.tex]
Default output: reproduced/tables/tab_outside_diff.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "r10_confirm_judge_2026-11-18.json"
R9 = (HERE.parent / "11_validation" / "numbers"
      / "r9_outside_labels.json")
DEFAULT_OUT = HERE.parent / "reproduced" / "tables" / "tab_outside_diff.tex"

DYNS = ("holo", "R7.5", "R15", "R30")
DYN_LABEL = {"holo": "Holonomic", "R7.5": "7.5", "R15": "14.6", "R30": "30"}


def holm_adj(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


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


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    D = json.loads(SRC.read_text(encoding="utf-8"))
    rows = D["rows"]
    assert len(rows) == 52, len(rows)
    adj_v = holm_adj([r["tests"]["vfh3d"]["p_less"] for r in rows])
    adj_a = holm_adj([r["tests"]["surface_apf"]["p_greater"] for r in rows])
    outside = {(r["dyn"], r["gamma"]): (r, adj_v[i], adj_a[i]) for i, r in enumerate(rows)
               if r["mission_set"] == "outside"}
    assert len(outside) == 12

    r9 = json.loads(R9.read_text(encoding="ascii"))
    for o in r9:
        r, av, aa = outside[(o["dyn"], o["gamma"])]
        assert abs(av - o["p_less_vfh_holm52"]) < 1e-12 and abs(aa - o["p_greater_apf_holm52"]) < 1e-12
        assert abs(r["tests"]["vfh3d"]["mean"] - o["diff_vs_vfh"]) < 1e-12

    body = []
    for dy in DYNS:
        for j, g in enumerate((0.0, 0.03, 0.1)):
            r, av, aa = outside[(dy, g)]
            v, a = r["tests"]["vfh3d"], r["tests"]["surface_apf"]
            gl = {0.0: "0", 0.03: "0.03", 0.1: "0.10"}[g]
            body.append(f"{DYN_LABEL[dy] if j == 0 else ''} & {gl} & {sgn(v['mean'])} [{lim(v['ci95'][0])}, "
                        f"{lim(v['ci95'][1])}] & {pfmt(av)} & {sgn(a['mean'])} [{lim(a['ci95'][0])}, "
                        f"{lim(a['ci95'][1])}] & {pfmt(aa)} \\\\")
            print(f"{dy:5s} {g:4.2f}  KMPL-VFH+ {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
                  f"holm52(less) {av:.4g}  KMPL-APF {a['mean']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] "
                  f"holm52(greater) {aa:.4g}  label {r['label']}")
        if dy != DYNS[-1]:
            body.append(r"\midrule")

    tex = [
        r"\begin{table}[H]",
        r"\caption{Paired differences in contact-free reach for outside missions (sampled rule, 30 seeds); "
        r"$p_{\mathrm{Holm}}$ is adjusted over the 52 reported cells (Appendix~\ref{app:stats}).}",
        r"\label{tab:outside-diff}",
        r"\centering",
        r"\fontsize{8}{9.6}\selectfont",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{KMPL $-$ VFH+} & \multicolumn{2}{c}{KMPL $-$ surface-distance APF} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"$R_{\min}$ (m) & $\gamma$ & difference [95\% CI] & $p_{\mathrm{Holm}}$ & difference [95\% CI] & "
        r"$p_{\mathrm{Holm}}$ \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{flushleft}\footnotesize",
        r"$p_{\mathrm{Holm}}$ is the one-sided sign-flip permutation $p$-value for KMPL lower than VFH+ and for KMPL "
        r"higher than the surface-distance APF, each Holm adjusted over the 52 reported cells. Reach values are in "
        r"Table~\ref{tab:outside}.",
        r"\end{flushleft}",
        r"\end{table}",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(("\n".join(tex) + "\n").encode("utf-8"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
