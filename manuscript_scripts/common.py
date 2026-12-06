"""Shared helpers for the revised-manuscript tables and figures.

Every number printed in a table is read from a result file by script. Helpers here only load files,
look rows up with an exact-one-match assertion, format numbers, and write ASCII-only.tex files.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "11_validation"
RUNS = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + ""))
REV = ROOT / "reproduced"
TAB_DIR = REV / "tables"
FIG_DIR = REV / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
SCRIPTS = Path(__file__).resolve().parent

DYN = [("holo", "Holonomic"), ("R7.5", "7.5"), ("R15", "14.6"), ("R30", "30")]
DYN_LAB = dict(DYN)
EPS = 1e-9


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def vload(name):
    return jload(V / name)


def pick(lst, **kw):
    """Return the single row of lst whose fields match kw (gamma compared with tolerance)."""
    m = []
    for r in lst:
        ok = True
        for k, v in kw.items():
            if k == "gamma":
                ok = ok and abs(r[k] - v) < EPS
            else:
                ok = ok and r[k] == v
        if ok:
            m.append(r)
    assert len(m) == 1, (kw, len(m))
    return m[0]


def same(a, b, what, tol=1e-9):
    """Cross-file equality assertion."""
    assert abs(a - b) < tol, f"cross-file mismatch {what}: {a!r} vs {b!r}"


def gfmt(g):
    """Density label: 0, 0.01, 0.10, 0.045 (two decimals unless a third is needed)."""
    if abs(g) < 1e-12:
        return "0"
    return f"{g:.2f}" if abs(g * 100 - round(g * 100)) < 1e-9 else f"{g:.3f}"


def f3(v):
    return f"{v:.3f}"


def sg(v, nd=3):
    """Signed number with a +/- sign; a value that rounds to zero is printed without sign."""
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0.0:
        return s
    return ("+" if v > 0 else "$-$") + s


def num(v, nd=3):
    """Number where a negative sign is typeset as a math minus."""
    s = f"{abs(v):.{nd}f}"
    if v < 0 and float(s) != 0.0:
        return "$-$" + s
    return s


def ci(lo, hi, signed=False, nd=3):
    fn = (lambda x: num(x, nd)) if signed else (lambda x: f"{x:.{nd}f}")
    return f"[{fn(lo)}, {fn(hi)}]"


def val_ci(v, c, signed=False, nd=3):
    a = sg(v, nd) if signed else f"{v:.{nd}f}"
    return a + " " + ci(c[0], c[1], signed=signed, nd=nd)


def fp(p):
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def holm(ps):
    """Holm step-down adjusted p-values (monotone, capped at 1), returned in input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def write_tex(name, text):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    text.encode("ascii")
    assert "\u2014" not in text
    (TAB_DIR / f"tab_{name}.tex").write_text(text, encoding="ascii", newline="\n")


def table_env(label, caption, body_lines, foot=None, size=r"\fontsize{8}{9.6}\selectfont", tabcolsep="3pt"):
    out = [r"\begin{table}[H]",
           r"\caption{" + caption + "}",
           r"\label{" + label + "}",
           r"\centering",
           size,
           r"\setlength{\tabcolsep}{" + tabcolsep + "}"]
    out += body_lines
    if foot:
        out += [r"\begin{flushleft}\footnotesize", foot, r"\end{flushleft}"]
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"
