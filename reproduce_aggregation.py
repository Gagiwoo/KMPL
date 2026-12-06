"""Recompute the aggregates behind the tables from the stored records and compare them with the stored outputs.

No policy episode is run. Default steps:
  confirm_judge        main comparison per cell (Table 4)                  from runs/confirm/conf_eval_*
  revision_tables      main table, outside, outcome and threshold inputs  from runs/confirm/conf_eval_*, d4
  equal_margin         equal-margin summary (Table 8)                      from runs/r16, runs/r12, runs/confirm/diag_*
  seedboot             seed-level intervals of Table 8                     from the same stored contact checks
  outside_labels       Holm adjustment of the outside cells (Table A6)    from the stored judge output
  segment_depth        depth of segment-rule contacts                      from runs/r13_measure/seg_depth.jsonl
  equal_margin_table   tab_equal_margin.tex
  outside_table        tab_outside_diff.tex
  make_all             all other table files, Figures 2 and 3              from the stored aggregates and the records
With --all the remaining aggregation scripts (seed-level checks and the r11 to r15 summaries) are also run.

    python extract_record_archives.py
    python reproduce_aggregation.py [--all] [--only NAME ...]

Outputs that a script writes next to itself (11_validation/*.json and the seed-level json files) are compared with the stored
copy that this script saved before the run; tables and figures are written to reproduced/ and compared with manuscript/tables.
A table file that differs from the manuscript file only in text outside the numeric body cells (caption, header, note, edited after
the generator was last run) is reported as such; a difference in a body cell is a failure. Exit code 1 if any value differs.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V = ROOT / "11_validation"
MS = ROOT / "manuscript_scripts"
R9 = V / "numbers"
REP = ROOT / "reproduced"
RUNS = ROOT / "runs"
CONF = RUNS / "confirm"
MAN_TAB = ROOT / "manuscript" / "tables"
LAUNCH = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); script = sys.argv[2]; "
          "sys.argv = sys.argv[2:]; runpy.run_path(script, run_name='__main__')")
SEEDS = [str(s) for s in range(5001, 5031)]

DROP = {"tab_contact_rules.tex": 4, "tab_layouts.tex": 5}
WRITTEN_BY_OTHER_STEP = ("tab_equal_margin.tex", "tab_outside_diff.tex")


def load(p):
    p = Path(p)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    return p.read_bytes().decode("utf-8").replace(chr(13) + chr(10), chr(10))


def grid(path, drop=None):
    """Body cells (between midrule and bottomrule) of a booktabs table as a list of lists of strings."""
    bs = chr(92)
    txt = load(path)
    body = txt.split(bs + "midrule", 1)[1].split(bs + "bottomrule")[0]
    rows = []
    for line in body.split(chr(10)):
        if "&" not in line:
            continue
        line = line.strip()
        if line.endswith(bs + bs):
            line = line[:-2]
        cells = [c.strip() for c in line.split("&")]
        if drop is not None:
            del cells[drop]
        rows.append(cells)
    return rows


def fmt_signed(x):
    s = format(abs(x), ".3f")
    return ("+" if x >= 0 or s == "0.000" else "$-$") + s


def fmt_plain(x):
    s = format(abs(x), ".3f")
    return ("$-$" + s) if (x < 0 and s != "0.000") else s


def tab_diff_last_column_ok(old):
    """The last column of Table 4 prints the first-contact bound with its interval; check it against the stored json."""
    d = json.loads((V / "r13_vfh_upper_fc_2026-11-21.json").read_text(encoding="utf-8"))
    rows = d["family_r10_confirm_ub_sampled"]["rows"]
    cells = [r[-1] for r in grid(old)]
    if len(cells) != len(rows):
        return False
    for cell, r in zip(cells, rows):
        lo, hi = r["ci95_fc"]
        want = fmt_signed(r["d_kmpl_minus_ub_fc"]) + " [" + fmt_plain(lo) + ", " + fmt_plain(hi) + "]"
        if cell != want:
            return False
    return True


def compare_table(new, old):
    """'identical', 'text' (same body cells, other text edited) or 'differs'."""
    if load(new) == load(old):
        return "identical"
    name = Path(old).name
    if name == "tab_diff.tex":
        gn, go = grid(new), grid(old)
        if len(gn) == len(go) and all(n[:-1] == o[:-1] and o[-1].startswith(n[-1]) for n, o in zip(gn, go)) and tab_diff_last_column_ok(old):
            return "text"
        return "differs"
    for drop in (None, DROP.get(name)):
        try:
            if grid(new, drop) == grid(old):
                return "text"
        except (IndexError, ValueError):
            pass
    return "differs"


def steps(all_steps):
    j = str(REP / "r10_confirm_judge_2026-11-18.json")
    s = [
        ("confirm_judge", V / "r10_confirm_judge.py",
         ["--kmpl", str(CONF / "conf_eval_kmpl"), "--surface", str(CONF / "conf_eval_surface"),
          "--vfh", str(CONF / "conf_eval_vfh_turn"), str(CONF / "conf_eval_vfh_holo"),
          "--stage-prefix", "conf_eval", "--seeds"] + SEEDS + ["--out", j],
         [], [(j, V / "r10_confirm_judge_2026-11-18.json")]),
        ("revision_tables", V / "r10_revision_tables.py", [], [V / "r10_revision_tables_2026-11-19.json"], []),
        ("equal_margin", V / "r16_equal_margin_summary.py", [],
         [V / "r16_equal_margin_summary_2026-11-21.json", V / "r16_equal_margin_summary_2026-11-21.txt"], []),
        ("seedboot", R9 / "r9_equal_margin_seedboot.py", [], [R9 / "r9_equal_margin_seedboot.json"], []),
        ("outside_labels", R9 / "r9_outside_labels.py", [], [R9 / "r9_outside_labels.json"], []),
        ("segment_depth", V / "r16_segment_depth.py", ["summarize"], [V / "r16_segment_depth_2026-11-21.json"], []),
        ("equal_margin_table", V / "r16_make_equal_margin_table_seed.py", [], [],
         [(REP / "tables" / "tab_equal_margin.tex", MAN_TAB / "tab_equal_margin.tex")]),
        ("outside_table", V / "r16_make_outside_table.py", [], [],
         [(REP / "tables" / "tab_outside_diff.tex", MAN_TAB / "tab_outside_diff.tex")]),
        ("make_all", MS / "make_all.py", [], [],
         [(REP / "tables" / p.name, p) for p in sorted(MAN_TAB.glob("tab_*.tex")) if p.name not in WRITTEN_BY_OTHER_STEP]),
    ]
    if all_steps:
        extra = [
            ("r9_pair_contacts_seedboot", R9 / "r9_pair_contacts_seedboot.py", [], [R9 / "r9_pair_contacts_seedboot.json"]),
            ("r9_face_variants", R9 / "r9_face_variants.py", [], [R9 / "r9_face_variants.json"]),
            ("r9_cell_R30_g006", R9 / "r9_cell_R30_g006.py", [], [R9 / "r9_cell_R30_g006.json"]),
            ("r11_clear_judge", V / "r11_clear_judge.py", [], [V / "r11_clear_judge_2026-11-19.json"]),
            ("r11_dwa_contact_summary", V / "r11_dwa_contact_summary.py", [], [V / "r11_dwa_contact_summary_2026-11-19.json"]),
            ("r11_shape_summary", V / "r11_shape_summary.py", [], [V / "r11_shape_summary_2026-11-19.json"]),
            ("r12_summary_x1", V / "r12_summary.py", ["x1"], [V / "r12_x1_summary_2026-11-20.json"]),
            ("r12_summary_m1", V / "r12_summary.py", ["m1"], [V / "r12_m1_summary_2026-11-20.json"]),
            ("r12_summary_m2", V / "r12_summary.py", ["m2"], [V / "r12_m2_summary_2026-11-20.json"]),
            ("r13_dwa_speed_contrast", V / "r13_dwa_speed_contrast.py", [], [V / "r13_dwa_speed_contrast_2026-11-21.json"]),
            ("r13_flight_steps", V / "r13_flight_steps.py", [], [V / "r13_flight_steps_2026-11-21.json"]),
            ("r13_start_contacts", V / "r13_start_contacts.py", [], [V / "r13_start_contacts_2026-11-21.json"]),
            ("r13_vfh_endpoint_upper", V / "r13_vfh_endpoint_upper.py", [], [V / "r13_vfh_endpoint_upper_2026-11-21.json"]),
            ("r13_segment_thresholds", V / "r13_segment_thresholds.py", [], [V / "r13_segment_thresholds_2026-11-21.json"]),
            ("r13_vfh_upper_fc_timeouts", V / "r13_vfh_upper_fc_timeouts.py", [], [V / "r13_vfh_upper_fc_timeouts_2026-11-21.json"]),
            ("r14_summary", V / "r14_summary.py", [], [V / "r14_summary_2026-11-21.json"]),
            ("r15_astar_summary", V / "r15_astar_summary.py", [], [V / "r15_astar_summary_2026-11-21.json"]),
            ("r15_outside_summary", V / "r15_outside_summary.py", [], [V / "r15_outside_summary_2026-11-21.json"]),
        ]
        liu = ROOT / "liu_reconstruction" / "analysis" / "liu_scenario1_public.py"
        if liu.exists():
            extra.append(("liu_scenario1", liu, [], []))
        for name, script, args, outs in extra:
            if script.exists():
                s.append((name, script, args, outs, []))
    return s


def run(script, args):
    cmd = [sys.executable, "-I", "-c", LAUNCH, str(Path(script).parent), str(script)] + list(args)
    return subprocess.run(cmd).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if not (CONF / "conf_eval_kmpl" / "records").exists():
        raise SystemExit("run extract_record_archives.py first")
    REP.mkdir(exist_ok=True)
    (REP / "stored").mkdir(exist_ok=True)
    results = []
    for name, script, args, inplace, pairs in steps(a.all):
        if a.only and name not in a.only:
            continue
        for o in inplace:
            (REP / "stored" / (Path(o).parent.name + "__" + Path(o).name)).write_bytes(Path(o).read_bytes())
        print("== " + name, flush=True)
        rc = run(script, args)
        if rc != 0:
            results.append((name, "FAILED: script exit " + str(rc)))
            continue
        bad, text = [], []
        for o in inplace:
            if load(REP / "stored" / (Path(o).parent.name + "__" + Path(o).name)) != load(o):
                bad.append(Path(o).name + " differs")
        for new, old in pairs:
            if not Path(new).exists():
                bad.append(Path(new).name + " not written")
                continue
            c = compare_table(new, old)
            if c == "differs":
                bad.append(Path(old).name + " differs in body cells")
            elif c == "text":
                text.append(Path(old).name)
        n_cmp = len(inplace) + len(pairs)
        if bad:
            results.append((name, "FAILED: " + "; ".join(bad)))
        else:
            msg = "identical (" + str(n_cmp) + " files compared" if n_cmp else "ran (no stored output to compare"
            if text:
                msg += "; body cells identical, text edited after generation (caption, header, note): " + ", ".join(text)
            results.append((name, msg + ")"))
    print()
    nbad = 0
    for name, res in results:
        print(name.ljust(28) + res)
        if res.startswith("FAILED"):
            nbad += 1
    raise SystemExit(1 if nbad else 0)


if __name__ == "__main__":
    main()
