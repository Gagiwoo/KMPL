# KMPL: evaluation code, configurations, seeds and records

This repository holds the evaluation code, configurations, seed lists, stored episode-level records and analysis scripts of the article

> Kim, D.Y.; Park, J.H.; Park, S.C. Motion-Primitive Lookahead Versus Potential-Field and Histogram-Based Avoidance for Turn-Rate-Constrained UAVs: A Density–Dynamics Evaluation. *Drones* **2026**, *10*, 911. https://doi.org/10.3390/drones10120911

Archived on Zenodo: https://doi.org/10.5281/zenodo.24961682 (all versions; version 1.0.1: https://doi.org/10.5281/zenodo.24961685).

It also maps every table and figure of the article to the scripts and records that produce it: start with `MANUSCRIPT_MAP.md`.
The content is that of Supplementary File S1 of the article, with the development notes in the sources and the development-only runs removed (see "Source cleaning" and "Not included").
The analysis plan fixed before the evaluation runs (File S2) is in `analysis_plan/`.

The evidence is simulation only. Nothing here is a safety certificate or a flight validation.

## What was evaluated

Main evaluation: four dynamics models (holonomic reference, minimum turning radius 7.5, 14.6 and 30 m), ten obstacle densities (0 to 0.20),
15 UAVs per episode, 30 evaluation seeds (5001-5030); the reactive methods are tuned on 10 separate seeds (3001-3010). Compared: KMPL, VFH+, a surface-distance APF
(plus a center-distance APF with a wall term and the original APF as secondary arms). Further parts: missions outside the climb envelope, the segment-based contact rule,
rollout variants (DWA with fixed speed and with speed sampling, KMPL with 75 directions), non-uniform obstacle layouts, the Hybrid A* path check,
timing measurements, the same-margin comparison with the depth replay, and further seeds 6001-6030.

## Layout

```
README.md, MANUSCRIPT_MAP.md, LICENSE, LICENSE-DATA.md, CITATION.cff, requirements.txt, SHA256SUMS.txt
verify_release.py              file integrity check against SHA256SUMS.txt
verify_code_fingerprint.py     checks the source files against their recorded hashes and AST fingerprints
extract_record_archives.py     extracts runs_archives/*.tar.xz into runs/ (checks archive sha256 and member counts)
reproduce_aggregation.py       recomputes aggregates and tables from the records and compares them with the stored ones
quick_replay.py                replays a few stored episodes with the packaged code and compares every result field
RUN_COMMANDS.md                general form of the commands that produced the runs
code/crescent/                 evaluation code (engine, policies, scene generator, runner) and its tests
code/variants/                 files that differ in the other code versions of the runs; see code/CODE_VERSIONS.md
11_validation/                 analysis, plan, replay and summary scripts with their stored json/csv/txt outputs; numbers/: seed-level checks
manuscript_scripts/            table and figure generators
manuscript/                    table and figure files of the article (for comparison) and the Figure 1 source
liu_reconstruction/            reconstruction of a published APF evaluation (Appendix F): scripts and raw replays
analysis_plan/                 File S2 (analysis plan fixed before the evaluation runs), pdf and tex
runs/                          small run files (plans, manifests, selection outputs); extracted records land here
runs_archives/                 29 .tar.xz archives with 24,354 episode-level record files (25 MB packed, 250 MB unpacked)
provenance/                    release_comment_cleanup.json, record_archives.json, excluded_runs.json
```

## Reproduction order

Environment: Python 3.13.5, NumPy 2.2.6, SciPy 1.15.3, Gymnasium 1.2.2, Matplotlib 3.10.0, pandas 2.2.3 (see `requirements.txt`; the runs were made on Windows).
Set `OMP_NUM_THREADS=1` (and the MKL, OpenBLAS and NumExpr equivalents) for a closer replay. No GPU and no learning library is used.

```text
python verify_release.py                    # 1. file integrity
python verify_code_fingerprint.py           # 2. source files against the recorded fingerprints
python extract_record_archives.py           # 3. unpack the records into runs/
python reproduce_aggregation.py             # 4. recompute Table 4, the main table inputs, Table 8 with its seed-level intervals, the outside labels, the depth analysis and all table files; compare with the stored copies
python reproduce_aggregation.py --all       # 5. (optional) also the remaining aggregation scripts
python quick_replay.py                      # 6. replay four stored episodes with the packaged code (about 30 seconds)
```

Run `verify_release.py` before step 4: the reproduction rewrites the stored json files of `11_validation/` in place (their values are compared with the saved copy in `reproduced/stored/`).
Step 4 writes tables and figures to `reproduced/` and compares the regenerated tables with `manuscript/tables/`. No policy episode is run.
On Windows, clone or unpack into a short path: the longest path inside the repository is 136 characters and the system limit is 260, so the repository folder itself must have a full path of at most 122 characters. `extract_record_archives.py` checks this before it extracts anything.
Scripts marked level C in `MANUSCRIPT_MAP.md` (replays, Hybrid A* search, timing benchmarks, and the run and plan scripts) need the simulator and the code version of the run; the general form of the commands is in `RUN_COMMANDS.md`.
A fresh run writes new records and a new manifest; it does not resume the stored runs. The runner writes a manifest that records the git commit, so a fresh run must be started inside a git repository (or with `GIT_DIR` set).

### Quick check: replay stored episodes

`python quick_replay.py` assembles the code version that produced each record (`code/crescent` plus the files of `code/variants/<version>`), rebuilds the scene and the policy from the key and parameters of four stored evaluation records
(KMPL, VFH+, the surface-distance APF, and KMPL with the margin), runs one episode each, and compares every field of the stored `result` except `elapsed_seconds`. No git repository and no manifest are needed.
This shows that the packaged code replays the stored records; it does not replace the full runs.

## Source cleaning

The '#' comments of the Python sources were removed, and docstrings were rewritten to describe what the code does (development history, dates and working notes were removed). Message strings were shortened in File S1 already. The executable code is unchanged:
`provenance/release_comment_cleanup.json` records, per source file, the sha256 of the original used for the runs, of the original after the path replacement, and of the packaged file, and the AST fingerprint (docstrings removed and string constants blanked), which is identical for the original and the packaged file; `verify_code_fingerprint.py` recomputes all of them.
One exception: in `11_validation/r13_pitch_collapse_eval.py` the comparison with a development output (field `old_dev_values`) was removed from the code and from its stored output; the measurement is unchanged, and the new fingerprint is recorded with a note.
The original scripts contain absolute paths of the authors' machine; here they are replaced by paths relative to the repository root (`11_validation/` and `manuscript_scripts/` find `runs/` and `code/` one level above themselves).
The code hashes stored in the records (`code_sha256`) are computed over the original files; the same json lists them per code version, so a record can be matched to its version.

## Article terms and repository names

| Article term | Name in the repository |
|---|---|
| evaluation seeds 5001-5030, tuning seeds 3001-3010 | stage names conf_eval_* and conf_tune_*; seeds in the plan files runs/confirm/*_plan.json |
| main evaluation (Tables 3-7) | run folders runs/confirm/conf_eval_*; code version D |
| KMPL | method kmpl, configuration id `frozen` (KMPLPolicy in validation_r10/policies.py) |
| KMPL with margin delta (Equation 4) | method kmpl_clear (code versions F and H, policies.py); in r16 the wrapper MarginView of r16_equal_margin_policy.py |
| VFH+ | vfh3d (VFHPlus3D) |
| surface-distance APF | surface_apf (SurfaceAPF, surface mode) |
| center-distance APF with wall term | center_wall (SurfaceAPF in the center-distance mode with the wall term; runs conf_eval_center_wall) |
| original APF | legacy_apf (LegacyAPF; runs conf_eval_legacy) |
| DWA with fixed speed / with speed sampling / KMPL with 75 directions | dwa_s1 / dwa_s2 / kmpl_k75 (DWAPolicy, KMPLPolicy with 75 directions) |
| outside missions | mission_set outside |
| weakly clustered / chains / strongly clustered layout | mission sets inside_cluster / inside_chain / inside_cluster_strong (scenes.py of code versions G and I) |
| further seeds 6001-6030 | runs r12/r12_x1 and r16/r16b_x1 |
| rollout variants | runs r11/r11_clear (margin), r12/r12_m1 (variants with margin), confirm/conf_eval_{kmpl_k75,dwa_s1,dwa_s2} |
| horizon comparison (Table A3) | runs r11/r11_h and r15/r6 |
| path check (Table 11) | confirm/diag_astar_R*.json (r10_hybrid_astar.py) |
| segment contact rule | continuous contact check of r10_contact_check.py; stored as confirm/diag_contact_check*.json |
| same margin for all methods (Table 8) | runs r16/* |
| code versions | code/crescent and code/variants; see code/CODE_VERSIONS.md for the version of each run folder |

The prefixes r10 to r16 in script and folder names are the names under which the scripts and runs were made; they are kept because the stored records and outputs refer to them.

## Records

Each record (one JSON file per method, configuration, dynamics model, density, seed and mission set) holds the key, the planner parameters, the maximum number of steps (700), the sensing radius,
the code hash, and the episode result: counts of reached, strict and boundary-failed UAVs, the scene hashes, execution checks, and one entry per UAV
(`outcome`, `first_contact_step`, `reached`, `reached_first_contact`, `terminal_step`, final position and velocity, path length, mission geometry).
No step-level trajectories were stored by the runs; the replay scripts regenerate traces from the stored records when a step-level quantity is needed (see `11_validation/r13_replay_common.py`).

## Not included

- **Tuning records** (154,820 tuning records of the main evaluation). The setting lists (`runs/confirm/conf_tune_*_plan.json`),
  the selection outputs (`runs/confirm/select_*.txt`, `11_validation/r10_confirm_edge_*.json`) and the evaluation plans with their sha256 values (`runs/confirm/eval_plan_hashes.txt`) are included, so the selections can be inspected and the evaluation reproduced; the selection step itself cannot be recomputed without these records. The tuning records of the extended-range re-selection (Table A2) are included (`runs/confirm/r5_2/r5_2_tune`, `runs/r15/r5/r5_tune`).
- **Development runs** made before the evaluation to fix the analysis plan (seeds 1 to 2024, code versions B and C). No number of the article comes from them; File S2, Section 10 reports two development comparisons from them, which cannot be recomputed from this repository. The setting lists of four development tuning plans are kept (`runs/dev_A_plan.json`, `runs/dev_tune_*_plan.json`, `runs/ladder/dev_tune_center_wall_plan.json`) because `11_validation/r10_confirm_plans.py` builds the setting ranges of the main tuning from them.
- The scripts and data of the original submission (primary 20-condition grid, RS-APF, climb stratification); the reconstruction of the published APF evaluation (Appendix F) is repeated in `liu_reconstruction/`.
- Run-control and progress files, logs, and `__pycache__`.
- Level C scripts also need `psutil` (timing scripts) and PyMuPDF (Figure 1 source).
- The `git_commit` field of the run manifests refers to the authors' working repository; `code_sha256` identifies the code (see `code/CODE_VERSIONS.md`).
- Two result summaries (`11_validation/r10_hybrid_astar_result_2026-11-19.md`, `r10_r5_2_result_2026-11-19.md`) are plain-text copies of tables; the table scripts read their numbers as a cross-check.

These parts are available from the corresponding author on request.

## Reproduction check

Run on 2026-12-07 on Windows 10 with Python 3.13.5 (NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.0, pandas 2.2.3), from a fresh copy of this repository, with `python -I`:

| Step | Result |
|---|---|
| `verify_release.py` | all files match SHA256SUMS.txt |
| `verify_code_fingerprint.py` | 98 source files: release hashes and AST fingerprints match; code_sha256 of the 5 code versions recomputed |
| `extract_record_archives.py` | 24,354 record files extracted, archive hashes and member counts match |
| `reproduce_aggregation.py --all` | every stored json identical (Table 4 with permutation p-values and bootstrap intervals, main table inputs, Table 8 and its seed-level intervals, outside labels, depth analysis, and the further aggregation scripts); of the 16 table files compared with `manuscript/tables/`, 8 are identical as files and 8 have identical body cells with captions, headers or notes edited after generation (see MANUSCRIPT_MAP.md); Table 8 and Table A6 identical as files; Appendix F rates recomputed from the raw replays; `r13_pitch_collapse_eval.py summarize` reproduces its stored json |
| `quick_replay.py` | four stored episodes (KMPL, VFH+, surface-distance APF, KMPL with margin): all 37 result fields identical |
| `pytest code/crescent/tests` | all tests pass inside a git repository, except `test_interface_conformance` (2 cases), which checks the policy list of code version D: on the latest tree, which adds the margin and horizon variants, it fails; on code version D (`code/crescent` plus `code/variants/D_20261117`) all 33 policy tests pass |

Not checked here: the scripts of level C in `MANUSCRIPT_MAP.md` (replays, Hybrid A* search, timing, policy runs), the selection of the tuned settings (tuning records are not included), and the numbers quoted in the running text of the article.

## License and citation

Code: MIT License (`LICENSE`). Data and documentation: CC BY 4.0 (`LICENSE-DATA.md`). The article is under its own terms. Please cite the article (`CITATION.cff`).
