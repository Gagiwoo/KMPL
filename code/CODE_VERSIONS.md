# Code versions of the runs

`code/crescent/` holds the latest version of the evaluation code: the import closure of the evaluation engine, the policies (KMPL, the surface-distance APF, VFH+, the
dynamic-window variants), the scene generator and the runner, plus its tests. The other versions differ only in a few files of
`validation_r10/`; those files are in `code/variants/<letter>_<date>/crescent/validation_r10/`. To run a record-producing job of another version, copy its files over the
latest tree. Letters name the code versions in the file correspondence below and in `provenance/release_comment_cleanup.json`.

Every run record stores `code_sha256`, computed over every `validation_r10/*.py` and eight dependency files of the version that ran it. These values, and the hashes of the
original files that enter them, are listed per version in `provenance/release_comment_cleanup.json` (`code_versions`); `python verify_code_fingerprint.py` recomputes them.
The packaged source files were cleaned of comments, development notes in docstrings, and message text (the executable code is unchanged: the AST fingerprint, docstrings removed and string constants blanked, is
identical to that of the original), so the hash of a packaged file differs from the original hash that the record refers to.

| Version | code_sha256 | Used for (folders under runs/) | Files that differ from the latest version |
|---|---|---|---|
| D (2026-11-17) | `d38e0a9a9824...` | main evaluation and tuning: confirm/conf_eval_*, confirm/r5_2, r15/r5; the Hybrid A* search and the contact replays use this version | validation_r10/policies.py, validation_r10/scenes.py |
| F (2026-11-19) | `ae6c886cafac...` | KMPL with margin delta (kmpl_clear): r11/r11_clear, r11/r11_h, r15/r6 | validation_r10/policies.py, validation_r10/scenes.py |
| G (2026-11-19) | `8aab765826cc...` | non-uniform scenes (weakly clustered, chains): r11/r11_shape | validation_r10/policies.py, validation_r10/scenes.py |
| H (2026-11-20) | `b3588fd3aaa4...` | r12/* (rollout variants with margin, layouts, further seeds), r16/* (same-margin comparison) | validation_r10/scenes.py |
| I (2026-11-21) | `ab00b06942da...` | latest version: strongly clustered scenes r14/*; scene generator for Figure 3 | (latest version; files under code/crescent) |

Records of `r13_measure` and the `r16` replays are outputs of replay scripts run with the code of version D or H.
Code versions B and C were used only for development runs before the evaluation; they are not included.
