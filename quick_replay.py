"""Quick check: replay a few stored episodes with the packaged code and compare the result fields with the stored records.

    python quick_replay.py [--only LABEL ...]

Needs the extracted records (extract_record_archives.py). For each stored record the code version that produced it is assembled in a
temporary folder (code/crescent plus the files of code/variants/<version> where that version differs), the scene and policy are built
from the key and parameters of the record, one episode is run, and every field of `result` except elapsed_seconds is compared with
the stored value. No manifest and no git repository is needed (the runner only needs git to write its manifest, which is not used here).
The default episodes take about 30 seconds in total: KMPL, VFH+, the surface-distance APF and KMPL with the margin.
Exit code 1 if any field differs.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
VARIANTS = ROOT / "code" / "variants"

CASES = [
    ("KMPL", "confirm/conf_eval_kmpl", "holo", 0.2, 5007, "inside", "D_20261117"),
    ("VFH+", "confirm/conf_eval_vfh_turn", "R30", 0.2, 5029, "inside", "D_20261117"),
    ("surface-distance APF", "confirm/conf_eval_surface", "R30", 0.2, 5029, "inside", "D_20261117"),
    ("KMPL with margin", "r16/r16c_kmplH", "holo", 0.2, 5029, "inside", "H_20261120"),
]

CHILD = r"""
import sys, json
tree, rec_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, tree)
rec = json.loads(open(rec_path, encoding="utf-8").read())
from validation_r10 import runner
from validation_r10.engine import episode_r10
from validation_r10.scenes import make_scene_r10
key = rec["key"]
scene = make_scene_r10(key["gamma"], key["seed"], key["mission_set"])
policy = runner.make_policy(key["method"], rec["params"], key["dyn"])
result = episode_r10(scene, key["dyn"], policy, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"])
sys.stdout.write("RESULT_JSON" + json.dumps(result, sort_keys=True, allow_nan=False))
"""


def find_record(folder, dyn, gamma, seed, ms):
    for f in sorted((RUNS / folder / "records").glob("*.json")):
        if f"__{dyn}__" not in f.name:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        k = r["key"]
        if k["dyn"] == dyn and abs(float(k["gamma"]) - gamma) < 1e-9 and k["seed"] == seed and k["mission_set"] == ms:
            return f, r
    raise SystemExit("stored record not found in " + folder + " (run extract_record_archives.py first)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    bad = 0
    with tempfile.TemporaryDirectory(prefix="kmpl_qr_") as tmp:
        trees = {}
        for label, folder, dyn, gamma, seed, ms, ver in CASES:
            if a.only and label not in a.only:
                continue
            if ver not in trees:
                t = Path(tmp) / ver
                shutil.copytree(ROOT / "code" / "crescent", t / "crescent", ignore=shutil.ignore_patterns("__pycache__"))
                v = VARIANTS / ver / "crescent"
                if v.exists():
                    shutil.copytree(v, t / "crescent", dirs_exist_ok=True)
                trees[ver] = t / "crescent"
            f, rec = find_record(folder, dyn, gamma, seed, ms)
            t0 = time.time()
            p = subprocess.run([sys.executable, "-I", "-c", CHILD, str(trees[ver]), str(f)], env=env, capture_output=True, text=True)
            if p.returncode != 0 or "RESULT_JSON" not in p.stdout:
                print(label + ": FAILED to run\n" + p.stderr[-800:])
                bad += 1
                continue
            new = json.loads(p.stdout.split("RESULT_JSON", 1)[1])
            old = rec["result"]
            diff = [k for k in sorted(set(old) | set(new)) if k != "elapsed_seconds" and old.get(k) != new.get(k)]
            status = "identical" if not diff else "DIFFERS in " + ", ".join(diff)
            print(f"{label:22s} {dyn:5s} gamma {gamma:<5} seed {seed} {ms}: {len(old) - 1} result fields, {status} ({time.time() - t0:.0f} s)")
            bad += bool(diff)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
