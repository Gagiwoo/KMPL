"""Compare a replay run from this package (--run-root) with the stored reference replay (data/external_liu/replay_a)."""
from pathlib import Path
import argparse, hashlib, json

ROOT = Path(__file__).resolve().parent
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", required=True, type=Path)
args = parser.parse_args()
reference = ROOT / "data/external_liu/replay_a"
checks = {}
for name in ("per_uav.csv", "summary.json"):
    expected = sha(reference / name)
    actual = sha(args.run_root / name)
    checks[name] = {"reference_sha256": expected, "clean_sha256": actual,
                    "exact_match": expected == actual}
result = {"status": "PASS" if all(x["exact_match"] for x in checks.values()) else "FAIL",
          "scope": "clean public-package replay; timing and runtime manifest excluded",
          "checks": checks}
print(json.dumps(result, indent=2, sort_keys=True))
raise SystemExit(0 if result["status"] == "PASS" else 1)
