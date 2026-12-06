"""Check every file of this package against SHA256SUMS.txt (file integrity only; no analysis is run).

    python verify_release.py

Folders created by the reproduction steps (runs/ records, reproduced/, __pycache__) are not part of the list and are ignored,
except that every file named in SHA256SUMS.txt must be present and unchanged.
"""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
bad = 0
n = 0
listed = set()
for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, name = line.split(" *", 1)
    listed.add(name)
    p = ROOT / name
    if not p.exists():
        print("missing: " + name)
        bad += 1
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    n += 1
    if h.hexdigest() != digest:
        print("changed: " + name)
        bad += 1
ignore_top = ("reproduced", "__pycache__", ".git")
for p in ROOT.rglob("*"):
    if not p.is_file() or "__pycache__" in p.parts:
        continue
    rel = p.relative_to(ROOT).as_posix()
    top = rel.split("/")[0]
    if rel in listed or rel == "SHA256SUMS.txt" or top in ignore_top:
        continue
    if rel.startswith("runs/") and rel not in listed:
        continue
    if rel.startswith("11_validation/") or rel.startswith("04_review/"):
        if rel.endswith((".pyc",)):
            continue
    print("not listed: " + rel)
    bad += 1
print(str(n) + " files checked, " + str(bad) + " problems")
raise SystemExit(1 if bad else 0)
