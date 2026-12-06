"""Extract the solid record archives (runs_archives/*.tar.xz) into runs/ and check every archive sha256 and member count.

    python extract_record_archives.py

On Windows the package folder path must be short (the system limit is 260 characters; the script checks this before extracting).
"""
from pathlib import Path
import hashlib
import json
import os
import tarfile

ROOT = Path(__file__).resolve().parent
inventory = json.loads((ROOT / "provenance" / "record_archives.json").read_text(encoding="utf-8"))
longest = 0
for item in inventory["archives"]:
    with tarfile.open(ROOT / item["archive"], "r:xz") as tf:
        for name in tf.getnames():
            longest = max(longest, len(item["extract_to"]) + 1 + len(name))
if os.name == "nt" and len(str(ROOT)) + 1 + longest > 259:
    raise SystemExit("The package folder path is too long for Windows (" + str(len(str(ROOT))) + " characters; the longest file inside needs "
                     + str(longest) + " more). Move the folder " + ROOT.name + " to a shorter path (its full path must be at most "
                     + str(259 - 1 - longest) + " characters) and run this script again. Nothing was extracted.")
total = 0
for item in inventory["archives"]:
    arc = ROOT / item["archive"]
    h = hashlib.sha256()
    with open(arc, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != item["sha256"]:
        raise SystemExit("archive checksum mismatch: " + item["archive"])
    target = (ROOT / item["extract_to"]).resolve()
    with tarfile.open(arc, "r:xz") as tf:
        members = tf.getmembers()
        if len(members) != item["member_count"]:
            raise SystemExit("member count mismatch: " + item["archive"])
        for m in members:
            dest = (target / m.name).resolve()
            if target not in dest.parents:
                raise SystemExit("unsafe member name: " + m.name)
        try:
            tf.extractall(target, filter="data")
        except TypeError:
            tf.extractall(target)
    total += len(members)
    print(item["label"] + ": " + str(len(members)) + " files")
print("extracted " + str(total) + " files into " + str(ROOT / "runs"))
