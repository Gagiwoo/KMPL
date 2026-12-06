"""Recompute the code fingerprints recorded in provenance/release_comment_cleanup.json.

For every cleaned source file the sha256 of the packaged file and the AST fingerprint (docstrings removed, string constants blanked)
are recomputed and compared with the record. The fingerprint equals that of the original file (after the replacement of absolute
paths by package-relative paths), so the executable code is the code that produced the records. The code hashes stored in the run
records (code_sha256) are also recomputed from the original file hashes listed for each code version.

    python verify_code_fingerprint.py
"""
from pathlib import Path
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def fingerprint(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = ""
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


record = json.loads((ROOT / "provenance" / "release_comment_cleanup.json").read_text(encoding="utf-8"))
for item in record["files"]:
    path = ROOT / item["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["release_sha256"]:
        raise SystemExit("Release hash mismatch: " + item["path"])
    if fingerprint(path.read_text(encoding="utf-8")) != item["code_fingerprint"]:
        raise SystemExit("Code fingerprint mismatch: " + item["path"])
for letter, v in record["code_versions"].items():
    h = hashlib.sha256()
    for name, digest in sorted(v["original_file_sha256"].items()):
        h.update((name + "=" + digest + ";").encode())
    if h.hexdigest() != v["code_sha256"]:
        raise SystemExit("code_sha256 mismatch for code version " + letter)
print(json.dumps({"status": "PASS", "files": len(record["files"]), "code_versions": len(record["code_versions"])}))
