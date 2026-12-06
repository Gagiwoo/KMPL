"""Parallel, resumable runner of validation_r10 plus tuning selection.

CLI (run from the crescent directory):
    python -m validation_r10.runner --plan plan.json --out <dir> --workers N

Plan JSON:
    {"name": "...", "max_steps": 700, "sense_radius": 30.0,
     "stages": [{"stage": "tune", "method": "<policy class>", "cfgs": [{"cfg_id": "c0", "params": {...}}],
                 "dyn": ["R15"], "gamma": [0.1], "seeds": [1, 2], "mission_sets": ["inside"]}]}
`method` is a class name in validation_r10.policies (or a key of its POLICY_REGISTRY), or
"package.module:ClassName" for any importable class. The class is built as cls(**params).
One JSON record per episode, file name derived from (stage, method, cfg_id, dyn, gamma, seed,
mission_set). Existing records are skipped (resume). Worker failures are written to errors/ and
make the CLI exit nonzero; nothing is swallowed.
"""
import argparse
import hashlib
import importlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CRESCENT = HERE.parent
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
KEY_FIELDS = ("stage", "method", "cfg_id", "dyn", "gamma", "seed", "mission_set")


def set_determinism_env():
    """Must run before worker interpreters start (spawn children inherit os.environ)."""
    os.environ["PYTHONHASHSEED"] = "0"
    for name in THREAD_ENV:
        os.environ[name] = "1"


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.2)


def key_filename(key):
    parts = [str(key[f]) for f in KEY_FIELDS]
    name = "__".join(re.sub(r"[^A-Za-z0-9.+-]", "-", p) for p in parts)
    if len(name) > 180:
        name = name[:140] + "_" + hashlib.sha256(name.encode()).hexdigest()[:16]
    return name + ".json"


def expand_plan(plan):
    """Return a sorted, de-duplicated list of job dicts (key plus params and run settings)."""
    jobs, seen = [], set()
    for st in plan["stages"]:
        for cfg, dyn, gamma, seed, ms in itertools.product(st["cfgs"], st["dyn"], st["gamma"],
                                                           st["seeds"], st["mission_sets"]):
            key = dict(stage=st["stage"], method=st["method"], cfg_id=cfg["cfg_id"], dyn=dyn,
                       gamma=gamma, seed=int(seed), mission_set=ms)
            name = key_filename(key)
            if name in seen:
                raise ValueError(f"duplicate job key: {key}")
            seen.add(name)
            jobs.append(dict(key=key, params=cfg.get("params", {}),
                             max_steps=int(plan.get("max_steps", 700)),
                             sense_radius=float(plan.get("sense_radius", 30.0)), file=name))
    return sorted(jobs, key=lambda j: j["file"])


def resolve_policy_class(method):
    if ":" in method:
        module, cls = method.split(":", 1)
        return getattr(importlib.import_module(module), cls)
    policies = importlib.import_module("validation_r10.policies")
    registry = getattr(policies, "POLICY_REGISTRY", None)
    if registry is not None and method in registry:
        return registry[method]
    return getattr(policies, method)


def make_policy(method, params, dyn_key):
    """Factory names in policies.POLICIES go through policies.build_policy (needs dyn_key);
    everything else (module:Class, stubs) is built as cls(**params)."""
    if ":" not in method:
        policies = importlib.import_module("validation_r10.policies")
        factory = getattr(policies, "build_policy", None)
        if factory is not None and method in getattr(policies, "POLICIES", {}):
            return factory(method, params, dyn_key)
    return resolve_policy_class(method)(**params)


def run_job(job):
    """Executed in a worker. Returns (file, error_text_or_None)."""
    try:
        from validation_r10.engine import episode_r10
        from validation_r10.scenes import make_scene_r10
        key = job["key"]
        scene = make_scene_r10(key["gamma"], key["seed"], key["mission_set"])
        policy = make_policy(key["method"], job["params"], key["dyn"])
        result = episode_r10(scene, key["dyn"], policy, max_steps=job["max_steps"],
                             sense_radius=job["sense_radius"])
        record = dict(key=key, params=job["params"], max_steps=job["max_steps"],
                      sense_radius=job["sense_radius"], code_sha256=job["code_sha256"], result=result)
        atomic_write(Path(job["out"]) / "records" / job["file"],
                     json.dumps(record, sort_keys=True, allow_nan=False))
        return job["file"], None
    except BaseException as exc:
        import traceback
        text = traceback.format_exc()
        atomic_write(Path(job["out"]) / "errors" / (job["file"] + ".txt"), text)
        return job["file"], f"{type(exc).__name__}: {exc}"


DEPENDENCY_FILES = ("validation_r8/engine.py", "validation_r8/transition.py", "validation_r9/engine.py",
                    "scripts/exp_full_grid.py", "scripts/pilot_3d_solvability.py",
                    "scripts/nonholo_gate_N1.py", "algorithms/kinodynamic_planner.py",
                    "validation_r9_aux/wall_apf.py")


def source_hashes():
    """sha256 of every validation_r10 module plus the dependency files it imports (DEPENDENCY_FILES)."""
    out = {f"validation_r10/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(HERE.glob("*.py"))}
    for rel in DEPENDENCY_FILES:
        out[rel] = hashlib.sha256((CRESCENT / rel).read_bytes()).hexdigest()
    return out


def code_sha256():
    h = hashlib.sha256()
    for name, digest in sorted(source_hashes().items()):
        h.update(f"{name}={digest};".encode())
    return h.hexdigest()


def git_commit():
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CRESCENT, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git rev-parse failed: {out.stderr}")
    return out.stdout.strip()


def build_manifest(plan, jobs):
    seeds = sorted({j["key"]["seed"] for j in jobs})
    gammas = sorted({j["key"]["gamma"] for j in jobs})
    return dict(schema=1, git_commit=git_commit(), source_sha256=source_hashes(), seeds=seeds,
                densities=gammas, plan=plan, n_jobs=len(jobs),
                methods={f'{s["stage"]}/{s["method"]}': s["cfgs"] for s in plan["stages"]})


def run_plan(plan, out, workers=1):
    out = Path(out)
    jobs = expand_plan(plan)
    (out / "records").mkdir(parents=True, exist_ok=True)
    atomic_write(out / "manifest.json", json.dumps(build_manifest(plan, jobs), indent=1, sort_keys=True))
    code = code_sha256()
    todo = []
    for j in jobs:
        path = out / "records" / j["file"]
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            for field, want in (("params", j["params"]), ("max_steps", j["max_steps"]),
                                ("sense_radius", j["sense_radius"]), ("code_sha256", code)):
                if old.get(field) != want:
                    raise RuntimeError(f"existing record {j['file']} has {field}={old.get(field)!r}, "
                                       f"current job needs {want!r}; use a new output folder")
            continue
        todo.append(dict(j, out=str(out), code_sha256=code))
    status = dict(total=len(jobs), skipped_existing=len(jobs) - len(todo), done=0, failed=0, started=time.time())

    def write_status(final=False):
        atomic_write(out / "status.json", json.dumps(dict(status, final=final, updated=time.time()), indent=1))
    write_status()
    errors = []
    if todo:
        set_determinism_env()
        if workers <= 1:
            results = map(run_job, todo)
            ctx_pool = None
        else:
            ctx_pool = mp.get_context("spawn").Pool(workers)
            results = ctx_pool.imap_unordered(run_job, todo)
        try:
            for name, err in results:
                if err is None:
                    status["done"] += 1
                else:
                    status["failed"] += 1
                    errors.append((name, err))
                write_status()
        finally:
            if ctx_pool is not None:
                ctx_pool.close()
                ctx_pool.join()
    write_status(final=True)
    if errors:
        raise RuntimeError(f"{len(errors)} jobs failed, first: {errors[0]}")
    return status


def bank_configs(bank):
    """bank: dict axis -> sorted values. Returns list of dicts (axis order = dict order), bank order = product."""
    axes = list(bank)
    for a in axes:
        if list(bank[a]) != sorted(bank[a]):
            raise ValueError(f"bank axis {a} must be sorted")
    out = []
    for idx, values in enumerate(itertools.product(*(bank[a] for a in axes))):
        out.append(dict(cfg_id=f"c{idx:05d}", bank_index=idx, params=dict(zip(axes, values))))
    return out


def edge_flags(params, bank):
    """Per axis: 'min', 'max', or None. Single-value axes never count as edge."""
    flags = {}
    for a, vals in bank.items():
        if len(vals) < 2 or params[a] not in (vals[0], vals[-1]):
            flags[a] = None
        else:
            flags[a] = "min" if params[a] == vals[0] else "max"
    return flags


def _norm(x):
    """JSON round trip: tuples become lists, so params from a bank and from a record compare equal."""
    return json.loads(json.dumps(x, sort_keys=True, allow_nan=False))


def _bank_parts(bank):
    """Return (configs, axes, policy). Accepted forms:
    - dict axis -> sorted values (original form, ids from bank_configs)
    - dict from plans.make_bank (keys policy, axes, configs)
    - list of config entries (cfg_id, bank_index, params); no axes, so no edge information."""
    if isinstance(bank, dict) and "configs" in bank:
        configs, axes, policy = list(bank["configs"]), bank.get("axes"), bank.get("policy")
    elif isinstance(bank, dict):
        configs, axes, policy = bank_configs(bank), {a: list(v) for a, v in bank.items()}, None
        for c in configs:
            c["idx"] = [list(axes[a]).index(c["params"][a]) for a in axes]
    else:
        configs, axes, policy = list(bank), None, None
    ids = [c["cfg_id"] for c in configs]
    if len(set(ids)) != len(ids):
        raise ValueError("bank has duplicate cfg_id")
    return configs, axes, policy


def _edge_flags_idx(cfg, axes):
    """Per axis 'min' | 'max' | None through policies.edge_axes (the lower end of structural-off axes is
    not an edge there); falls back to a local rule if the helper does not exist. Single-value axes are
    never edges."""
    policies = importlib.import_module("validation_r10.policies")
    helper = getattr(policies, "edge_axes", None)
    if helper is not None:
        hit = {a: side for a, side in helper(cfg, axes)}
    else:
        hit = {}
        for a, k in zip(axes, cfg["idx"]):
            if k == len(axes[a]) - 1:
                hit[a] = "upper"
            elif k == 0:
                hit[a] = "lower"
    names = {"lower": "min", "upper": "max"}
    return {a: (names[hit[a]] if a in hit and len(axes[a]) > 1 else None) for a in axes}


def select_tuning(records, bank, require_full_bank=True, expected_seeds=None, expected_cells=None):
    """Per (dyn, gamma): maximize total reached_first_contact over tuning seeds; ties by fewer total
    obstacle-contact steps, then smaller mean final distance to goal, then bank order.

    Hardening (all raise ValueError, nothing is skipped silently):
    - every record's cfg_id is in the bank and its stored params equal the bank params for that cfg_id
    - one stage and (if the bank names a policy) one method; no duplicate record keys
    - within a (dyn, gamma) cell every config has exactly the same (seed, mission_set) set
    - with require_full_bank every bank config has records in every cell
    - expected_seeds / expected_cells (optional) must equal what is found
    Tie handling: tie = configs whose (reached, contacts, mean distance) equal the best exactly (floats of
    bit-identical episodes). If ALL configs tie, the cell is degenerate: the first config in bank order is
    chosen by the declared rule, on_edge is forced False (a bank-order pick is always an axis corner and
    says nothing about the bank range), and degenerate=True is reported. gamma 0 is flagged gamma_zero."""
    configs_list, axes, policy = _bank_parts(bank)
    configs = {c["cfg_id"]: c for c in configs_list}
    records = list(records)
    if not records:
        raise ValueError("no tuning records")
    stages = {r["key"].get("stage") for r in records}
    methods = {r["key"].get("method") for r in records}
    if len(stages) != 1 or len(methods) != 1:
        raise ValueError(f"records mix stages {stages} or methods {methods}")
    if policy is not None and methods != {policy}:
        raise ValueError(f"records method {methods} does not match bank policy {policy!r}")
    cells, seen = {}, set()
    for rec in records:
        k, r = rec["key"], rec["result"]
        cid = k["cfg_id"]
        if cid not in configs:
            raise ValueError(f"record cfg_id {cid} is not in the bank")
        if "params" not in rec or _norm(rec["params"]) != _norm(configs[cid]["params"]):
            raise ValueError(f"record {cid} params {rec.get('params')!r} differ from bank "
                             f"{configs[cid]['params']!r}")
        ident = (cid, k["dyn"], k["gamma"], k["seed"], k.get("mission_set"))
        if ident in seen:
            raise ValueError(f"duplicate record {ident}")
        seen.add(ident)
        cell = cells.setdefault((k["dyn"], k["gamma"]), {})
        t = cell.setdefault(cid, dict(reached=0, contacts=0, dist=0.0, uavs=0, episodes=0, units=set()))
        t["reached"] += r["reached_first_contact_count"]
        t["contacts"] += r["obstacle_contact_steps"]
        t["dist"] += r["final_distance_sum"]
        t["uavs"] += r["n_uav"]
        t["episodes"] += 1
        t["units"].add((k["seed"], k.get("mission_set")))
    if expected_cells is not None and set(map(tuple, expected_cells)) != set(cells):
        raise ValueError(f"cells found {sorted(cells)} differ from expected "
                         f"{sorted(map(tuple, expected_cells))}")
    selected = {}
    for cell_key, cell in sorted(cells.items()):
        union = set().union(*(t["units"] for t in cell.values()))
        for cid, t in cell.items():
            if t["units"] != union:
                raise ValueError(f"cell {cell_key}: config {cid} lacks (seed, mission_set) "
                                 f"{sorted(union - t['units'], key=str)}")
        if expected_seeds is not None and {u[0] for u in union} != set(expected_seeds):
            raise ValueError(f"cell {cell_key}: seeds {sorted({u[0] for u in union})} differ from "
                             f"expected {sorted(expected_seeds)}")
        if require_full_bank:
            absent = sorted(set(configs) - set(cell))
            if absent:
                raise ValueError(f"cell {cell_key}: {len(absent)} bank configs have no records, "
                                 f"first {absent[0]}")

        def score(cid):
            t = cell[cid]
            return (-t["reached"], t["contacts"], t["dist"] / t["uavs"])

        def rank(cid):
            return score(cid) + (configs[cid]["bank_index"],)
        best = min(cell, key=rank)
        tied = sorted((c for c in cell if score(c) == score(best)), key=lambda c: configs[c]["bank_index"])
        degenerate = len(tied) == len(cell)
        cfg = configs[best]
        flags = None if axes is None else _edge_flags_idx(cfg, axes)
        totals = {x: v for x, v in cell[best].items() if x != "units"}
        selected[cell_key] = dict(
            cfg_id=best, params=cfg["params"], totals=totals, edge=flags,
            on_edge=(False if degenerate or flags is None else any(v is not None for v in flags.values())),
            n_configs=len(cell), n_units=len(union),
            tie=dict(n_tied=len(tied), tied_cfg_ids=tied,
                     rule="reached desc, contacts asc, mean final distance asc, bank order asc"),
            degenerate=degenerate, gamma_zero=(cell_key[1] == 0))
    return selected


def selection_to_json(selection, meta=None):
    """JSON-safe document (cells as a list sorted by dyn, gamma). meta: free dict (policy, stage,...)."""
    cells = [dict(dyn=d, gamma=g, **v) for (d, g), v in sorted(selection.items())]
    return dict(schema=1, meta=dict(meta or {}), cells=_norm(cells),
                n_degenerate=sum(1 for c in cells if c["degenerate"]),
                n_on_edge=sum(1 for c in cells if c["on_edge"]))


def export_selection(selection, path, meta=None):
    doc = selection_to_json(selection, meta)
    atomic_write(path, json.dumps(doc, indent=1, sort_keys=True))
    return doc


def selection_to_eval_plan(selection_doc, **kw):
    """Evaluation plan with one stage entry per (dyn, gamma) cell, each using its own chosen config.
    kw goes to plans.eval_plan_from_selection (name, seeds, mission_sets, method, stage, max_steps...)."""
    from validation_r10 import plans
    return plans.eval_plan_from_selection(selection_doc, **kw)


def load_records(out, stage=None):
    recs = []
    for p in sorted((Path(out) / "records").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if stage is None or rec["key"]["stage"] == stage:
            recs.append(rec)
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description="R10 parallel runner")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    status = run_plan(plan, a.out, a.workers)
    print(json.dumps(status))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(CRESCENT))
    sys.exit(main())
