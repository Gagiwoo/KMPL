"""Plan JSON generators for the validation_r10 tuning -> selection -> evaluation path.

CLI (run from the crescent directory):
    python -m validation_r10.plans tune --policy surface_apf --dyn R15 R30 --gamma 0 0.1 \\
        --seeds 901 902 903 904 905 --out tune_plan.json
    python -m validation_r10.plans select --plan tune_plan.json --records <run dir> --out selection.json
    python -m validation_r10.plans eval --selection selection.json --seeds 42 123 --out eval_plan.json

A tuning plan carries bank_meta (policy, axes, per-config idx) so selection can be redone from the plan
file alone. cfg_id is derived from the params only (hash of canonical JSON), never from bank order, so it is
stable if the bank is reordered or extended. Evaluation plans have one stage entry per (dyn, gamma) cell so
each cell runs its own chosen config. The runner reads every plan with expand_plan.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

CRESCENT = Path(__file__).resolve().parent.parent
POLICY_BANKS = {"surface_apf": ("make_apf_bank", "APF_AXES"), "vfh3d": ("make_vfh_bank", "VFH_AXES")}


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, allow_nan=False))


def cfg_id_from_params(policy, params):
    """Stable id: policy name plus 10 hex of sha256 over canonical params (idx excluded, tuples as lists)."""
    clean = _norm({k: v for k, v in params.items() if k != "idx"})
    digest = hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return f"{policy}-{digest[:10]}"


def _ordered(axes):
    """Axis order defines the meaning of idx, so it must survive JSON (sort_keys would destroy it)."""
    return {a: _norm(list(v)) for a, v in axes.items()}


def _finish_bank(policy, axes, entries):
    """entries: list of (params, idx) in bank order."""
    configs, seen = [], set()
    for n, (params, idx) in enumerate(entries):
        params = _norm({k: v for k, v in params.items() if k != "idx"})
        cid = cfg_id_from_params(policy, params)
        if cid in seen:
            raise ValueError(f"bank {policy}: duplicate params {params}")
        seen.add(cid)
        configs.append(dict(cfg_id=cid, bank_index=n, params=params, idx=list(idx)))
    return dict(policy=policy, axes=_ordered(axes), configs=configs)


def make_bank(policy, grid=None, axes=None):
    """Bank for surface_apf / vfh3d from the policies bank makers (axes overrides the module defaults).
    Any other policy (legacy_apf,...) needs grid: dict axis -> values, full factorial in dict order."""
    if grid is not None:
        names = list(grid)
        entries = [(dict(zip(names, vals)), idx)
                   for idx, vals in zip(itertools.product(*(range(len(grid[n])) for n in names)),
                                        itertools.product(*(grid[n] for n in names)))]
        return _finish_bank(policy, grid, entries)
    if policy not in POLICY_BANKS:
        raise ValueError(f"policy {policy!r} has no bank maker; pass grid=dict(axis -> values)")
    from validation_r10 import policies
    maker, axes_name = POLICY_BANKS[policy]
    axes = getattr(policies, axes_name) if axes is None else axes
    raw = getattr(policies, maker)(axes)
    return _finish_bank(policy, axes, [(c, c["idx"]) for c in raw])


def tuning_plan(name, bank, dyn, gamma, seeds, mission_sets=("inside",), max_steps=700, sense_radius=30.0,
                stage="tune"):
    """Plan for the tuning stage: every bank config x dyn x gamma x seeds x mission_sets."""
    return dict(name=name, max_steps=int(max_steps), sense_radius=float(sense_radius),
                bank_meta=dict(policy=bank["policy"], axes=bank["axes"], axis_order=list(bank["axes"])),
                stages=[dict(stage=stage, method=bank["policy"],
                             cfgs=[dict(cfg_id=c["cfg_id"], params=c["params"], idx=c["idx"])
                                   for c in bank["configs"]],
                             dyn=list(dyn), gamma=[float(g) for g in gamma],
                             seeds=[int(s) for s in seeds], mission_sets=list(mission_sets))])


def bank_from_plan(plan, stage="tune"):
    """Rebuild the bank object from a tuning plan (order = order in the plan's cfgs)."""
    sts = [s for s in plan["stages"] if s["stage"] == stage]
    if len(sts) != 1:
        raise ValueError(f"plan needs exactly one stage {stage!r}, found {len(sts)}")
    st = sts[0]
    configs = [dict(cfg_id=c["cfg_id"], bank_index=n, params=c["params"], idx=c.get("idx"))
               for n, c in enumerate(st["cfgs"])]
    meta = plan.get("bank_meta", {})
    axes = meta.get("axes")
    if axes is not None:
        axes = {a: axes[a] for a in meta["axis_order"]}
    return dict(policy=st["method"], axes=axes, configs=configs)


def eval_plan_from_selection(selection_doc, name, seeds, mission_sets=("inside",), method=None,
                             stage="eval", max_steps=700, sense_radius=30.0):
    """One stage entry per (dyn, gamma) cell with the cell's own chosen config.
    method defaults to the policy recorded in the selection meta."""
    method = method or selection_doc.get("meta", {}).get("policy")
    if not method:
        raise ValueError("method not given and not in selection meta")
    if not selection_doc["cells"]:
        raise ValueError("selection has no cells")
    stages = [dict(stage=stage, method=method,
                   cfgs=[dict(cfg_id=c["cfg_id"], params=c["params"])],
                   dyn=[c["dyn"]], gamma=[float(c["gamma"])],
                   seeds=[int(s) for s in seeds], mission_sets=list(mission_sets))
              for c in selection_doc["cells"]]
    return dict(name=name, max_steps=int(max_steps), sense_radius=float(sense_radius), stages=stages)


def fixed_eval_plan(name, method, params, dyn, gamma, seeds, cfg_id="fixed", mission_sets=("inside", "outside"),
                    max_steps=700, sense_radius=30.0, stage="eval"):
    """Untuned method (KMPL): the same params in every cell."""
    return dict(name=name, max_steps=int(max_steps), sense_radius=float(sense_radius),
                stages=[dict(stage=stage, method=method, cfgs=[dict(cfg_id=cfg_id, params=params)],
                             dyn=list(dyn), gamma=[float(g) for g in gamma], seeds=[int(s) for s in seeds],
                             mission_sets=list(mission_sets))])


def write_json(obj, path):
    from validation_r10.runner import atomic_write
    atomic_write(path, json.dumps(obj, indent=1, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser(description="R10 plan generator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--policy", required=True)
    t.add_argument("--grid", help="JSON dict axis -> values (for policies without a bank maker)")
    t.add_argument("--name", default=None)
    t.add_argument("--dyn", nargs="+", required=True)
    t.add_argument("--gamma", nargs="+", type=float, required=True)
    t.add_argument("--seeds", nargs="+", type=int, required=True)
    t.add_argument("--mission-sets", nargs="+", default=["inside"])
    t.add_argument("--max-steps", type=int, default=700)
    t.add_argument("--sense-radius", type=float, default=30.0)
    t.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--plan", required=True)
    s.add_argument("--records", required=True, help="run output folder holding records/")
    s.add_argument("--stage", default="tune")
    s.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--selection", required=True)
    e.add_argument("--name", default=None)
    e.add_argument("--seeds", nargs="+", type=int, required=True)
    e.add_argument("--mission-sets", nargs="+", default=["inside"])
    e.add_argument("--max-steps", type=int, default=700)
    e.add_argument("--sense-radius", type=float, default=30.0)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "tune":
        bank = make_bank(a.policy, grid=json.loads(a.grid) if a.grid else None)
        plan = tuning_plan(a.name or f"tune_{a.policy}", bank, a.dyn, a.gamma, a.seeds, a.mission_sets,
                           a.max_steps, a.sense_radius)
        write_json(plan, a.out)
        print(f"tuning plan: {len(bank['configs'])} configs, "
              f"{len(bank['configs']) * len(a.dyn) * len(a.gamma) * len(a.seeds) * len(a.mission_sets)} jobs")
    elif a.cmd == "select":
        from validation_r10 import runner
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        bank = bank_from_plan(plan, a.stage)
        st = [x for x in plan["stages"] if x["stage"] == a.stage][0]
        expected = [(d, g) for d in st["dyn"] for g in st["gamma"]]
        sel = runner.select_tuning(runner.load_records(a.records, a.stage), bank,
                                   expected_seeds=st["seeds"], expected_cells=expected)
        doc = runner.export_selection(sel, a.out, dict(policy=bank["policy"], stage=a.stage, plan=plan["name"],
                                                       records=str(a.records)))
        print(f"selected {len(doc['cells'])} cells, degenerate {doc['n_degenerate']}, on edge {doc['n_on_edge']}")
    else:
        doc = json.loads(Path(a.selection).read_text(encoding="utf-8"))
        plan = eval_plan_from_selection(doc, a.name or "eval_from_selection", a.seeds, a.mission_sets,
                                        max_steps=a.max_steps, sense_radius=a.sense_radius)
        write_json(plan, a.out)
        print(f"evaluation plan: {len(plan['stages'])} stages")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(CRESCENT))
    sys.exit(main())
