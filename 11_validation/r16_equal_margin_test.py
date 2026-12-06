"""Equal-margin comparison (runs/r16): delta = 0 must reproduce the stored confirmatory records exactly.

Run from the crescent directory of code version H with this folder on PYTHONPATH (the code is only read):
    cd <code version H>/crescent
    PYTHONPATH="<package root>/11_validation" python <this file> [--n 2] [--methods vfh3d surface_apf kmpl]
or with pytest (default n = 2 per method, all three methods; the kmpl episodes take about 100 s each).

Checks
  1. unit: MarginView hands radii + delta to the inner policy, and the very same array when delta = 0.
  2. replay: for n stored records per method (R15, gamma 0.10, inside, seeds 5001..), the episode run with
     delta = 0 (MarginView for vfh3d / surface_apf, kmpl_clear with clearance 0.0 for KMPL) equals the stored
     result in every field except elapsed_seconds (json round-trip compared as exact text).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
STORED = {"vfh3d": "conf_eval_vfh_turn", "surface_apf": "conf_eval_surface", "kmpl": "conf_eval_kmpl"}
CELL = dict(dyn="R15", gamma=0.1, mission_set="inside")


def unit_test():
    from r16_equal_margin_policy import MarginView

    seen = []

    class Spy:
        name = "spy"

        def reset(self, *a):
            pass

        def act(self, i, pos, vel, goal, obstacles, radii):
            seen.append(radii)
            return np.array([1.0, 0.0, 0.0])

    mv = MarginView.__new__(MarginView)
    mv.inner = Spy()
    r = np.array([8.0, 8.0])
    for delta, same in ((0.0, True), (0.0131, False)):
        mv.delta = delta
        mv.act(0, np.zeros(3), np.zeros(3), np.ones(3), np.zeros((2, 3)), r)
        assert (seen[-1] is r) == same
        assert np.array_equal(seen[-1], r + delta)
    return "unit ok"


def stored_record(method, seed):
    d = CONF / STORED[method] / "records"
    hits = sorted(d.glob(f"*__{CELL['dyn']}__{CELL['gamma']}__{seed}__{CELL['mission_set']}.json"))
    if len(hits) != 1:
        raise FileNotFoundError((method, seed, len(hits)))
    return json.loads(hits[0].read_text(encoding="utf-8"))


def replay_delta0(method, rec):
    from validation_r10 import policies as P
    from validation_r10.engine import episode_r10
    from validation_r10.scenes import make_scene_r10
    k = rec["key"]
    scene = make_scene_r10(k["gamma"], k["seed"], k["mission_set"])
    if method == "kmpl":
        pol = P.build_policy("kmpl_clear", dict(clearance=0.0), k["dyn"])
    else:
        from r16_equal_margin_policy import MarginView
        pol = MarginView(method, rec["params"], k["dyn"], 0.0)
    res = episode_r10(scene, k["dyn"], pol, max_steps=rec["max_steps"], sense_radius=rec["sense_radius"])
    a, b = dict(res), dict(rec["result"])
    for x in (a, b):
        x.pop("elapsed_seconds", None)
        x.pop("policy", None)
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def run(n=2, methods=("vfh3d", "surface_apf", "kmpl")):
    print(unit_test())
    for m in methods:
        for seed in range(5001, 5001 + n):
            ok = replay_delta0(m, stored_record(m, seed))
            print(m, CELL, seed, "identical" if ok else "DIFFERENT")
            assert ok, (m, seed)


def test_delta0_identical_to_stored():
    run()


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--methods", nargs="+", default=["vfh3d", "surface_apf", "kmpl"])
    a = ap.parse_args()
    run(a.n, a.methods)
