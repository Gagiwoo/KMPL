"""Flight steps per UAV, speed-sampling DWA minus KMPL, counted until the first obstacle contact (or the end of the mission when there is none).
Reads stored evaluation records (conf_eval_kmpl, conf_eval_dwa_s2; inside, seeds 5001-5030). Per seed: mean over the 15 UAVs of
(first_contact_step if >= 0 else terminal_step); paired difference over seeds with a 95% percentile bootstrap (10,000 resamples, own random stream).
Also the pooled mean difference over the UAVs that reached the goal without contact with both methods.
    python r13_flight_steps.py
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

from r10_confirm_judge import N_BOOT, RNG_SEED

CONF = Path((__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("runs").as_posix() + "/confirm"))
OUT = Path(__file__).resolve().parent / "r13_flight_steps_2026-11-21.json"
CELLS = [("R15", 0.06), ("R15", 0.10), ("R15", 0.15), ("R15", 0.20), ("R30", 0.10), ("R30", 0.15)]
SEEDS = list(range(5001, 5031))
PAT = re.compile(r"__(holo|R7\.5|R15|R30)__([\d.]+)__(\d+)__inside\.json$")


def load(folder):
    out = {}
    for p in glob.glob(str(CONF / folder / "records" / "*__inside.json")):
        m = PAT.search(p)
        res = json.loads(Path(p).read_text(encoding="utf-8"))["result"]
        out[(m.group(1), float(m.group(2)), int(m.group(3)))] = {o["uav"]: (o["first_contact_step"] if o["first_contact_step"] >= 0 else (o["terminal_step"] if o["terminal_step"] >= 0 else res["episode_steps"]),
                                                                         bool(o["reached_first_contact"])) for o in res["outcomes"]}
    return out


def main():
    k, s2 = load("conf_eval_kmpl"), load("conf_eval_dwa_s2")
    rows = []
    for ci, (d, g) in enumerate(CELLS):
        a, b, both = [], [], []
        for s in SEEDS:
            ka, sa = k[(d, g, s)], s2[(d, g, s)]
            assert all(ka[u][0] >= 0 and sa[u][0] >= 0 for u in range(15)), "terminal step missing"
            b.append(np.mean([ka[u][0] for u in range(15)])); a.append(np.mean([sa[u][0] for u in range(15)]))
            both += [sa[u][0] - ka[u][0] for u in range(15) if ka[u][1] and sa[u][1]]
        x = np.array(a) - np.array(b)
        rng = np.random.default_rng([RNG_SEED, 1011, ci])
        idx = rng.integers(0, len(x), size=(N_BOOT, len(x))); bm = x[idx].mean(axis=1)
        rows.append(dict(dyn=d, gamma=g, diff=float(x.mean()), ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                         both_reached_mean_diff=float(np.mean(both)), n_both_reached=len(both)))
    OUT.write_text(json.dumps(dict(script="r13_flight_steps.py", post_hoc=True, n_boot=N_BOOT, rng_seed=RNG_SEED, rows=rows), indent=1), encoding="ascii")
    for r in rows:
        print(r["dyn"], r["gamma"], f"{r['diff']:+.1f}", [round(v, 1) for v in r["ci95"]], f"both {r['both_reached_mean_diff']:+.1f} n={r['n_both_reached']}")


if __name__ == "__main__":
    main()
