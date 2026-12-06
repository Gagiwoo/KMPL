"""Appendix F: partial reconstruction of the fixed-APF evaluation of Liu et al.

Recomputes, from the raw per-UAV records of both deterministic replays in data/external_liu,
the per-UAV success rate and the all-five episode rate for every setting and scenario, and
confirms that the two replays agree. The article reports the canonical Scenario 1 per-UAV and
all-five rates (Liu et al. reported 78.79 %), the Scenario 1 per-UAV range over the six
one-at-a-time settings, and the canonical per-UAV rate for the inferred Scenario 2 layout
(Liu et al. reported 52.00 %).
Run from the package root: python analysis/liu_scenario1_public.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "external_liu")


def rates(path):
    frame = pd.read_csv(path)
    groups = frame.groupby(["setting_id", "scenario"])
    per_uav = groups.success.mean()
    all_five = frame.groupby(["setting_id", "scenario", "seed"]).success.all().groupby(level=[0, 1]).mean()
    return pd.DataFrame({"per_uav_percent": 100 * per_uav, "all_five_percent": 100 * all_five,
                         "uav_trials": groups.size()})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = rates(os.path.join(DATA, "replay_a", "per_uav.csv"))
    b = rates(os.path.join(DATA, "replay_b", "per_uav.csv"))
    if not a.equals(b):
        raise RuntimeError("the two replays differ")
    print(a.round(1).to_string())
    s1 = a.loc[("canonical", "S1")]
    oat = [k for k in a.index.get_level_values(0).unique() if k.startswith("oat_") and "literal" not in k]
    if len(oat) != 6:
        raise RuntimeError(f"expected six one-at-a-time settings, found {oat}")
    s1_oat = a.loc[[(k, "S1") for k in oat], "per_uav_percent"]
    s2 = a.loc[("canonical", "S2")]
    print(f"Appendix F: Scenario 1, canonical setting: {s1.per_uav_percent:.1f} % of "
          f"{int(s1.uav_trials)} UAVs reached the goal (all-five episodes {s1.all_five_percent:.1f} %); "
          "Liu et al. reported 78.79 %")
    print(f"Appendix F: Scenario 1, six one-at-a-time settings: {s1_oat.min():.1f} to {s1_oat.max():.1f} % per UAV")
    print(f"Appendix F: inferred Scenario 2 layout, canonical setting: {s2.per_uav_percent:.1f} % per UAV; "
          "Liu et al. reported 52.00 %")


if __name__ == "__main__":
    main()
