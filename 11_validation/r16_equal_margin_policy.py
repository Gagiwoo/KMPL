"""Equal-margin comparison (runs/r16): give every method the same obstacle enlargement delta.

MarginView wraps an unchanged policy (VFH+ 3D or surface APF) and passes it obstacle radii r_o + delta in
act(). The engine and its contact test (r_c + R_DR, point rule) are untouched; only what the method
"sees" changes. KMPL cannot be wrapped this way (KMPLPolicy rejects radii != R_OBS), so KMPL with
delta is the existing "kmpl_clear" factory (planner.r_sum += delta); the two are the same statement:
the method's internal obstacle contact radius is r_c + R_DR + delta.

delta = 0.0 is a pass-through: the very same radii array object is handed to the inner policy, so the
output is identical by construction (no arithmetic is done). The test file checks it on stored records.

Runner usage (method string "module:Class", built as cls(**params)):
    method = "r16_equal_margin_policy:MarginView"
    params = {"inner_method": "vfh3d", "inner_params": {...stored cfg params...}, "dyn": "R15", "delta": 0.0131...}
PYTHONPATH must contain this folder (11_validation); run from the crescent directory of code version H.
This file is not part of any code version, and the code versions are not modified.
"""
import math

import numpy as np

from validation_r10 import policies as P

DELTA_GEOM = float(0.013148795220223164)


def geometric_delta(r_sum=None, step=1.0):
    r_sum = float(P.R_OBS + P.R_DR) if r_sum is None else float(r_sum)
    return math.sqrt(r_sum ** 2 + (step / 2.0) ** 2) - r_sum


class MarginView(P.Policy):
    """Delegates everything to the inner policy; obstacle radii are enlarged by delta before act()."""

    def __init__(self, inner_method, inner_params, dyn, delta):
        if inner_method not in ("vfh3d", "surface_apf"):
            raise ValueError("MarginView supports vfh3d and surface_apf only (KMPL uses kmpl_clear)")
        delta = float(delta)
        if not (math.isfinite(delta) and delta >= 0.0):
            raise ValueError("delta must be a finite non-negative number")
        self.delta = delta
        self.inner = P.build_policy(inner_method, dict(inner_params), dyn)
        self.name = inner_method
        self.uses_all_obstacles = bool(getattr(self.inner, "uses_all_obstacles", False))

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        self.inner.reset(n_uav, goals, prm, workspace)

    def act(self, i, pos, vel, goal, obstacles, radii):
        if self.delta == 0.0:
            return self.inner.act(i, pos, vel, goal, obstacles, radii)
        radii = np.asarray(radii, dtype=float).reshape(-1) + self.delta
        return self.inner.act(i, pos, vel, goal, obstacles, radii)

    def __getattr__(self, item):
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)
