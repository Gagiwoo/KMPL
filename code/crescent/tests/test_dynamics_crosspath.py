
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_CRESCENT = os.path.dirname(_HERE)
_SCRIPTS = os.path.join(_CRESCENT, "scripts")
for _p in (_SCRIPTS, _CRESCENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from environments import dynamics as dyn_mod
    from algorithms.kinodynamic_planner import KinodynamicPlanner
    import nonholo_gate_N1 as gate
    _HAS_CONTRACT = (
        hasattr(dyn_mod, "step")
        and hasattr(dyn_mod, "DYN_KEYS")
        and hasattr(KinodynamicPlanner, "__init__")
    )
except ImportError:
    _HAS_CONTRACT = False

pytestmark = pytest.mark.skipif(
    not _HAS_CONTRACT,
    reason='environments/dynamics.py or KinodynamicPlanner is not available.',
)

DYN_KEYS = ["holo", "R7.5", "R15", "R30"]


def _random_state(rng):
    """Documentation omitted."""
    p = np.array([rng.uniform(0, 250), rng.uniform(0, 250), rng.uniform(0, 80)])
    speed = rng.uniform(6.0, 10.0)
    d = rng.normal(size=3)
    d = d / np.linalg.norm(d)
    v = d * speed
    return p, v


@pytest.mark.parametrize("dyn_key", DYN_KEYS)
def test_reactive_and_kmpl_share_true_state_transition(dyn_key):
    """Documentation omitted."""
    planner = KinodynamicPlanner(gate.R_OBS, gate.R_DR, dyn_key=dyn_key)
    rng = np.random.default_rng(20260731)
    max_dp = 0.0
    max_dv = 0.0
    for _ in range(2000):
        p0, v0 = _random_state(rng)
        p_r, v_r = p0.copy(), v0.copy()
        p_k, v_k = p0.copy(), v0.copy()
        for step_i in range(5):
            des = rng.normal(size=3)
            des = des / np.linalg.norm(des)
            p_r, v_r = dyn_mod.step(p_r, v_r, des, dyn_key)
            p_k, v_k = planner._rollout_step(p_k, v_k, des, planner.prm)
            max_dp = max(max_dp, float(np.max(np.abs(p_r - p_k))))
            max_dv = max(max_dv, float(np.max(np.abs(v_r - v_k))))
            assert np.array_equal(p_r, p_k), (
                f"[{dyn_key}] step={step_i}   : reactive={p_r} kmpl={p_k}"
            )
            assert np.array_equal(v_r, v_k), (
                f"[{dyn_key}] step={step_i}   : reactive={v_r} kmpl={v_k}"
            )
    assert max_dp == 0.0, f"[{dyn_key}] max|Δpos|={max_dp} != 0"
    assert max_dv == 0.0, f"[{dyn_key}] max|Δvel|={max_dv} != 0"


def test_all_four_dyn_keys_covered():
    """Documentation omitted."""
    for key in DYN_KEYS:
        assert key in dyn_mod.DYN_KEYS, f"dynamics.DYN_KEYS '{key}' "
        planner = KinodynamicPlanner(gate.R_OBS, gate.R_DR, dyn_key=key)
        assert planner.dyn_key == key
