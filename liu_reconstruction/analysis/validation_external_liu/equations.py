"""Traditional APF equations reported by Liu et al. (KBS 2025).

This module implements Equation (1) and Equations (5)--(8) only. In
particular, it does not include the rotational force introduced later in the
paper.

The printed Equation (6) uses ``position - goal`` even though the surrounding
prose calls the term attractive and Equation (1) advances in the positive
force direction. ``attraction_direction`` makes that source inconsistency
explicit: the canonical semantic interpretation moves toward the goal, while
the literal variant preserves the printed vector direction for sensitivity
analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


_ATTRACTION_DIRECTIONS = frozenset(
    {"semantic_toward_goal", "literal_away_from_goal"}
)


@dataclass(frozen=True)
class APFConfig:
    """Coefficients and influence radii for Liu's traditional APF terms."""

    k_att: float
    k_rep: float
    k_inter: float
    rho_goal: float
    rho_obstacle: float
    rho_peer: float
    v_step: float
    attraction_direction: str = "semantic_toward_goal"

    def __post_init__(self) -> None:
        for name in ("k_att", "k_rep", "k_inter"):
            value = _finite_scalar(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)

        for name in ("rho_goal", "rho_obstacle", "rho_peer", "v_step"):
            value = _finite_scalar(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be strictly positive")
            object.__setattr__(self, name, value)

        if (
            not isinstance(self.attraction_direction, str)
            or self.attraction_direction not in _ATTRACTION_DIRECTIONS
        ):
            allowed = ", ".join(sorted(_ATTRACTION_DIRECTIONS))
            raise ValueError(
                f"attraction_direction must be one of {{{allowed}}}"
            )


def _finite_scalar(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real scalar, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector3(name: str, value: Iterable[float]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be convertible to float64") from exc
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _points3(name: str, value: Iterable[Iterable[float]]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be convertible to float64") from exc
    if array.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _nearest_repulsion(
    position: np.ndarray,
    points: np.ndarray,
    gain: float,
    influence_range: float,
    *,
    kind: str,
    distance_power: int,
) -> np.ndarray:
    """Return the Eq. (7) or Eq. (8) term from the nearest point only."""

    if points.shape[0] == 0 or gain == 0.0:
        return np.zeros(3, dtype=np.float64)

    offsets = position[None, :] - points
    distances = np.linalg.norm(offsets, axis=1)
    nearest_index = int(np.argmin(distances))
    distance = float(distances[nearest_index])

    if distance > influence_range:
        return np.zeros(3, dtype=np.float64)
    if distance == 0.0:
        raise ValueError(
            f"nearest {kind} is coincident with position; the published "
            "repulsion equation is singular"
        )

    scale = gain * (1.0 / distance - 1.0 / influence_range)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        term = scale * offsets[nearest_index] / (distance**distance_power)
    if not np.all(np.isfinite(term)):
        raise ValueError(f"{kind} repulsion is non-finite for the supplied geometry")
    return np.asarray(term, dtype=np.float64)


def apf_force(
    position: Iterable[float],
    goal: Iterable[float],
    obstacles: Iterable[Iterable[float]],
    peers: Iterable[Iterable[float]],
    cfg: APFConfig,
) -> np.ndarray:
    """Compute Liu Equation (5) from Equations (6)--(8) in three dimensions.

    Only the nearest obstacle and nearest peer contribute, matching the text
    accompanying Equations (7) and (8). An influence boundary is inclusive.
    """

    if not isinstance(cfg, APFConfig):
        raise TypeError("cfg must be an APFConfig")

    p = _vector3("position", position)
    g = _vector3("goal", goal)
    obstacle_points = _points3("obstacles", obstacles)
    peer_points = _points3("peers", peers)

    goal_offset = g - p
    if cfg.attraction_direction == "literal_away_from_goal":
        goal_offset = -goal_offset
    goal_distance = float(np.linalg.norm(goal_offset))
    if goal_distance <= cfg.rho_goal:
        attractive = cfg.k_att * (goal_distance / cfg.rho_goal) * goal_offset
    else:
        attractive = cfg.k_att * goal_offset

    obstacle_repulsive = _nearest_repulsion(
        p,
        obstacle_points,
        cfg.k_rep,
        cfg.rho_obstacle,
        kind="obstacle",
        distance_power=3,
    )
    inter_agent = _nearest_repulsion(
        p,
        peer_points,
        cfg.k_inter,
        cfg.rho_peer,
        kind="peer",
        distance_power=1,
    )

    resultant = attractive + obstacle_repulsive + inter_agent
    if not np.all(np.isfinite(resultant)):
        raise ValueError("resultant APF force is non-finite")
    return np.asarray(resultant, dtype=np.float64)


def step_position(
    position: Iterable[float],
    force: Iterable[float],
    cfg: APFConfig,
) -> np.ndarray:
    """Apply Liu Equation (1) for one unit-duration position step.

    A zero resultant force represents a local-minimum stall and leaves the
    position unchanged. Otherwise, the displacement has constant length
    ``v_step`` regardless of force magnitude.
    """

    if not isinstance(cfg, APFConfig):
        raise TypeError("cfg must be an APFConfig")

    p = _vector3("position", position)
    f = _vector3("force", force)
    scale = float(np.max(np.abs(f)))
    if scale == 0.0:
        return p.copy()

    scaled = f / scale
    scaled_norm = float(np.linalg.norm(scaled))
    direction = scaled / scaled_norm
    next_position = p + cfg.v_step * direction
    if not np.all(np.isfinite(next_position)):
        raise ValueError("next position is non-finite")
    return np.asarray(next_position, dtype=np.float64)
