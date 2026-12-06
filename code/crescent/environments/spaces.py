"""
CRESCENT observation / action space spec.

"""

from dataclasses import dataclass
import numpy as np
import gymnasium as gym


WORLD_SIZE = 250.0
N_DRONES = 15
DRONE_RADIUS = 1.5
OBSTACLE_RADIUS = 8.0
V_MAX = 10.0
A_MAX = 5.0
OMEGA_MAX = np.deg2rad(45)
F_MAX = 5.0
DT = 0.1
MAX_STEPS = 500
COLLISION_BUDGET = 3
HARD_COLLISION_PENALTY = -50.0
FRACTION_REACHED = 0.8
GOAL_RADIUS = 5.0
SENSOR_RANGE = 30.0
COMM_RANGE = 50.0
K_OBSTACLES = 5
K_NEIGHBORS = 5


OBS_DIM_PER_DRONE = 4 + 2 + K_OBSTACLES * 3


ACTION_DIM_PER_DRONE = 2


def make_observation_space() -> gym.spaces.Box:
    """Observation space: flat (N_DRONES, OBS_DIM_PER_DRONE)."""
    return gym.spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(N_DRONES, OBS_DIM_PER_DRONE),
        dtype=np.float32,
    )


def make_action_space() -> gym.spaces.Box:
    """Action space: force vector (Fx, Fy) per drone."""
    return gym.spaces.Box(
        low=-F_MAX,
        high=F_MAX,
        shape=(N_DRONES, ACTION_DIM_PER_DRONE),
        dtype=np.float32,
    )


@dataclass
class EnvConfig:
    """Documentation omitted."""
    world_size: float = WORLD_SIZE
    n_drones: int = N_DRONES
    drone_radius: float = DRONE_RADIUS
    obstacle_radius: float = OBSTACLE_RADIUS
    v_max: float = V_MAX
    a_max: float = A_MAX
    omega_max: float = OMEGA_MAX
    f_max: float = F_MAX
    dt: float = DT
    max_steps: int = MAX_STEPS
    fraction_reached: float = FRACTION_REACHED
    goal_radius: float = GOAL_RADIUS
    sensor_range: float = SENSOR_RANGE
    comm_range: float = COMM_RANGE
    k_obstacles: int = K_OBSTACLES
    k_neighbors: int = K_NEIGHBORS
    density: float = 0.30
    obstacle_distribution: str = "poisson"
    seed: int = 42
    use_hard_collision: bool = False
    collision_budget: int = COLLISION_BUDGET
    hard_collision_penalty: float = HARD_COLLISION_PENALTY
