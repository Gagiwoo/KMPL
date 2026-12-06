"""Tiny stub policies for the validation_r10 engine and runner tests (independent of validation_r10.policies)."""
import numpy as np

from validation_r8.engine import original


class GoalStub:
    """Fly straight at the goal. Used where only engine plumbing is under test."""
    name = "goal_stub"

    def __init__(self, **params):
        self.params = params

    def reset(self, n_uav, goals, prm, workspace):
        self.goals = goals

    def act(self, i, pos, vel, goal, obstacles, radii):
        d = goal - pos
        return d / (np.linalg.norm(d) + 1e-9)


class LegacyAPFStub:
    """Original scripts apf_dir applied per UAV on ALL obstacles (reference for the equality tests)."""
    name = "legacy_apf_stub"
    uses_all_obstacles = True

    def __init__(self, beta, d_safe):
        self.cfg = (beta, d_safe)

    def reset(self, n_uav, goals, prm, workspace):
        pass

    def act(self, i, pos, vel, goal, obstacles, radii):
        return original.NH.apf_dir(pos[None, :], goal[None, :], obstacles, *self.cfg)[0]


class BiasGoalStub(GoalStub):
    """Goal-seeking with a vertical heading bias. `bias` changes the trajectory (so configs differ),
    `tag` is ignored (configs that differ only by tag are bit-identical, used for tie tests)."""
    name = "bias_goal_stub"

    def __init__(self, bias=0.0, tag=0):
        super().__init__(bias=bias, tag=tag)
        self.bias = float(bias)

    def act(self, i, pos, vel, goal, obstacles, radii):
        d = goal - pos
        d = d / (np.linalg.norm(d) + 1e-9)
        d = d + np.array([0.0, 0.0, self.bias])
        return d / (np.linalg.norm(d) + 1e-9)


class RecordingStub(GoalStub):
    """Records what each UAV was shown, for visibility-filter tests."""
    name = "recording_stub"

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        self.seen = []

    def act(self, i, pos, vel, goal, obstacles, radii):
        self.seen.append((i, pos.copy(), obstacles.copy(), radii.copy()))
        return super().act(i, pos, vel, goal, obstacles, radii)
