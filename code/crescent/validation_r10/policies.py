"""Per-UAV policies of validation_r10 behind one interface (the engine interface below).

    class Policy:
        name: str
        reset(n_uav, goals, prm, workspace)
        act(i, pos, vel, goal, obstacles, radii) -> unit direction (3,)

obstacles (k,3) and radii (k,) are the obstacles visible to UAV i (the engine
filters by sensing radius). Per-UAV state is keyed by i; nothing is shared
across UAVs. A policy with ``uses_all_obstacles = True`` gets every obstacle
(used only to reproduce the original apf_dir).

Policies
--------
legacy_apf original NH.apf_dir semantics for one UAV (bit-identical).
kmpl KMPL via validation_r9.engine.GeofencePlanner, fixed K=15,
                 H=20, penalty 1e4, TTC off.
kmpl_noboundary same planner, rollouts neither penalize nor stop on
                 workspace exit.
surface_apf APF baseline of the evaluation (bank and edge rule below): surface-distance Khatib repulsion,
                 rotation term, six-face wall term, fixed speed (direction only).
vfh3d 3D VFH+ (Ulrich and Borenstein, ICRA 1998; azimuth-elevation
                 histogram after Vanneste, Bellekens, Weyn, MORSE 2014).

APF bank reasoning
-----------------------------------------------------------------------
Attraction has magnitude ALPHA = 1. A Khatib term eta*(1/rho-1/rho0)/rho**2 is 1 at
some distance rho*; rho* shrinks as eta falls, so eta in {1, 8, 64, 512, 4096} (five
levels, so a selected optimum is not forced onto an edge of a 3-level axis) spans
"brake only at contact" to "brake at the sensing edge". rho0 in {2.0, 6.4, 20.5} m:
2 = react at the surface, 20.5 = RHO_SENSE_CAP = 30 - 8 - 1.5, the largest surface
distance the engine ever shows (a sensing-limited cap stated up front, not a free
choice; a larger rho0 would only be cut at the visibility edge). k_rot is defined as
kappa * eta with kappa in {0, 1, 4, 16}: the rotation term uses the same weight w as
the repulsion, so kappa is the rotation-to-repulsion ratio and does not change with
eta. k_wall in
{0, 8, 64} (0 = off; at 2 m from a face with the 20 m band the wall force
is about 0.11*k_wall in Khatib form; it is not tied to eta because the wall has no
sphere and tying it to eta=4096 would make the wall dominate everything).
rho_wall (the wall band) is separated from rho0 and fixed at RHO_WALL = 20.0 m.
5*3*4*3 = 180 configs. Distinct episodes: all 180 give different outcomes on
R15 / gamma 0.10 / seed 901 (inside). Expansion edges: edge_axes (one function for
every bank): kappa = 0, k_wall = 0 and margin = 0 are "off"/floor values and are
not edges; categorical axes (turn_mask, mu_idx, repulsion) never are.
Runner axes are APF_AXES itself (eta, rho0, kappa, k_wall; all sorted);
build_policy maps kappa to k_rot = kappa * eta.

VFH+ adaptations (every deviation from the original)
----------------------------------------------------
| Original (2D, occupancy grid) | Here |
| certainty-grid active window, cell vectors | exact sphere geometry: each visible obstacle is an inflated
| | sphere (r_c + R_DR + margin); cells inside the cone of half
| | angle asin(R_inf/D) are hit. D <= R_inf gives a 90 deg cone. |
| 1D polar histogram, 5 deg sectors | 2D azimuth x elevation histogram, 5 deg bins (72 x 36), after
| | 3DVFH+. Only climb-allowed rows are computed when the climb mask
| | is active. |
| magnitude m = c^2 (a - b d^2) | m = max(0, 1 - (s/d_ref)^2), s = max(D - r_c - R_DR, 0),
| | d_ref = mag_ref = 20.5 m = the largest visible surface
| | distance (30 - 8 - 1.5). With d_ref = 30 m only 36 of the 96
| | configs would be distinct (large tau_high values map to
| | distances no obstacle can reach). Cell value = sum of hits. |
| hysteresis thresholds tau_low, tau_high | same, on the summed value; state is a per-UAV boolean grid. |
| masked histogram: left/right trajectory | same two-circle rule in the horizontal plane through the UAV
| circles, phi_l and phi_r | (radius R = max(speed, v_min)^2 / (g tan phi_max)), option
| | turn_mask in {"off", "horizontal"} (a bank axis; default
| | "horizontal" for non-holo, "off" for holo). "horizontal" uses
| | the horizontal cross-section of each obstacle: only |dz| <
| | r_inf blocks a side, effective radius sqrt(r_inf^2 - dz^2); an
| | obstacle whose center is inside a disk (R + r_eff) moves that
| | side limit to its near angular edge (alpha - half angle). The
| | sector rule is applied to every elevation row. No vertical
| | turning circle (approximation). |
| (none) | wall arcs (part of "horizontal"): phi_l / phi_r are also cut at
| | the first angle (1 deg steps, minus one step) where the left /
| | right minimum-radius arc comes within 1 m of an x or y face;
| | the straight-line workspace mask below stays. |
| (none) | climb mask: rows with |elevation| beyond gamma_climb are blocked
| | (non-holo only; holo has no climb limit in the engine). |
| (none) | workspace mask: direction blocked if p + u*L leaves the box,
| | L = min(window, distance to goal), so a goal near a face stays
| | reachable (same idea as the wall activation rule). |
| candidates: valley borders and centers | per elevation row, circular azimuth valleys: narrow (< smax bins)
| | gives its center, wide gives border +- smax/2 and the target
| | direction if inside [c_r, c_l]. Candidate elevation = row
| | center, except the target candidate uses the goal elevation
| | clipped to the row edges. |
| cost mu1 d(c,k_t)+mu2 d(c,theta)+mu3 d(c,prev) | same with great-circle angles in 3D; default (5,2,2)
| | satisfies mu1 > mu2 + mu3. prev starts at the heading. |
| no free direction | direction with the least summed histogram value among
| | climb-allowed and workspace-allowed cells (all climb-allowed
| | cells if none), tie broken by goal angle (fallback_rule
| | "bounds", the default). fallback_rule "turn" instead
| | prefers turn_ok & bound_ok, then turn_ok, then bound_ok. |
Speed is not controlled (direction command only), as for the APF.

wall_arc (arcs on) and fallback_rule "bounds" were fixed on development seeds 901 to 905 before the
evaluation runs; "turn" stays available as an option. turn_mask is a bank axis because those runs did
not show "horizontal" beating "off" in R30. Bank: tau_high {0.1,0.25,0.5,0.8} x tau_ratio {0.5,0.8} x
margin {0,3,8} x mu_idx {0,1} x turn_mask {horizontal, off} = 96 configs. All 96 give
distinct episodes on R15 / g0.10 / seed 901 (94 on R30 / g0.03 / seed 901). For dyn holo
the turn mask is inactive, so horizontal and off coincide there.
"""
import itertools
import time
from pathlib import Path
import sys

import numpy as np

_CRESCENT = Path(__file__).resolve().parents[1]
if str(_CRESCENT) not in sys.path:
    sys.path.insert(0, str(_CRESCENT))

from validation_r9.engine import GeofencePlanner, original

NH = original.NH
R_OBS = float(original.R_OBS)
R_DR = float(original.R_DR)
G = 9.81
CONTRACT_VERSION = "r10-policies-v1"


def _unit_rows(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def _check_state(pos, goal):
    pos = np.asarray(pos, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if pos.shape != (3,) or goal.shape != (3,):
        raise ValueError("pos and goal must be (3,) vectors")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(goal))):
        raise ValueError("nonfinite state")
    return pos, goal


def _obs(obstacles, radii):
    obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    if len(radii) != len(obstacles):
        raise ValueError("radii and obstacles length mismatch")
    return obstacles, radii


class Policy:
    name = "policy"
    uses_all_obstacles = False

    def reset(self, n_uav, goals, prm, workspace):
        self.n_uav = int(n_uav)
        self.goals = np.asarray(goals, dtype=float).copy()
        self.prm = dict(prm)
        self.workspace = tuple(float(x) for x in workspace)

    def act(self, i, pos, vel, goal, obstacles, radii):
        raise NotImplementedError


class LegacyAPF(Policy):
    """Original apf_dir for one UAV; sees every obstacle (used to reproduce apf_dir)."""
    name = "legacy_apf"
    uses_all_obstacles = True

    def __init__(self, beta_mult, d_safe):
        if not (np.isfinite(beta_mult) and beta_mult > 0 and np.isfinite(d_safe) and d_safe > 0):
            raise ValueError("beta_mult and d_safe must be positive finite")
        self.beta_mult, self.d_safe = float(beta_mult), float(d_safe)

    def act(self, i, pos, vel, goal, obstacles, radii):
        pos, goal = _check_state(pos, goal)
        obstacles, _ = _obs(obstacles, radii)
        return NH.apf_dir(pos[None, :], goal[None, :], obstacles, self.beta_mult, self.d_safe)[0]


class _NoBoundaryPlanner(GeofencePlanner):
    """GeofencePlanner with the workspace-exit event removed from rollouts.

    Same candidates, same obstacle test, same score and tie order. A rollout is
    stopped and penalized only at the first obstacle contact.
    """

    def plan(self, p, v, goal, obstacles):
        horizon, penalty = self.prm["horizon"], self.prm["collision_penalty"]
        if self.ttc_weight != 0:
            raise ValueError("R10 planner requires TTC off")
        r_sense = self.prm["r_sense"]
        if r_sense is not None and len(obstacles):
            obstacles = obstacles[np.linalg.norm(obstacles - p, axis=1) < r_sense]
        g_hat = (goal - p) / (np.linalg.norm(goal - p) + 1e-9)
        best_score, best_dir = -np.inf, g_hat
        count = failure_count = evaluations = 0
        for direction in self._candidates(g_hat):
            count += 1
            sp, sv = p.copy(), v.copy()
            collided = False
            for _ in range(horizon):
                sp, sv = self._rollout_step(sp, sv, direction, self.prm)
                evaluations += 1
                if len(obstacles) and np.linalg.norm(obstacles - sp, axis=1).min() < self.r_sum:
                    collided = True
                    break
            failure_count += int(collided)
            progress = np.linalg.norm(goal - p) - np.linalg.norm(goal - sp)
            score = progress - (penalty if collided else 0.0)
            if score > best_score:
                best_score, best_dir = score, direction
        self.last_diagnostics = dict(prediction_candidates=count, prediction_boundary_candidates=0,
            prediction_failure_candidates=failure_count, selected_prediction_boundary=0,
            all_prediction_failure=int(failure_count == count), prediction_state_evaluations=evaluations)
        return best_dir


class KMPLPolicy(Policy):
    """KMPL as the validation_r9 engine calls it: planner.plan(old_p, old_v, goal, obstacles).

    r_sense=None passes the obstacles unchanged (engine filter only);
    r_sense=30.0 additionally filters inside the planner by center distance.
    Uniform radius R_OBS only. K=15, H=20, penalty and TTC off are fixed.
    """
    CHECK_KEYS = ("dt", "v_min", "v_max", "phi_max_deg", "gamma_climb_deg", "a_long")

    def __init__(self, dyn_key, r_sense=None, boundary_prediction=True):
        self.dyn_key = dyn_key
        self.boundary_prediction = bool(boundary_prediction)
        self.name = "kmpl" if boundary_prediction else "kmpl_noboundary"
        cls = GeofencePlanner if boundary_prediction else _NoBoundaryPlanner
        self.planner = cls(dyn_key)
        self.planner.prm["r_sense"] = None if r_sense is None else float(r_sense)
        self.r_sense = r_sense
        self.last_diagnostics = {}

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        for key in self.CHECK_KEYS:
            if key in prm and key in self.planner.prm and float(prm[key]) != float(self.planner.prm[key]):
                if key == "phi_max_deg" and self.dyn_key == "holo":
                    continue
                raise ValueError(f"engine prm[{key}]={prm[key]} differs from planner {self.planner.prm[key]}")

    def act(self, i, pos, vel, goal, obstacles, radii):
        pos, goal = _check_state(pos, goal)
        vel = np.asarray(vel, dtype=float)
        obstacles, radii = _obs(obstacles, radii)
        if len(radii) and not np.all(radii == R_OBS):
            raise NotImplementedError("KMPL supports the uniform obstacle radius only")
        direction = self.planner.plan(pos, vel, goal, obstacles)
        self.last_diagnostics = dict(self.planner.last_diagnostics)
        return np.asarray(direction, dtype=float)


RHO_SENSE_CAP = 20.5
RHO_FLOOR = 0.05
RHO_WALL = 20.0
APF_AXES = dict(
    eta=(1.0, 8.0, 64.0, 512.0, 4096.0),
    rho0=(2.0, 6.4, RHO_SENSE_CAP),
    kappa=(0.0, 1.0, 4.0, 16.0),
    k_wall=(0.0, 8.0, 64.0),
)
APF_STRUCTURAL_OFF = ("kappa", "k_wall")


def apf_k_rot(kappa, eta):
    """k_rot = kappa * eta. The rotation term shares the repulsion weight w, so the
    effective rotation/repulsion ratio is kappa and does not vary with eta."""
    return float(kappa) * float(eta)


def make_apf_bank(axes=None):
    """Full factorial bank (5*3*4*3 = 180 configs). Each entry:
    dict(eta, rho0, kappa, k_rot, k_wall, rho_wall, idx). The runner-level axes are APF_AXES itself
    (eta, rho0, kappa, k_wall; all sorted) and build_policy maps kappa to k_rot.
    """
    axes = APF_AXES if axes is None else axes
    names = ("eta", "rho0", "kappa", "k_wall")
    bank = []
    for idx in itertools.product(*[range(len(axes[n])) for n in names]):
        cfg = {n: float(axes[n][k]) for n, k in zip(names, idx)}
        cfg["k_rot"] = apf_k_rot(cfg["kappa"], cfg["eta"])
        cfg["rho_wall"] = RHO_WALL
        cfg["idx"] = idx
        bank.append(cfg)
    return bank


CATEGORICAL_AXES = ("turn_mask", "mu_idx", "repulsion")


def edge_axes(cfg, axes, categorical=CATEGORICAL_AXES):
    """Unified expansion-edge detection for every validation_r10 bank (runner entry point).

    cfg: either a runner params dict {axis: value} or a bank entry carrying idx (index per
    axis in the order of axes.keys()). axes: {axis: sorted values}. Returns a list of
    (axis, 'upper'|'lower') for the axes on which cfg sits at an end of the grid.
    Rules: (1) axes with fewer than 2 values never count; (2) categorical axes (strings, or
    names in `categorical`: turn_mask, mu_idx, repulsion) have no order and never count;
    (3) a lower-end value of exactly 0 is a structural "off" switch (kappa = 0, k_wall = 0),
    not an expansion edge; (4) otherwise both ends count, upper first checked.
    """
    if "idx" in cfg:
        values = {n: axes[n][k] for n, k in zip(tuple(axes.keys()), cfg["idx"])}
    else:
        values = cfg
    out = []
    for n, vals in axes.items():
        vals = list(vals)
        if len(vals) < 2 or n in categorical or any(isinstance(x, str) for x in vals):
            continue
        v = values[n]
        if v == vals[-1]:
            out.append((n, "upper"))
        elif v == vals[0] and v != 0:
            out.append((n, "lower"))
    return out


class SurfaceAPF(Policy):
    """direction = normalize(attraction + repulsion + rotation + wall).

    repulsion="center": apf_dir form, distance = center distance d,
        w = 1/d - 1/rho0 (d + 1e-9 as in apf_dir), radii ignored. With
        eta = BETA*beta_mult, rho0 = d_safe, k_rot = THETA and k_wall = 0 the
        direction equals NH.apf_dir exactly: the accumulation uses the same
        operations in the same order (verified with array_equal).
    repulsion="surface": rho = ||p-c|| - (r_c + R_DR), floored at 0.05 m,
        Khatib w = (1/rho - 1/rho0)/rho**2, active for the unfloored
        rho < rho0.
    Rotation uses the same w and the apf_dir construction. Wall: per face,
    distance from the vehicle center, band = min(rho_wall, goal distance to
    that face), active when 0 < band and distance < band, same functional form
    as the obstacle term (apf_dir form in "center" mode, Khatib in "surface"
    mode), magnitude k_wall, inward normal. With k_wall = BETA*beta_mult*gain
    the center-mode wall equals validation_r9_aux.wall_apf.apf_dir_walls.
    """
    name = "surface_apf"

    def __init__(self, eta, rho0, k_rot, k_wall, rho_wall=None, repulsion="surface"):
        vals = np.array([eta, rho0, k_rot, k_wall], dtype=float)
        if not np.all(np.isfinite(vals)) or eta <= 0 or rho0 <= 0 or k_rot < 0 or k_wall < 0:
            raise ValueError("invalid APF parameters")
        if repulsion not in ("surface", "center"):
            raise ValueError("repulsion must be 'surface' or 'center'")
        self.eta, self.rho0, self.k_rot, self.k_wall = float(eta), float(rho0), float(k_rot), float(k_wall)
        self.rho_wall = RHO_WALL if rho_wall is None else float(rho_wall)
        self.repulsion = repulsion
        self.bounds = np.array([original.WORLD_XY, original.WORLD_XY, original.WORLD_Z], dtype=float)

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        self.bounds = np.asarray(self.workspace, dtype=float)

    def force_components(self, pos, goal, obstacles, radii):
        """Return (total, attraction, repulsion, rotation, wall) before normalization."""
        pos, goal = _check_state(pos, goal)
        obstacles, radii = _obs(obstacles, radii)
        p2, g2 = pos[None, :], goal[None, :]
        to_goal = g2 - p2
        g_hat = to_goal / (np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-9)
        f = NH.ALPHA * g_hat.copy()
        attr = f[0].copy()
        rep = np.zeros(3); rot = np.zeros(3); wall = np.zeros(3)
        surface = self.repulsion == "surface"
        if len(obstacles) > 0:
            dv = pos - obstacles
            d = np.linalg.norm(dv, axis=1)
            dist = d - (radii + R_DR) if surface else d
            for j in np.where(dist < self.rho0)[0]:
                dj = d[j] + 1e-9
                dh = dv[j] / dj
                if surface:
                    rho = max(float(dist[j]), RHO_FLOOR)
                    w = (1.0 / rho - 1.0 / self.rho0) / rho ** 2
                else:
                    w = (1.0 / dj - 1.0 / self.rho0)
                t_rep = self.eta * w * dh
                f[0] += t_rep; rep += t_rep
                omega = np.cross(dh, g_hat[0]); on = np.linalg.norm(omega)
                if on < 1e-6:
                    omega = np.array([0.0, 0.0, 1.0]); on = 1.0
                t_rot = self.k_rot * w * np.cross(omega / on, dh)
                f[0] += t_rot; rot += t_rot
        if self.k_wall > 0.0:
            upper = self.bounds
            for axis in range(3):
                for dist_f, goal_f, sign in ((pos[axis], goal[axis], 1.0),
                                             (upper[axis] - pos[axis], upper[axis] - goal[axis], -1.0)):
                    band = float(min(self.rho_wall, max(float(goal_f), 0.0)))
                    if band > 0.0 and dist_f < band:
                        if surface:
                            dk = max(float(dist_f), RHO_FLOOR)
                            w = (1.0 / dk - 1.0 / band) / dk ** 2
                        else:
                            dk = max(float(dist_f), 0.0) + 1e-9
                            w = (1.0 / dk - 1.0 / band)
                        normal = np.zeros(3); normal[axis] = sign
                        t_wall = self.k_wall * w * normal
                        f[0] += t_wall; wall += t_wall
        return f[0], attr, rep, rot, wall

    def act(self, i, pos, vel, goal, obstacles, radii):
        f = self.force_components(pos, goal, obstacles, radii)[0][None, :]
        return (f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9))[0]


VFH_MU = ((5.0, 2.0, 2.0), (8.0, 2.0, 2.0), (5.0, 3.0, 1.0))
VFH_AXES = dict(
    tau_high=(0.1, 0.25, 0.5, 0.8),
    tau_ratio=(0.5, 0.8),
    margin=(0.0, 3.0, 8.0),
    mu_idx=(0, 1),
    turn_mask=("horizontal", "off"),
)


def make_vfh_bank(axes=None):
    """Full factorial VFH+ bank over VFH_AXES. tau_low = tau_ratio * tau_high.

    Entries: dict(tau_high, tau_ratio, margin, mu_idx, mu, turn_mask, idx); the runner-level
    axes are VFH_AXES itself (all sorted, build_policy maps mu_idx to mu). For dyn 'holo' the
    turn mask is inactive, so the 'horizontal' and 'off' entries behave identically there.
    """
    axes = VFH_AXES if axes is None else axes
    names = ("tau_high", "tau_ratio", "margin", "mu_idx", "turn_mask")
    bank = []
    for idx in itertools.product(*[range(len(axes[n])) for n in names]):
        cfg = {n: axes[n][k] for n, k in zip(names, idx)}
        cfg["mu"] = VFH_MU[cfg["mu_idx"]]
        cfg["idx"] = idx
        bank.append(cfg)
    return bank


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _angle(u, v):
    return float(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0)))


class VFHPlus3D(Policy):
    """Clearance-aware reactive baseline, 3D VFH+ (see module docstring table)."""
    name = "vfh3d"

    def __init__(self, dyn_key, tau_high=0.5, tau_ratio=0.6, tau_low=None, margin=2.0,
                 mu=(5.0, 2.0, 2.0), window=30.0, smax_bins=16, bin_deg=5.0,
                 turn_mask=None, climb_mask=None, mag_ref=RHO_SENSE_CAP,
                 wall_arc=True, fallback_rule="bounds", arc_margin=1.0, wall_mode="legacy",
                 wall_window="window"):
        mu = tuple(float(x) for x in mu)
        if wall_mode not in ("legacy", "arc"):
            raise ValueError("wall_mode must be 'legacy' or 'arc'")
        self.wall_mode = wall_mode
        if wall_window not in ("window", "pi_rmin"):
            raise ValueError("wall_window must be 'window' or 'pi_rmin'")
        self.wall_window = wall_window
        if not mu[0] > mu[1] + mu[2]:
            raise ValueError("VFH+ cost weights need mu1 > mu2 + mu3")
        self.dyn_key = dyn_key
        holo = dyn_key == "holo"
        if turn_mask is None:
            turn_mask = "off" if holo else "horizontal"
        turn_mask = {True: "horizontal", False: "off"}.get(turn_mask, turn_mask)
        if turn_mask not in ("off", "horizontal"):
            raise ValueError("turn_mask must be 'off' or 'horizontal'")
        if holo:
            turn_mask = "off"
        self.turn_mode = turn_mask
        self.turn_mask = turn_mask == "horizontal"
        if fallback_rule not in ("bounds", "turn"):
            raise ValueError("fallback_rule must be 'bounds' or 'turn'")
        self.wall_arc, self.fallback_rule, self.arc_margin = bool(wall_arc), fallback_rule, float(arc_margin)
        self.mag_ref = float(mag_ref)
        if not self.mag_ref > 0:
            raise ValueError("mag_ref must be positive")
        self.climb_mask = (not holo) if climb_mask is None else bool(climb_mask)
        self.tau_high = float(tau_high)
        self.tau_low = float(tau_ratio * tau_high if tau_low is None else tau_low)
        if not 0.0 <= self.tau_low <= self.tau_high:
            raise ValueError("need 0 <= tau_low <= tau_high")
        self.margin, self.mu = float(margin), mu
        self.window, self.smax = float(window), int(smax_bins)
        self.bin = float(bin_deg)
        if 180.0 % self.bin:
            raise ValueError("bin_deg must divide 180")
        self.n_az, self.n_el = int(360.0 / self.bin), int(180.0 / self.bin)
        self.az_c = (np.arange(self.n_az) + 0.5) * self.bin
        self.el_c = -90.0 + (np.arange(self.n_el) + 0.5) * self.bin
        self.last_info = {}

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        self.bounds = np.asarray(self.workspace, dtype=float)
        self.climb_deg = float(prm.get("gamma_climb_deg", 15.0))
        self.v_min = float(prm.get("v_min", 6.0))
        self.v_max = float(prm.get("v_max", 10.0))
        self.phi_deg = float(prm.get("phi_max_deg", 35.0))
        self.dt = float(prm.get("dt", 0.1))
        self.a_long = float(prm.get("a_long", 3.0))
        rows = np.arange(self.n_el)
        if self.climb_mask:
            rows = rows[np.abs(self.el_c) <= self.climb_deg]
        self.rows = rows
        el = np.radians(self.el_c[rows])[:, None]
        az = np.radians(self.az_c)[None, :]
        self.cells = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                               np.sin(el) * np.ones_like(az)], axis=-1)
        self.flat = self.cells.reshape(-1, 3)
        self.binary = [None] * self.n_uav
        self.prev_dir = [None] * self.n_uav

    def _dir(self, az_deg, el_deg):
        a, e = np.radians(az_deg), np.radians(el_deg)
        return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    def _primary(self, p, obstacles, radii):
        """Stage 1: summed magnitudes per (row, az) cell from exact sphere cones."""
        R, A = len(self.rows), self.n_az
        if len(obstacles) == 0:
            return np.zeros((R, A))
        rel = obstacles - p
        D = np.linalg.norm(rel, axis=1)
        r_inf = radii + R_DR + self.margin
        gamma = np.where(D > r_inf, np.arcsin(np.minimum(1.0, r_inf / np.maximum(D, 1e-9))), np.pi / 2)
        s = np.maximum(D - radii - R_DR, 0.0)
        m = np.maximum(0.0, 1.0 - (s / self.mag_ref) ** 2)
        cosd = self.flat @ (rel / np.maximum(D, 1e-9)[:, None]).T
        hit = cosd >= np.cos(gamma)[None, :]
        return (hit * m[None, :]).sum(axis=1).reshape(R, A)

    def _binary(self, i, H):
        """Stage 2: hysteresis binary histogram, state per UAV."""
        prev = self.binary[i]
        if prev is None:
            prev = np.zeros(H.shape, dtype=bool)
        new = np.where(H > self.tau_high, True, np.where(H < self.tau_low, False, prev))
        self.binary[i] = new
        return new

    def _turn_ok(self, p, heading, speed, obstacles, radii):
        """Stage 3 (turning-radius mask), horizontal two-circle rule (turn_mask='horizontal').

        The turning circles lie in the horizontal plane, so an obstacle only blocks a turning
        side through its horizontal cross-section at the UAV altitude: it counts only if
        |dz| < r_inf and then has the effective radius sqrt(r_inf^2 - dz^2). Then the side
        limits phi_l / phi_r are further cut at the first angle where the minimum-radius arc
        of that side reaches a workspace side face (x or y, inside arc_margin); wall_arc=False
        switches only this last step off. Limits are in degrees relative to the heading.
        """
        ok = np.ones((len(self.rows), self.n_az), dtype=bool)
        if not self.turn_mask:
            return ok, (-180.0, 180.0)
        psi = float(np.degrees(np.arctan2(heading[1], heading[0])))
        rmin = max(speed, self.v_min) ** 2 / (G * np.tan(np.radians(self.phi_deg)))
        nl = np.array([-np.sin(np.radians(psi)), np.cos(np.radians(psi))])
        phi_l, phi_r = 180.0, -180.0
        if len(obstacles):
            rel = obstacles - p
            r_inf = radii + R_DR + self.margin
            keep = np.abs(rel[:, 2]) < r_inf
            rel, r_inf = rel[keep], r_inf[keep]
            if len(rel):
                r_h = np.sqrt(np.maximum(r_inf ** 2 - rel[:, 2] ** 2, 0.0))
                alpha = _wrap180(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) - psi)
                dh = np.maximum(np.linalg.norm(rel[:, :2], axis=1), 1e-9)
                eps = np.degrees(np.where(dh > r_h, np.arcsin(np.minimum(1.0, r_h / dh)), np.pi / 2))
                in_left = np.linalg.norm(rel[:, :2] - rmin * nl, axis=1) < rmin + r_h
                in_right = np.linalg.norm(rel[:, :2] + rmin * nl, axis=1) < rmin + r_h
                sel = in_left & (alpha >= 0.0)
                if sel.any():
                    phi_l = float(np.min(np.maximum(alpha[sel] - eps[sel], 0.0)))
                sel = in_right & (alpha < 0.0)
                if sel.any():
                    phi_r = float(np.max(np.minimum(alpha[sel] + eps[sel], 0.0)))
        if self.wall_arc:
            step = 1.0
            th = np.radians(np.arange(step, 180.0 + 0.5 * step, step))
            lo, hi = self.arc_margin, self.bounds[:2] - self.arc_margin
            for side in (1.0, -1.0):
                center = p[:2] + side * rmin * nl
                ang = np.radians(psi) + side * th
                normal = np.stack([-np.sin(ang), np.cos(ang)], axis=1)
                pts = center[None, :] - side * rmin * normal
                out = (pts < lo).any(axis=1) | (pts > hi[None, :]).any(axis=1)
                if out.any():
                    lim = max(float(np.degrees(th[np.argmax(out)])) - step, 0.0)
                    if side > 0:
                        phi_l = min(phi_l, lim)
                    else:
                        phi_r = max(phi_r, -lim)
        rel_az = _wrap180(self.az_c - psi)
        col_ok = (rel_az >= phi_r) & (rel_az <= phi_l)
        return ok & col_ok[None, :], (phi_r, phi_l)

    def _bound_ok(self, p, goal):
        """Workspace mask: directions that leave the box within L = min(window, goal distance)."""
        L = min(self.window, float(np.linalg.norm(goal - p)))
        end = p[None, :] + self.flat * L
        inside = np.all((end >= 0.0) & (end <= self.bounds[None, :]), axis=1)
        return inside.reshape(len(self.rows), self.n_az)

    def _bound_ok_arc(self, p, heading, speed, goal):
        """wall_mode='arc' workspace mask (used only with turn_mask='horizontal'): for every cell u
        (cell centre), hold u as a constant command and project it through the same transition the
        engine executes (GeofencePlanner.execution_step: shared turn-rate slerp, climb clamp,
        longitudinal acceleration) for T = ceil(L / (s dt)) steps, s = current speed (L metres at
        constant speed; longer if the UAV accelerates). L = window (30 m), or with
        wall_window='pi_rmin' L = max(window, pi * R_min(v_max)), the arc needed to reverse at minimum
        radius. The rollout is applied only to the known static workspace box, never to sensed
        obstacles: obstacle avoidance stays the single-step histogram decision. A projected path stops
        counting once it enters the goal sphere (the UAV would have arrived; boundary exit is checked
        first, as in the engine). Returns (ok mask, min clearance to the box along each path)."""
        R = (len(self.rows), self.n_az)
        g = np.radians(self.climb_deg)
        s = max(speed, self.v_min)
        L = self.window
        if self.wall_window == "pi_rmin":
            L = max(L, np.pi * self.v_max ** 2 / (G * np.tan(np.radians(self.phi_deg))))
        T = int(np.ceil(L / (s * self.dt)))
        Lmax = T * self.v_max * self.dt
        cxy = min(p[0], p[1], self.bounds[0] - p[0], self.bounds[1] - p[1])
        cz = min(p[2], self.bounds[2] - p[2])
        if cxy > Lmax + 1e-6 and cz > Lmax * np.sin(g) + 1e-6:
            return np.ones(R, dtype=bool), np.full(R, np.inf)
        tanphi = np.tan(np.radians(self.phi_deg))
        U = self.flat
        live = np.ones(len(U), dtype=bool)
        cur = np.repeat(heading[None, :] / (np.linalg.norm(heading) + 1e-12), len(U), axis=0)
        pos = np.repeat(p[None, :], len(U), axis=0)
        clear = np.full(len(U), np.inf)
        for _ in range(T):
            max_turn = G * tanphi / max(s, self.v_min) * self.dt
            ang = np.arccos(np.clip(np.sum(cur * U, axis=1), -1.0, 1.0))
            full = (ang <= max_turn) | (ang < 1e-6)
            f = np.where(full, 1.0, max_turn / np.maximum(ang, 1e-12))
            sn = np.where(full, 1.0, np.sin(ang))
            nd = np.where(full[:, None], U,
                          (np.sin((1 - f) * ang)[:, None] * cur + np.sin(f * ang)[:, None] * U) / sn[:, None])
            nd = nd / (np.linalg.norm(nd, axis=1, keepdims=True) + 1e-9)
            el = np.arcsin(np.clip(nd[:, 2], -1, 1))
            over = np.abs(el) > g
            if over.any():
                hn = np.linalg.norm(nd[over, :2], axis=1, keepdims=True) + 1e-9
                c = np.concatenate([nd[over, :2] / hn * np.cos(g), (np.sign(el[over]) * np.sin(g))[:, None]], axis=1)
                nd[over] = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
            s = float(np.clip(s + np.clip(self.v_max - s, -self.a_long * self.dt, self.a_long * self.dt),
                              self.v_min, self.v_max))
            pos = pos + nd * s * self.dt
            cur = nd
            c = np.minimum(pos, self.bounds[None, :] - pos).min(axis=1)
            clear = np.where(live, np.minimum(clear, c), clear)
            live &= np.linalg.norm(pos - goal[None, :], axis=1) >= original.GOAL_RADIUS
            if not live.any():
                break
        return (clear >= 0.0).reshape(R), clear.reshape(R)

    def _valleys(self, row_free):
        """Circular runs of free bins as (start, length, full)."""
        A = self.n_az
        if row_free.all():
            return [(0, A, True)]
        if not row_free.any():
            return []
        start = int(np.flatnonzero(~row_free)[0])
        rot = np.roll(row_free, -start)
        out, k = [], 0
        while k < A:
            if rot[k]:
                j = k
                while j < A and rot[j]:
                    j += 1
                out.append(((start + k) % A, j - k, False))
                k = j
            else:
                k += 1
        out.sort(key=lambda t: t[0])
        return out

    def decide(self, i, pos, vel, goal, obstacles, radii):
        pos, goal = _check_state(pos, goal)
        vel = np.asarray(vel, dtype=float)
        obstacles, radii = _obs(obstacles, radii)
        g_hat = (goal - pos) / (np.linalg.norm(goal - pos) + 1e-9)
        speed = float(np.linalg.norm(vel))
        heading = vel / speed if speed > 1e-6 else g_hat
        H = self._primary(pos, obstacles, radii)
        B = self._binary(i, H)
        turn_ok, limits = self._turn_ok(pos, heading, speed, obstacles, radii)
        arc = self.wall_mode == "arc" and self.turn_mask
        if arc:
            bound_ok, arc_clear = self._bound_ok_arc(pos, heading, speed, goal)
        else:
            bound_ok = self._bound_ok(pos, goal)
        free = (~B) & turn_ok & bound_ok
        prev = self.prev_dir[i] if self.prev_dir[i] is not None else heading
        mu1, mu2, mu3 = self.mu
        el_goal = float(np.degrees(np.arcsin(np.clip(g_hat[2], -1, 1))))
        az_goal = float(np.degrees(np.arctan2(g_hat[1], g_hat[0])) % 360.0)
        kt = int(az_goal // self.bin) % self.n_az
        smax = self.smax
        cands = []
        for r, row in enumerate(self.rows):
            lo = -90.0 + row * self.bin
            hi = lo + self.bin
            el_t = min(max(el_goal, lo), hi)
            row_el = float(self.el_c[row])
            for s, ln, full in self._valleys(free[r]):
                if full:
                    cands.append(self._dir(az_goal, el_t))
                    continue
                if ln < smax:
                    center = ((s + (ln - 1) / 2.0 + 0.5) * self.bin) % 360.0
                    cands.append(self._dir(center, row_el))
                else:
                    half = smax // 2
                    cands.append(self._dir(self.az_c[(s + half) % self.n_az], row_el))
                    cands.append(self._dir(self.az_c[(s + ln - 1 - half) % self.n_az], row_el))
                    off = (kt - s) % self.n_az
                    if half <= off <= ln - 1 - half:
                        cands.append(self._dir(az_goal, el_t))
        fallback = not cands
        if fallback and arc and not bound_ok.any():
            cl = arc_clear.reshape(-1)
            best = np.flatnonzero(cl == cl.max())
            cost = [_angle(self.flat[k], g_hat) for k in best]
            chosen = self.flat[best[int(np.argmin(cost))]].copy()
        elif fallback:
            if self.fallback_rule == "turn":
                ok = next((m for m in (turn_ok & bound_ok, turn_ok, bound_ok) if m.any()),
                          np.ones_like(bound_ok))
            else:
                ok = bound_ok if bound_ok.any() else np.ones_like(bound_ok)
            Hm = np.where(ok, H, np.inf).reshape(-1)
            best = np.flatnonzero(Hm == Hm.min())
            cost = [_angle(self.flat[k], g_hat) for k in best]
            chosen = self.flat[best[int(np.argmin(cost))]].copy()
        else:
            costs = [mu1 * _angle(u, g_hat) + mu2 * _angle(u, heading) + mu3 * _angle(u, prev) for u in cands]
            chosen = cands[int(np.argmin(costs))]
        chosen = chosen / np.linalg.norm(chosen)
        self.prev_dir[i] = chosen
        self.last_info = dict(H=H, binary=B, turn_ok=turn_ok, bound_ok=bound_ok, free=free,
                              limits=limits, fallback=fallback, n_candidates=len(cands),
                              rows_el=self.el_c[self.rows].copy())
        return chosen

    def act(self, i, pos, vel, goal, obstacles, radii):
        return self.decide(i, pos, vel, goal, obstacles, radii)


K75_YAWS_DEG = tuple(sorted(set(np.round(np.linspace(-60.0, 60.0, 12), 10)) | {-60.0, -30.0, 0.0, 30.0, 60.0}))
K75_PITCHES_DEG = (-15.0, -7.5, 0.0, 7.5, 15.0)


class DWAPolicy(Policy):
    """Dynamic-window style arm for the one-factor chain of rollout variants.

    Same candidate directions (KMPL's 5 yaw x 3 pitch around the goal), same horizon H, same
    transition and the same boundary-as-failure prediction as KMPL; what changes is
      (a) the objective: a*heading + b*clearance + c*speed, each min-max normalized over the
          non-failing candidates (all candidates if every one fails), clearance capped at cap,
          heading = progress toward the goal over the rollout;
          if every candidate fails, KMPL's rule is used (largest truncated progress), so the
          all-fail branch is not a second factor;
      (b) optionally the speed set: each (direction, speed) pair is rolled out with
          engine.speed_step and the chosen speed is returned through speed_request.
    speeds=(10.0,) gives the speed-fixed DWA with KMPL's rollout count (15 x H).
    Visible obstacles only, filtered to centre distance < r_sense as in KMPL. Non-holonomic only.
    """
    CHECK_KEYS = KMPLPolicy.CHECK_KEYS

    def __init__(self, dyn_key, speeds=(10.0,), weights=(0.6, 0.3, 0.1), cap=40.0, r_sense=30.0):
        if dyn_key == "holo":
            raise ValueError("DWAPolicy is defined for non-holonomic vehicles only")
        sp = tuple(float(s) for s in speeds)
        w = tuple(float(x) for x in weights)
        if not sp or len(w) != 3 or min(w) < 0 or not np.all(np.isfinite(sp + w)) or cap <= 0:
            raise ValueError("bad DWA parameters")
        self.dyn_key, self.speeds, self.weights, self.cap = dyn_key, sp, w, float(cap)
        self.r_sense = float(r_sense)
        self.name = "dwa"
        self.planner = GeofencePlanner(dyn_key)
        self.planner.prm["r_sense"] = self.r_sense
        for s in sp:
            if not self.planner.prm["v_min"] <= s <= self.planner.prm["v_max"]:
                raise ValueError("DWA speed outside [v_min, v_max]")
        self.req = {}
        self.last_diagnostics = {}

    def reset(self, n_uav, goals, prm, workspace):
        super().reset(n_uav, goals, prm, workspace)
        for key in self.CHECK_KEYS:
            if key in prm and key in self.planner.prm and float(prm[key]) != float(self.planner.prm[key]):
                raise ValueError(f"engine prm[{key}]={prm[key]} differs from planner {self.planner.prm[key]}")
        self.req = {}

    def speed_request(self, i):
        return self.req.get(int(i))

    def act(self, i, pos, vel, goal, obstacles, radii):
        from validation_r10.engine import speed_step
        from validation_r9.engine import outside_workspace
        pos, goal = _check_state(pos, goal)
        vel = np.asarray(vel, dtype=float)
        obstacles, radii = _obs(obstacles, radii)
        if len(radii) and not np.all(radii == R_OBS):
            raise NotImplementedError("DWA arm supports the uniform obstacle radius only")
        pl = self.planner
        if len(obstacles):
            obstacles = obstacles[np.linalg.norm(obstacles - pos, axis=1) < self.r_sense]
        g_hat = (goal - pos) / (np.linalg.norm(goal - pos) + 1e-9)
        d0 = np.linalg.norm(goal - pos)
        rows = []
        for d in pl._candidates(g_hat):
            for s in self.speeds:
                sp, sv = pos.copy(), vel.copy()
                failed, clear = False, np.inf
                for _ in range(pl.prm["horizon"]):
                    sp, sv = speed_step(pl._rollout_step, sp, sv, d, s, pl.prm)
                    if outside_workspace(sp):
                        failed = True
                        break
                    if len(obstacles):
                        md = float(np.linalg.norm(obstacles - sp, axis=1).min() - pl.r_sum)
                        clear = min(clear, md)
                        if md < 0:
                            failed = True
                            break
                rows.append((d0 - np.linalg.norm(goal - sp), min(clear, self.cap), s, failed, d))
        pool = [r for r in rows if not r[3]]

        def norm(x):
            x = np.asarray(x, dtype=float)
            rg = x.max() - x.min()
            return (x - x.min()) / rg if rg > 1e-9 else np.full_like(x, 0.5)
        if pool:
            a, b, c = self.weights
            score = a * norm([r[0] for r in pool]) + b * norm([r[1] for r in pool]) + c * norm([r[2] for r in pool])
            best = pool[int(np.argmax(score))]
        else:
            best = rows[int(np.argmax([r[0] for r in rows]))]
        self.req[int(i)] = float(best[2])
        self.last_diagnostics = dict(candidates=len(rows), failing=sum(r[3] for r in rows))
        return np.asarray(best[4], dtype=float)


POLICIES = {
    "dwa": DWAPolicy,
    "kmpl_k75": KMPLPolicy,
    "kmpl_h": KMPLPolicy,
    "kmpl_clear": KMPLPolicy,
    "dwa_clear": DWAPolicy,
    "kmpl_k75_clear": KMPLPolicy,
    "legacy_apf": LegacyAPF,
    "kmpl": KMPLPolicy,
    "kmpl_noboundary": KMPLPolicy,
    "surface_apf": SurfaceAPF,
    "vfh3d": VFHPlus3D,
}


def build_policy(name, cfg, dyn_key):
    """Runner entry point. cfg is a plain dict (bank entry or option dict); idx is ignored."""
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    cfg = {k: v for k, v in dict(cfg or {}).items() if k != "idx"}
    if name == "legacy_apf":
        return LegacyAPF(cfg["beta_mult"], cfg["d_safe"])
    if name in ("kmpl", "kmpl_noboundary"):
        return KMPLPolicy(dyn_key, r_sense=cfg.get("r_sense", 30.0),
                          boundary_prediction=(name == "kmpl"))
    if name == "kmpl_h":
        pol = KMPLPolicy(dyn_key, r_sense=cfg.get("r_sense", 30.0))
        pol.planner.prm["horizon"] = int(cfg["horizon"])
        pol.name = "kmpl_h"
        return pol
    if name == "kmpl_clear":
        pol = KMPLPolicy(dyn_key, r_sense=cfg.get("r_sense", 30.0))
        pol.planner.r_sum = float(pol.planner.r_sum) + float(cfg["clearance"])
        pol.name = "kmpl_clear"
        return pol
    if name == "kmpl_k75":
        pol = KMPLPolicy(dyn_key, r_sense=cfg.get("r_sense", 30.0))
        pol.planner.yaws = np.radians(np.array(K75_YAWS_DEG))
        pol.planner.pitches = np.radians(np.array(K75_PITCHES_DEG))
        pol.name = "kmpl_k75"
        return pol
    if name == "kmpl_k75_clear":
        pol = KMPLPolicy(dyn_key, r_sense=cfg.get("r_sense", 30.0))
        pol.planner.yaws = np.radians(np.array(K75_YAWS_DEG))
        pol.planner.pitches = np.radians(np.array(K75_PITCHES_DEG))
        pol.planner.r_sum = float(pol.planner.r_sum) + float(cfg["clearance"])
        pol.name = "kmpl_k75_clear"
        return pol
    if name == "dwa_clear":
        cfg2 = {k: v for k, v in cfg.items() if k != "clearance"}
        pol = DWAPolicy(dyn_key, speeds=cfg2.get("speeds", (10.0,)), weights=cfg2.get("weights", (0.6, 0.3, 0.1)),
                        cap=cfg2.get("cap", 40.0), r_sense=cfg2.get("r_sense", 30.0))
        pol.planner.r_sum = float(pol.planner.r_sum) + float(cfg["clearance"])
        pol.name = "dwa_clear"
        return pol
    if name == "dwa":
        return DWAPolicy(dyn_key, speeds=cfg.get("speeds", (10.0,)), weights=cfg.get("weights", (0.6, 0.3, 0.1)),
                         cap=cfg.get("cap", 40.0), r_sense=cfg.get("r_sense", 30.0))
    if name == "surface_apf":
        if "kappa" in cfg:
            k_rot = apf_k_rot(cfg["kappa"], cfg["eta"])
            if "k_rot" in cfg and float(cfg["k_rot"]) != k_rot:
                raise ValueError("kappa and k_rot disagree")
        else:
            k_rot = cfg["k_rot"]
        return SurfaceAPF(cfg["eta"], cfg["rho0"], k_rot, cfg["k_wall"],
                          rho_wall=cfg.get("rho_wall"), repulsion=cfg.get("repulsion", "surface"))
    if "mu_idx" in cfg:
        cfg["mu"] = VFH_MU[int(cfg.pop("mu_idx"))]
    return VFHPlus3D(dyn_key, **cfg)
