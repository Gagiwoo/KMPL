"""Strong-cluster layout: geometry-only selection (no simulation, no reach results).
The rule was written down before any geometry was computed.

Candidates m (obstacles per cluster centre) in {12, 24, 48} x sigma in {20, 14, 10} m. Every other rule is the one of
inside_cluster in code/variants/H_20261120/crescent/validation_r10/scenes.py: K = ceil(n / m) centres drawn uniformly
in the obstacle box, each obstacle = random centre + N(0, sigma^2 I_3), rejected unless inside the box, centre >= 10.5 m
from all 60 start/goal anchors of the seed, and >= 2 R_OBS = 16 m from every placed obstacle; at most
MAX_OBSTACLE_DRAWS (2,000,000) draws per scene. All candidates use the separate stream STRONG_STREAM, so the selected
candidate's scenes here are exactly the scenes the runner will use (checked in step 2 of the preparation).

Metric (selection): horizontal 4 x 4 quadrat variance-to-mean ratio (VMR) of obstacle-centre counts over the obstacle
box [R_OBS, 250 - R_OBS]^2 (cell 58.5 m), sample variance (ddof = 1), median over seeds 5001-5030, per density.
Rule: feasible (30/30 scenes generated) and median VMR >= 4 at all of gamma 0.06, 0.10, 0.15; among those the weakest
(largest sigma, then smallest m).
Reference only (not used for the selection): the same VMR for uniform (inside) and the existing cluster layout
(m 12, sigma 20, stream 3003, reproduced here and checked byte-equal against scenes.py), VMR with ddof = 0,
median nearest-neighbour centre distance, and the empty-space fraction (share of a 4 m grid of points in the obstacle
box whose distance to every obstacle centre is > 2 R_OBS, i.e. a free pocket of at least one obstacle radius).
Once one scene of a (candidate, density) hits the draw limit the candidate fails the rule there, and the remaining
seeds of that group are not generated (attempted = False); medians are then over the generated scenes only.
    python r14_cluster_select.py -> r14_cluster_select_2026-11-21.json, r14_cluster_select_2026-11-21.md
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SNAP = (__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("code").as_posix() + "/crescent")
sys.path.insert(0, SNAP)
from validation_r10 import scenes as S

OUT = Path(__file__).resolve().parent
SEEDS = list(range(5001, 5031))
GAMMAS = [0.06, 0.10, 0.15]
MS = [12, 24, 48]
SIGMAS = [20.0, 14.0, 10.0]
STRONG_STREAM = 5005
VMR_MIN = 4.0
NQ = 4
WORKERS = 4


def anchors_of(seed):
    b = S._seed_base(int(seed))
    return np.concatenate([b["pairs"]["inside"][0], b["pairs"]["outside"][0],
                           b["pairs"]["inside"][1], b["pairs"]["outside"][1]])


def cluster_obstacles(n, seed, anchors, m, sigma, stream):
    """Same RNG calls and same accept/reject decisions as scenes._variant_obstacles('inside_cluster'), with
    CLUSTER_SIZE -> m, CLUSTER_SIGMA -> sigma, VARIANT_STREAM -> stream. Placed obstacles are kept in a
    preallocated array (same values, same order) only for speed. Returns (obstacles or None, draws)."""
    rng = np.random.default_rng([seed, stream, n])
    olo = np.array([S.R_OBS] * 3)
    ohi = np.array([S.WORLD[0] - S.R_OBS, S.WORLD[1] - S.R_OBS, S.WORLD[2] - S.R_OBS])
    centers = rng.uniform(olo, ohi, size=(int(np.ceil(n / m)), 3))
    obs = np.empty((n, 3))
    count = draws = 0
    while count < n:
        draws += 1
        if draws > S.MAX_OBSTACLE_DRAWS:
            return None, draws - 1
        c = centers[rng.integers(len(centers))] + rng.normal(0.0, sigma, 3)
        if np.any(c < olo) or np.any(c > ohi):
            continue
        if np.linalg.norm(anchors - c, axis=1).min() < S.CLEARANCE:
            continue
        if count and np.linalg.norm(obs[:count] - c, axis=1).min() < 2.0 * S.R_OBS - 1e-9:
            continue
        obs[count] = c
        count += 1
    return obs, draws


def vmr(obs, ddof=1):
    lo, hi = S.R_OBS, S.WORLD[0] - S.R_OBS
    edges = np.linspace(lo, hi, NQ + 1)
    h, _, _ = np.histogram2d(obs[:, 0], obs[:, 1], bins=[edges, edges])
    assert h.sum() == len(obs)
    return float(h.var(ddof=ddof) / h.mean())


def nn_median(obs):
    d = np.linalg.norm(obs[:, None] - obs[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


_GRID = None


def empty_fraction(obs):
    global _GRID
    if _GRID is None:
        ax = [np.arange(S.R_OBS, S.WORLD[i] - S.R_OBS + 1e-9, 4.0) for i in range(3)]
        _GRID = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    free = np.ones(len(_GRID), bool)
    for i in range(0, len(obs), 64):
        d = np.linalg.norm(_GRID[:, None] - obs[None, i:i + 64], axis=2).min(axis=1)
        free &= d > 2.0 * S.R_OBS
    return float(free.mean())


def stats(obs):
    return dict(vmr=vmr(obs, 1), vmr_ddof0=vmr(obs, 0), nn_median=nn_median(obs), empty_fraction=empty_fraction(obs))


def job(args):
    kind, m, sigma, g, seed = args
    n = S.n_obstacles(g)
    t0 = time.time()
    if kind == "uniform":
        obs, draws = S.make_scene_r10(g, seed, "inside").obstacles, None
    else:
        stream = S.VARIANT_STREAM["inside_cluster"] if kind == "existing_cluster" else STRONG_STREAM
        obs, draws = cluster_obstacles(n, seed, anchors_of(seed), m, sigma, stream)
    rec = dict(kind=kind, m=m, sigma=sigma, gamma=g, seed=seed, n=n, draws=draws, feasible=obs is not None,
               attempted=True, sec=round(time.time() - t0, 2))
    if obs is not None:
        assert len(obs) == n
        rec.update(stats(obs))
        if kind == "existing_cluster":
            ref = S.make_scene_r10(g, seed, "inside_cluster").obstacles
            rec["equal_to_scenes_py"] = bool(ref.shape == obs.shape and ref.tobytes() == obs.tobytes())
    return rec


def group_job(args):
    """All seeds of one (layout, gamma). A failed scene (draw limit reached) already fails the rule for this
    candidate and density, so the remaining seeds of the group are not generated (recorded as attempted=False)."""
    kind, m, sigma, g = args
    out, failed = [], False
    for s in SEEDS:
        if failed:
            out.append(dict(kind=kind, m=m, sigma=sigma, gamma=g, seed=s, n=S.n_obstacles(g), draws=None,
                            feasible=False, attempted=False))
            continue
        r = job((kind, m, sigma, g, s))
        failed = not r["feasible"]
        out.append(r)
    return out


def med(rs, f):
    v = [r[f] for r in rs if r["feasible"]]
    return float(np.median(v)) if v else None


def main():
    jobs = [("candidate", m, sg, g) for sg in SIGMAS[::-1] for m in MS[::-1] for g in GAMMAS[::-1]]
    jobs += [("uniform", None, None, g) for g in GAMMAS] + [("existing_cluster", 12, 20.0, g) for g in GAMMAS]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = [r for grp in ex.map(group_job, jobs) for r in grp]
    print(f"{len(recs)} scenes in {time.time() - t0:.0f} s")
    assert all(r["equal_to_scenes_py"] for r in recs if r["kind"] == "existing_cluster"), "reimplementation differs"

    def group(kind, m, sigma):
        out = {}
        for g in GAMMAS:
            rs = [r for r in recs if r["kind"] == kind and r["m"] == m and r["sigma"] == sigma and r["gamma"] == g]
            assert len(rs) == len(SEEDS)
            out[f"{g:.2f}"] = dict(n_obstacles=rs[0]["n"], n_feasible=sum(r["feasible"] for r in rs),
                                   n_attempted=sum(r["attempted"] for r in rs),
                                   vmr_median=med(rs, "vmr"), vmr_ddof0_median=med(rs, "vmr_ddof0"),
                                   nn_median=med(rs, "nn_median"), empty_fraction_median=med(rs, "empty_fraction"),
                                   max_draws=max((r["draws"] or 0) for r in rs))
        return out
    ref = dict(uniform=group("uniform", None, None), existing_cluster_m12_s20=group("existing_cluster", 12, 20.0))
    cands = []
    for sg in SIGMAS:
        for m in MS:
            gr = group("candidate", m, sg)
            ok = all(v["n_feasible"] == len(SEEDS) and v["vmr_median"] is not None and v["vmr_median"] >= VMR_MIN
                     for v in gr.values())
            ok0 = all(v["n_feasible"] == len(SEEDS) and v["vmr_ddof0_median"] is not None
                      and v["vmr_ddof0_median"] >= VMR_MIN for v in gr.values())
            cands.append(dict(m=m, sigma=sg, rows=gr, satisfies_rule=ok, satisfies_rule_ddof0=ok0))
    passing = [c for c in cands if c["satisfies_rule"]]
    passing.sort(key=lambda c: (-c["sigma"], c["m"]))
    sel = dict(m=passing[0]["m"], sigma=passing[0]["sigma"]) if passing else None
    p0 = sorted([c for c in cands if c["satisfies_rule_ddof0"]], key=lambda c: (-c["sigma"], c["m"]))
    sel0 = dict(m=p0[0]["m"], sigma=p0[0]["sigma"]) if p0 else None
    doc = dict(script="r14_cluster_select.py", prespec='planning file of 2026-11-21',
               generator="scenes.py inside_cluster logic, parameterized (m, sigma), stream %d" % STRONG_STREAM,
               seeds="5001-5030", gammas=GAMMAS, vmr_definition="4x4 horizontal quadrats over [8, 242]^2 m, "
               "sample variance (ddof 1) / mean of obstacle-centre counts, median over seeds",
               rule="all three densities: 30/30 feasible and median VMR >= 4; pick largest sigma, then smallest m",
               empty_fraction_definition="share of 4 m grid points in the obstacle box farther than 2 R_OBS (16 m) "
               "from every obstacle centre", max_obstacle_draws=S.MAX_OBSTACLE_DRAWS,
               strong_stream=STRONG_STREAM, reference=ref, candidates=cands, selected=sel,
               selected_if_ddof0=sel0, selection_same_under_ddof0=(sel == sel0), per_scene=recs)
    pj = OUT / "r14_cluster_select_2026-11-21.json"
    pj.write_text(json.dumps(doc, indent=1), encoding="ascii")

    def fmt(x, d=2):
        return "n/a" if x is None else f"{x:.{d}f}"
    L = ["# r14 strong cluster: geometry selection (2026-11-21)", "",
         'Rule fixed in planning file of 2026-11-21 before any geometry. VMR = 4x4 horizontal quadrat variance (ddof 1) / mean of obstacle-centre counts, median over seeds 5001-5030. No reach results used.', "",
         "| layout | feasible (0.06/0.10/0.15) | VMR 0.06 | VMR 0.10 | VMR 0.15 | NN median 0.10 (m) | "
         "empty frac 0.10 | rule |", "|---|---|---|---|---|---|---|---|"]

    def row(name, gr, flag):
        f = "/".join(str(gr[k]["n_feasible"]) + ("" if gr[k]["n_attempted"] == len(SEEDS) else
                     f" (stop after {gr[k]['n_attempted']})") for k in ("0.06", "0.10", "0.15"))
        L.append(f"| {name} | {f} | " + " | ".join(fmt(gr[k]["vmr_median"]) for k in ("0.06", "0.10", "0.15"))
                 + f" | {fmt(gr['0.10']['nn_median'], 1)} | {fmt(gr['0.10']['empty_fraction_median'], 3)} | {flag} |")
    row("uniform (reference)", ref["uniform"], "ref")
    row("existing cluster m12 s20 (reference)", ref["existing_cluster_m12_s20"], "ref")
    for c in cands:
        row(f"m{c['m']} s{c['sigma']:g}", c["rows"], "pass" if c["satisfies_rule"] else "fail")
    L += ["", f"Selected: {sel if sel else 'none (stop and report)'}. "
          f"Same selection with ddof 0: {sel == sel0} ({sel0}).", ""]
    pm = OUT / "r14_cluster_select_2026-11-21.md"
    pm.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(pj)


if __name__ == "__main__":
    main()
