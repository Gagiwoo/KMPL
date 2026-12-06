"""Scene figure (no runs): top view of the uniform, clustered and chained layouts for one seed and density,
plus a structural check of the variant scenes (chain lengths and touching spacing, cluster spread).
Scenes come from the scene generator of code version H (code/variants/H_20261120/crescent/validation_r10/scenes.py).
    python r12_scene_figure.py -> figures_r12/scene_layouts_R15_g0.10_s5001.{png,pdf}, r12_scene_check_2026-11-20.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, (__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("code").as_posix() + "/crescent"))
from validation_r10 import scenes as S

OUT = Path(__file__).resolve().parent
G, SEED = 0.10, 5001


def chains(obs, R):
    """Group obstacles connected at exactly 2R (touching) and return group sizes."""
    n = len(obs)
    d = np.linalg.norm(obs[:, None] - obs[None], axis=2)
    adj = np.abs(d - 2 * R) < 1e-6
    seen, sizes = np.zeros(n, bool), []
    for i in range(n):
        if seen[i]:
            continue
        stack, k = [i], 0
        seen[i] = True
        while stack:
            j = stack.pop(); k += 1
            for m in np.where(adj[j] & ~seen)[0]:
                seen[m] = True; stack.append(m)
        sizes.append(k)
    return sizes


def nn_dist(obs):
    d = np.linalg.norm(obs[:, None] - obs[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def main():
    lay = {"uniform": S.make_scene_r10(G, SEED, "inside"),
           "clustered": S.make_scene_r10(G, SEED, "inside_cluster"),
           "chained": S.make_scene_r10(G, SEED, "inside_chain")}
    R = S.R_OBS
    check = {}
    for g in (0.06, 0.10, 0.15):
        for s in range(5001, 5031):
            u = S.make_scene_r10(g, s, "inside").obstacles
            c = S.make_scene_r10(g, s, "inside_cluster").obstacles
            h = S.make_scene_r10(g, s, "inside_chain").obstacles
            sz = chains(h, R)
            row = check.setdefault(str(g), dict(n=[], chain_sizes={}, nn_uniform=[], nn_cluster=[]))
            row["n"].append([len(u), len(c), len(h)])
            for k in sz:
                row["chain_sizes"][str(k)] = row["chain_sizes"].get(str(k), 0) + 1
            row["nn_uniform"].append(float(np.median(nn_dist(u))))
            row["nn_cluster"].append(float(np.median(nn_dist(c))))
    summ = {g: dict(counts_equal=all(a == b == c for a, b, c in v["n"]), n_obstacles=v["n"][0][0],
                    chain_size_histogram=v["chain_sizes"],
                    median_nn_center_distance_uniform=float(np.median(v["nn_uniform"])),
                    median_nn_center_distance_cluster=float(np.median(v["nn_cluster"])))
            for g, v in check.items()}
    (OUT / "r12_scene_check_2026-11-20.json").write_text(json.dumps(dict(script="r12_scene_figure.py",
        seeds="5001-5030", R_obs=R, rows=summ), indent=1))
    for g, v in summ.items():
        print(g, v)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), constrained_layout=True)
    W = S.WORLD
    sc = lay["uniform"]
    for ax, (name, scn) in zip(axes, lay.items()):
        for c in scn.obstacles:
            ax.add_patch(Circle((c[0], c[1]), R, facecolor="#9AA5B1", edgecolor="#4B5563", lw=0.4, alpha=0.75))
        ax.scatter(scn.starts[:, 0], scn.starts[:, 1], s=9, marker="o", color="#1F3A5F", label="start", zorder=3)
        ax.scatter(scn.goals[:, 0], scn.goals[:, 1], s=14, marker="*", color="#B23A48", label="goal", zorder=3)
        ax.set_xlim(0, W[0]); ax.set_ylim(0, W[1]); ax.set_aspect("equal")
        ax.set_title(f"{name} ({len(scn.obstacles)} spheres)", fontsize=10)
        ax.set_xlabel("x (m)", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("y (m)", fontsize=9)
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    d = OUT / "figures_r12"
    d.mkdir(exist_ok=True)
    stem = d / f"scene_layouts_R15_g{G:.2f}_s{SEED}"
    fig.savefig(str(stem) + ".png", dpi=220)
    fig.savefig(str(stem) + ".pdf")
    print(stem)


if __name__ == "__main__":
    main()
