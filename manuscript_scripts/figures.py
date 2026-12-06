"""Figures for the revised manuscript: fig_reach (4-panel reach versus density) and fig_layouts (top view of three layouts).

fig_reach: data are the stored means and stored seed-bootstrap 95% intervals of T2_main_inside (10000 resamples, rng 20261117).
fig_layouts: scenes come from the evaluation scene generator (validation_r10/scenes.py in the code version used for the layout runs),
seed 5001, density 0.10, same call as in 11_validation/r12_scene_figure.py.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from common import *

sys.path.insert(0, str(V))
from publication_figure_style import TEXT_WIDTH_PT

PROV = {}
W_IN = TEXT_WIDTH_PT / 72.0
C_KMPL, C_VFH, C_APF = "#0072B2", "#D55E00", "#009E73"


def _style():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7.5, "axes.titleweight": "bold",
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.65, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None, "savefig.dpi": 300,
    })


def fig_reach():
    _style()
    T = vload("r10_revision_tables_2026-11-19.json")
    rows = T["T2_main_inside"]
    assert len(rows) == 40
    gam = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.15, 0.20]
    meth = [("kmpl", "ci_kmpl", "KMPL", C_KMPL, "o", "-"), ("vfh", "ci_vfh", "VFH+", C_VFH, "s", "--"),
            ("surface_apf", "ci_surface_apf", "Surface-distance APF", C_APF, "^", "-.")]
    titles = {"holo": "(a) Holonomic", "R7.5": r"(b) $R_{\min}$ = 7.5 m", "R15": r"(c) $R_{\min}$ = 14.6 m", "R30": r"(d) $R_{\min}$ = 30 m"}
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 3.6), sharex=True, sharey=True)
    for ax, (d, _) in zip(axes.ravel(), DYN):
        for key, ckey, lab, col, mk, ls in meth:
            r = [pick(rows, dyn=d, gamma=g) for g in gam]
            m = np.array([x[key] for x in r])
            lo = np.array([x[ckey][0] for x in r]); hi = np.array([x[ckey][1] for x in r])
            assert np.all(lo <= m + 1e-9) and np.all(m <= hi + 1e-9), (d, key)
            ax.fill_between(gam, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(gam, m, color=col, marker=mk, ms=2.8, mew=0.5, ls=ls, label=lab)
        ax.set_title(titles[d], loc="left")
        ax.set_ylim(0, 1.03)
        ax.set_xlim(-0.004, 0.204)
        ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
        ax.set_xticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
        ax.grid(alpha=0.22, lw=0.45)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel(r"Obstacle density $\gamma$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Contact-free reach")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.945, bottom=0.185, hspace=0.32, wspace=0.08)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_reach.pdf")
    fig.savefig(FIG_DIR / "fig_reach.png", dpi=300)
    plt.close(fig)
    PROV["fig_reach"] = (
        "Figure 3 (fig:reach). File fig_reach.pdf/.png. Data: r10_revision_tables_2026-11-19.json T2_main_inside (40 rows): kmpl, vfh, surface_apf with the stored seed-bootstrap 95% intervals ci_kmpl, ci_vfh, ci_surface_apf "
        "(10000 resamples, rng 20261117; stored, nothing recomputed; the per-seed records were not needed). Inside missions, sampled contact rule, 30 seeds, ten densities 0..0.20 on a linear axis. "
        "Four panels (holonomic, 7.5, 14.6, 30 m), three methods (KMPL, VFH+, surface-distance APF), shaded bands = stored intervals. Assertion: every mean lies inside its interval. "
        "Style: fonts and widths follow 11_validation/publication_figure_style.py (text width 392.9 pt, 6.5 pt text, DejaVu Sans, TrueType-embedded PDF); the curve code of analyze_r9_primary_for_paper.py was not reused because it plots the "
        "previous 20-condition data; the heat map is omitted as instructed. Colours: Okabe-Ito blue/vermillion/green plus distinct markers and line styles. "
        "Intended caption: \"Contact-free reach against obstacle density for inside missions under the sampled rule (mean and 95% interval over 30 seeds).\"")


def _cluster_regen(S, kind, nn, seed, scene_obstacles):
    """Regenerate the cluster centres and each sphere's centre index from the generator's own random stream; assert equality with the scene."""
    import math
    m_, sg_ = S.CLUSTER_PARAMS[kind] if hasattr(S, "CLUSTER_PARAMS") and kind in S.CLUSTER_PARAMS else (S.CLUSTER_SIZE, S.CLUSTER_SIGMA)
    R = S.R_OBS
    b_ = S._seed_base(seed)
    anchors = np.concatenate([b_["pairs"]["inside"][0], b_["pairs"]["outside"][0], b_["pairs"]["inside"][1], b_["pairs"]["outside"][1]])
    assert anchors.shape[0] == 60
    olo = np.array([R] * 3); ohi = np.array([S.WORLD[0] - R, S.WORLD[1] - R, S.WORLD[2] - R])
    rng = np.random.default_rng([seed, S.VARIANT_STREAM[kind], nn])
    centers = rng.uniform(olo, ohi, size=(int(math.ceil(nn / m_)), 3))
    obs_c, idx_c = [], []

    def ok(c, placed):
        if np.any(c < olo) or np.any(c > ohi):
            return False
        if np.linalg.norm(anchors - c, axis=1).min() < S.CLEARANCE:
            return False
        return not (placed and np.linalg.norm(np.array(placed) - c, axis=1).min() < 2.0 * R - 1e-9)
    while len(obs_c) < nn:
        j = rng.integers(len(centers))
        c = centers[j] + rng.normal(0.0, sg_, 3)
        if ok(c, obs_c):
            obs_c.append(c); idx_c.append(j)
    assert np.array_equal(np.array(obs_c), scene_obstacles), kind
    return centers, np.array(idx_c), m_, sg_


def fig_layouts():
    sys.path.insert(0, (__import__("pathlib").Path(__file__).resolve().parents[1].joinpath("code").as_posix() + "/crescent"))
    from validation_r10 import scenes as S
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    _style()
    G, SEED = 0.10, 5001
    lay = [("uniform", "inside", "(a) Uniform"), ("cluster", "inside_cluster", "(b) Weakly clustered"),
           ("chain", "inside_chain", "(c) Chains"), ("strong", "inside_cluster_strong", "(d) Strongly clustered")]
    scn = {k: S.make_scene_r10(G, SEED, ms) for k, ms, _ in lay}
    R = S.R_OBS
    n = {k: len(v.obstacles) for k, v in scn.items()}
    assert len(set(n.values())) == 1, n
    nn = n["uniform"]
    cen = {}
    for k, ms in (("cluster", "inside_cluster"), ("strong", "inside_cluster_strong")):
        cen[k] = _cluster_regen(S, ms, nn, SEED, scn[k].obstacles)
    n_cen = {k: len(v[0]) for k, v in cen.items()}
    assert n_cen["cluster"] == 20, n_cen
    notes = {"uniform": "uniform random centers", "cluster": f"{n_cen['cluster']} cluster centers (+), s.d. {cen['cluster'][3]:g} m",
             "chain": "chains of up to 5 touching spheres", "strong": f"{n_cen['strong']} cluster centers (+), s.d. {cen['strong'][3]:g} m"}
    ob = scn["chain"].obstacles
    d = np.linalg.norm(ob[:, None] - ob[None], axis=2)
    adj = np.abs(d - 2 * R) < 1e-6
    seen = np.zeros(len(ob), bool); groups = []
    for i in range(len(ob)):
        if seen[i]:
            continue
        st, g = [i], []
        seen[i] = True
        while st:
            j = st.pop(); g.append(j)
            for m in np.where(adj[j] & ~seen)[0]:
                seen[m] = True; st.append(m)
        groups.append(sorted(g))
    sizes = sorted(len(g) for g in groups)
    zlo, zhi = float(R), float(S.WORLD[2] - R)
    nz = Normalize(zlo, zhi)
    grey = ListedColormap([(*matplotlib.colormaps["Greys"](v)[:3], 0.78) for v in np.linspace(0.25, 0.70, 256)])
    W = S.WORLD
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 4.9))
    for ax, (k, _, title) in zip(axes.ravel(), lay):
        s_ = scn[k]
        if k in cen:
            centers, idx_c = cen[k][0], cen[k][1]
            for i in range(nn):
                c = s_.obstacles[i]; m = centers[idx_c[i]]
                ax.plot([c[0], m[0]], [c[1], m[1]], color="#6b7280", lw=0.3, alpha=0.6, zorder=1)
        for i in np.argsort(s_.obstacles[:, 2]):
            c = s_.obstacles[i]
            ax.add_patch(Circle((c[0], c[1]), R, facecolor=grey(nz(c[2])), edgecolor="#1f2937", lw=0.35, zorder=2))
        if k == "chain":
            ii, jj = np.where(np.triu(adj, 1))
            for a_, b_ in zip(ii, jj):
                ax.plot([ob[a_, 0], ob[b_, 0]], [ob[a_, 1], ob[b_, 1]], color="#7a1f2b", lw=0.55, zorder=3)
        if k in cen:
            ax.scatter(cen[k][0][:, 0], cen[k][0][:, 1], marker="+", s=16, color="#7a1f2b", linewidths=0.7, zorder=6)
        ax.scatter(s_.starts[:, 0], s_.starts[:, 1], s=7, marker="o", color="#0072B2", edgecolor="white", linewidth=0.3, zorder=4, label="Start")
        ax.scatter(s_.goals[:, 0], s_.goals[:, 1], s=11, marker="*", color="#D55E00", edgecolor="white", linewidth=0.25, zorder=4, label="Goal")
        ax.add_patch(Rectangle((0, 0), W[0], W[1], fill=False, edgecolor="#374151", lw=0.65, zorder=5))
        ax.set_xlim(-6, W[0] + 6); ax.set_ylim(-6, W[1] + 6); ax.set_aspect("equal")
        ax.set_title(title, loc="left", pad=9)
        ax.text(0.0, 1.012, notes[k], transform=ax.transAxes, fontsize=6.5, va="bottom", ha="left")
        ax.set_xticks([0, 100, 200]); ax.set_yticks([0, 100, 200])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("x (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y (m)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2, bbox_to_anchor=(0.46, -0.004))
    fig.subplots_adjust(left=0.085, right=0.865, top=0.935, bottom=0.105, wspace=0.18, hspace=0.34)
    cax = fig.add_axes([0.912, 0.30, 0.014, 0.40])
    cb = fig.colorbar(ScalarMappable(norm=nz, cmap=grey), cax=cax, ticks=[8, 40, 72])
    cb.set_label("Sphere center height z (m)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5, length=2.5, width=0.6)
    cb.outline.set_linewidth(0.5)
    fig.savefig(FIG_DIR / "fig_layouts.pdf")
    fig.savefig(FIG_DIR / "fig_layouts.png", dpi=300)
    plt.close(fig)
    dist = {k: np.linalg.norm(scn[k].obstacles[:, :2] - cen[k][0][cen[k][1]][:, :2], axis=1) for k in cen}
    PROV["fig_layouts"] = (
        "Figure 3 (fig:layouts), 2 x 2 top views: (a) uniform, (b) weakly clustered, (c) chains, (d) strongly clustered; file names unchanged (fig_layouts.pdf/.png). Scenes: validation_r10.scenes.make_scene_r10(0.10, 5001, mission_set) for inside, inside_cluster, inside_chain and inside_cluster_strong "
        "from <runs>/code_snapshot_I_20261121/crescent (no simulation run; a one-off check showed that the uniform, weakly clustered and chain scenes of snapshot I, including starts and goals, are identical to those of snapshot H used before, at seed 5001 and gamma 0.06, 0.10, 0.15). "
        f"Top view (x, y) of all spheres at radius R_OBS = {R:g} m; grey level = sphere centre height on a fixed range {zlo:g}--{zhi:g} m with a vertical colour bar. All four layouts hold {nn} spheres (asserted). "
        f"Cluster centres regenerated from the generator's own random stream for both cluster layouts and asserted equal to the scene (np.array_equal): weakly clustered {n_cen['cluster']} centres (one per {cen['cluster'][2]} obstacles, s.d. {cen['cluster'][3]:g} m), "
        f"strongly clustered {n_cen['strong']} centres (one per {cen['strong'][2]} obstacles, s.d. {cen['strong'][3]:g} m; read from the run, ceil({nn}/{cen['strong'][2]})). "
        f"Median plan distance sphere-to-centre: weak {np.median(dist['cluster']):.0f} m (max {dist['cluster'].max():.0f}), strong {np.median(dist['strong']):.0f} m (max {dist['strong'].max():.0f}). Thin grey lines join each sphere to its centre; centres are dark-red crosses; thin dark-red lines in (c) join touching spheres. "
        f"Chain layout at seed 5001: groups connected at centre distance exactly 2R have sizes {dict((int(s_), sizes.count(s_)) for s_ in sorted(set(sizes)))}. "
        f"Caption proposal: \"Top view of the obstacle layouts for one seed at density 0.10: (a) uniform, (b) weakly clustered, (c) chains of touching spheres and (d) strongly clustered. Each panel shows {nn} spheres with a center spacing of at least 16 m; the gray level gives the sphere height, "
        f"crosses mark the {n_cen['cluster']} (b) and {n_cen['strong']} (d) cluster centers and lines join each sphere to its center or to the sphere it touches.\"")
    return sizes


def build_all():
    fig_reach()
    return fig_layouts()


if __name__ == "__main__":
    print(build_all())
