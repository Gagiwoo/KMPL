"""Physical-size typography for the KMPL manuscript (392.9 PDF-pt text width).

Presentation only: existing data artists, error bars and axis limits are retained.
Use a fixed canvas and bbox_inches=None; cropping changes the final font scale.
"""
import matplotlib as mpl
import numpy as np
from matplotlib.text import Text, Annotation

TEXT_WIDTH_PT = 392.9


def data_signature(fig):
    """Numeric artist payload, independent of typography and axes placement."""
    out = []
    for ax in fig.axes:
        out.append({
            "lines": [(np.asarray(l.get_xdata()).tolist(), np.asarray(l.get_ydata()).tolist()) for l in ax.lines],
            "collections": [([p.vertices.tolist() for p in c.get_paths()], np.asarray(c.get_offsets()).tolist()) for c in ax.collections],
            "images": [(np.asarray(i.get_array()).tolist(), i.get_clim()) for i in ax.images],
            "bars": [(p.get_x(), p.get_y(), p.get_width(), p.get_height()) for p in ax.patches if hasattr(p, "get_width")],
            "limits": (ax.get_xlim(), ax.get_ylim()),
        })
    return repr(out)


def legend(ax, **kw):
    return ax.legend(frameon=False, fontsize=6.5, handlelength=1.35,
                     handletextpad=.45, columnspacing=.8, borderaxespad=0, **kw)


def harmonize(fig, kind):
    before = data_signature(fig)
    mpl.rcParams["savefig.bbox"] = None
    mpl.rcParams["pdf.fonttype"] = 42
    fig.set_layout_engine(None)
    width, height = {"primary": (1, 3.4), "dwa": (1, 2.3),
                     "rotation": (.95, 2.4), "tradeoffs": (1, 3.9),
                     "learning": (.95, 2.5)}[kind]
    fig.set_size_inches(TEXT_WIDTH_PT * width / 72, height)
    for text in fig.findobj(Text):
        text.set_fontsize(6.5)
        text.set_fontfamily("DejaVu Sans")
    for ax in fig.axes:
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(7.5)
            title.set_fontweight("bold")
        ax.tick_params(axis="both", which="major", labelsize=6.5, length=2.5, width=.6, pad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(.65)
        for line in ax.lines:
            line.set_linewidth(.9)
            if line.get_marker() not in ("None", "", " ", None):
                line.set_markersize(3.0)
                line.set_markeredgewidth(.65)
        for collection in ax.collections:
            collection.set_linewidth(.75)
        for grid in ax.get_xgridlines() + ax.get_ygridlines():
            grid.set_linewidth(.45)
            grid.set_alpha(.22)

    if kind == "primary":
        heat, colorbar, *curves = fig.axes
        heat.set_position([.23, .79, .67, .14])
        heat.tick_params(length=0)
        colorbar.set_position([.92, .79, .016, .14])
        for ax, pos in zip(curves, ([.13,.47,.38,.19],[.59,.47,.38,.19],
                                    [.13,.18,.38,.19],[.59,.18,.38,.19])):
            ax.set_position(pos)
            ax.set_xticks([.03,.06,.10,.15,.20], ["0.03","0.06","0.10","0.15","0.20"])
        fig.texts[0].set_position((.035,.405))
        fig.texts[1].set_position((.55,.087))
        for old in list(fig.legends):
            old.remove()
        h, labels = curves[0].get_legend_handles_labels()
        fig.legend(h, labels, loc="lower center", bbox_to_anchor=(.53,.005), ncol=3,
                   frameon=False, fontsize=6.5, handlelength=1.3, columnspacing=.7, handletextpad=.4)
    elif kind == "dwa":
        titles = ["(a) Matched\n300 states", "(b) Speed\ncandidates", "(c) Matched\n1200 states"]
        for i, (ax, title) in enumerate(zip(fig.axes, titles)):
            ax.set_position([.13 + .305*i,.39,.235,.40])
            ax.set_title(title, fontsize=7.5, fontweight="bold", pad=6)
            ax.set_xticks([.03,.10,.20], ["0.03","0.10","0.20"])
            ax.set_xlabel("")
            ax.spines[["top","right"]].set_visible(False)
            legend(ax, loc="upper left", bbox_to_anchor=(0,-.30))
        fig.text(.54,.022,"Obstacle density $\\gamma$",ha="center",fontsize=6.5)
    elif kind == "rotation":
        ax = fig.axes[0]
        ax.set_position([.14,.31,.83,.64])
        ax.set_ylabel("Fraction reached")
        ax.set_xlabel("Rotation-gain multiplier $\\theta$\n($\\theta \\times 1 = 0.5$; Appendix D)", labelpad=5)
        for text in ax.texts:
            label, value = text.get_text().split("\n")
            text.set_text(label.replace("KMPL ", "") + ": " + value.strip("()"))
            text.set_va("bottom")
        ax.text(5.08,.955,"KMPL reference",fontsize=6.5)
        legend(ax, loc="upper center", bbox_to_anchor=(.47,-.36), ncol=3)
    elif kind == "tradeoffs":
        a,b,c = fig.axes
        a.set_position([.13,.69,.35,.20])
        b.set_position([.64,.69,.33,.20])
        c.set_position([.13,.13,.84,.255])
        a.set_title("(a) Lookahead horizon\n($K=15$)", loc="left", fontsize=7.5, pad=6)
        b.set_title("(b) Performance\nand computation", loc="left", fontsize=7.5, pad=6)
        a.set_xlabel("Horizon $H$ (steps)")
        a.set_xticks([1,5,20,40], ["1","5","20","40"])
        b.set_xlabel("Future-state evaluations\nper decision ($K\\times H$)")
        b.set_ylabel("")
        b.tick_params(labelleft=False)
        for l in a.lines:
            if l.get_label() == "Tuned APF mean": l.set_label("APF (tuned)")
            if l.get_label() == "Seed-best APF mean": l.set_label("APF (seed-best)")
        a.get_legend().remove()
        ha,la = a.get_legend_handles_labels()
        fig.legend(ha,la,loc="center",bbox_to_anchor=(.52,.505),ncol=3,
                   frameon=False,fontsize=6.5,handlelength=1.4,columnspacing=1)
        for collection in b.collections:
            if collection.get_label() == "main configuration": collection.set_label("Main setting")
        legend(b,loc="lower right")
        c.set_xticks([0, 1, 2, 3], ["15 m", "20 m", "30 m", "Full map"])
        c.set_xlabel("Sensing condition")
        c.set_title("(c) Sensing condition", loc="left", pad=6)
        for text in list(c.texts):
            if isinstance(text, Annotation) and "equivalence not tested" in text.get_text():
                text.remove()
        for line in c.lines:
            if line.get_label() == "mean":
                line.set_linestyle("--")
                line.set_markerfacecolor("none")
                line.set_zorder(4)
            if list(line.get_xdata()) == [2, 2]:
                line.set_visible(False)
        legend(c,loc="lower right",ncol=2)
    elif kind == "learning":
        ax = fig.axes[0]
        ax.set_position([.27,.24,.69,.70])
        legend(ax,loc="upper center",bbox_to_anchor=(.45,-.19),ncol=1)
        for text in ax.texts[:3]:
            x,y = text.get_position()
            text.set_position((x,y-.03))
            text.set_color("#333333")
            text.set_bbox(dict(facecolor="white",edgecolor="none",pad=.4,alpha=.9))
    for text in fig.findobj(Text):
        text.set_fontsize(5.5)
        text.set_fontweight("normal")
    for ax in fig.axes:
        ax.tick_params(axis="both", which="major", labelsize=5.5)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(6.5)
            title.set_fontweight("normal")
    assert data_signature(fig) == before, f"Numeric artist payload changed: {kind}"
    return fig
