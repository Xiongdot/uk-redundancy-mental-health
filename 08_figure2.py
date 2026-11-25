"""Reproduce Figure 2 from an authorised local UKHLS analysis build.

Run 04_stack.py first with the project's usual WORK_DIR setting. Install
matplotlib==3.11.1 alongside the repository's requirements, then run:

    python 08_figure2.py

The input is WORK_DIR/units.parquet (default: ./work/units.parquet).
The output is WORK_DIR/Figure2.pdf by default. Use --output to change it.
The analysis input and generated figure should stay local pending
statistical disclosure review of the event-level markers in Panel A.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# Colours and type shared with the other main figures.
INK = "#182531"
TEAL = "#186b71"        # severe projected shortfall (filled: income at/above benchmark, open: below)
GREY = "#59646b"        # smaller or no shortfall
TINT = "#eaf4f3"        # highlight (same as the acute window in Figure 1)
SPINE = "#a6afb2"
REFLINE = "#899499"
BENCH = "#66737a"       # benchmark line (100%)
WHISK = "#0d4448"       # CI whiskers on the bars, a shade darker than the bars
MUTED = "#6b767c"

RASTER = True           # Points are rasterised at 1200 dpi. Text and lines stay vector.

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SPINE, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42, "axes.unicode_minus": True,
})


def build_figure(work_dir, output):
    U = pd.read_parquet(work_dir / "units.parquet", columns=[
        "treat", "inc_ratio", "share_earn", "cover", "severe", "xw", "clu",
    ])
    t = U[U.treat == 1].reset_index(drop=True)
    t["x"] = t.inc_ratio
    t["y"] = t.inc_ratio * (1 - t.share_earn)
    assert np.allclose(t.y.clip(upper=5), t.cover, atol=1e-5) and (t.y <= t.x + 1e-9).all() and t.x.gt(0).all()
    t["sev"] = t.severe == 1
    assert ((t.cover <= .25) == t.sev).all()
    t["above"] = t.x >= 1            # household income at or above the benchmark
    t["w"] = t.xw.clip(lower=0)      # cross-sectional weight at the exposure wave
    x, y, w, sev, above = t.x.values, t.y.values, t.w.values, t.sev.values, t.above.values


    def pct(wt, num, den=None):
        den = np.ones(len(wt), bool) if den is None else den
        return 100 * wt[num & den].sum() / wt[den].sum()


    def stats(wt):
        return {
            "sev_below": pct(wt, sev, ~above),
            "sev_above": pct(wt, sev, above),
            "above_among_sev": pct(wt, above, sev),
            "below_among_sev": pct(wt, ~above, sev),
        }


    # linked person-household clusters, 2,000 draws: the same bootstrap as the cross-classification table in the supplement
    cl_ids, cl_pos = np.unique(t.clu.values, return_inverse=True)
    first = pd.unique(t.clu.values)                       # clusters in order of appearance (draws are taken from this list)
    pos_first = np.searchsorted(cl_ids, first)
    rng = np.random.default_rng(20261114)
    est = stats(w)
    B = []
    for _ in range(2000):
        pick = rng.choice(len(first), size=len(first), replace=True)
        f = np.bincount(pos_first[pick], minlength=len(cl_ids))[cl_pos]
        B.append(stats(w * f))
    B = pd.DataFrame(B)
    ST = pd.DataFrame({"est": est, "lo": B.quantile(.025), "hi": B.quantile(.975)})


    def clean(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(SPINE)
        ax.tick_params(axis="both", labelsize=8.25, length=2.5, pad=3)
        ax.set_axisbelow(True)


    class Scale:
        """axis transform for panel A. 'sqrt' keeps zero on the axis and the diagonal straight."""

        def __init__(self, xmax, ymax):
            self.xmax, self.ymax = xmax, ymax

        def f(self, v):
            v = np.asarray(v, float)
            return np.sqrt(v)

        def inside(self):
            return (x <= self.xmax) & (y <= self.ymax)

        def setup(self, ax, xt, yt):
            ax.set_xlim(self.f(0), self.f(self.xmax))
            ax.set_ylim(self.f(0), self.f(self.ymax))
            ax.set_xticks(self.f(xt), [f"{int(round(100 * v))}" for v in xt])
            ax.set_yticks(self.f(yt), [f"{int(round(100 * v))}" for v in yt])


    # ------------------------------------------------------------------ panel A: one point per event
    def draw_scatter(ax, sc, s_grey=4.4, s_sev=7.5):
        ins = sc.inside()
        X1, Y1 = sc.f(sc.xmax), sc.f(sc.ymax)
        ax.add_patch(Rectangle((sc.f(1), 0), X1 - sc.f(1), sc.f(.25), color=TINT, lw=0, zorder=0))
        # nothing can lie above the diagonal (remaining income <= household income), so the two thresholds are drawn up to it only
        m = min(sc.xmax, sc.ymax)
        ax.plot([0, sc.f(m)], [0, sc.f(m)], color="#cbd2d5", lw=.7, zorder=1.5)
        # benchmark line a little stronger than the 25% line and drawn over the grey cloud, otherwise it gets lost in it
        ax.plot([sc.f(1), sc.f(1)], [0, sc.f(1)], color=BENCH, lw=1.15, ls=(0, (3, 2)), zorder=3.5)
        ax.plot([sc.f(.25), X1], [sc.f(.25), sc.f(.25)], color=REFLINE, lw=.9, ls=(0, (3, 2)), zorder=2)
        kw = dict(clip_on=False, rasterized=RASTER)
        g = ins & ~sev
        ax.scatter(sc.f(x[g]), sc.f(y[g]), s=s_grey, marker="o", color=GREY, alpha=.33, linewidths=0, zorder=3, **kw)
        g = ins & sev & ~above
        ax.scatter(sc.f(x[g]), sc.f(y[g]), s=s_sev, marker="s", facecolor="white", edgecolor=TEAL, linewidths=.75, zorder=4, **kw)
        g = ins & sev & above
        ax.scatter(sc.f(x[g]), sc.f(y[g]), s=s_sev, marker="s", color=TEAL, alpha=.82, linewidths=0, zorder=5, **kw)


    def key_A(ax, loc=(.012, .995)):
        n = lambda g: f"{int(g.sum()):,}"
        h = [Line2D([], [], color=BENCH, lw=1.0, ls=(0, (3, 2)), label="Benchmark (100%) and severe shortfall threshold (25%)"),
             Line2D([], [], marker="s", ls="none", ms=4.6, mfc=TEAL, mec=TEAL, label=f"Severe shortfall, income at or above benchmark (n={n(sev & above)})"),
             Line2D([], [], marker="s", ls="none", ms=4.4, mfc="white", mec=TEAL, mew=.9, label=f"Severe shortfall, income below benchmark (n={n(sev & ~above)})"),
             Line2D([], [], marker="o", ls="none", ms=4.2, mfc=GREY, mec="none", alpha=.6, label=f"Smaller or no shortfall (n={n(~sev)})")]
        ax.legend(handles=h, loc="upper left", bbox_to_anchor=loc, frameon=False, fontsize=8.15, handletextpad=.5, handlelength=1.5, borderaxespad=0, labelspacing=.42)


    def panel_A(ax):
        sc = Scale(6, 4)
        xt = [0, .25, .5, 1, 1.5, 2, 3, 4, 6]
        yt = [0, .1, .25, .5, 1, 2, 3, 4]
        unit = "% of benchmark, square-root scale"
        clean(ax)
        draw_scatter(ax, sc)
        sc.setup(ax, xt, yt)
        ax.annotate("Benchmark", (sc.f(1), 0), xytext=(0, -15.5), textcoords="offset points", ha="center", va="top", fontsize=8.25, annotation_clip=False)
        ax.set_xlabel(f"Pre-redundancy household income ({unit})", labelpad=11)
        ax.set_ylabel(f"Projected household income\nwithout the worker’s earnings\n({unit})", linespacing=1.12)
        key_A(ax)
        outside = ~sc.inside()
        n = int(outside.sum())
        p = 100 * outside.mean()
        ax.text(.014, .708, f"{n} events ({p:.1f}%) beyond the plotted axis limits\nare not shown", transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=MUTED, linespacing=1.2)
        Y1 = sc.f(sc.ymax)
        ax.text(sc.f(5.74), sc.f(.25) - .013 * Y1, "Hidden financial\nvulnerability",
                ha="right", va="top", fontsize=8.6, weight="bold", linespacing=1.15, zorder=7)


    # ------------------------------------------------------------------ panels B and C
    def bare(ax, xticks):
        ax.set(ylim=(1.62, -.62), yticks=[], xticks=xticks, xlim=(0, xticks[-1]))
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(SPINE)
        ax.tick_params(axis="x", length=2.5, pad=3, labelsize=8.25)


    BAR_B, BAR_C = .46, .58     # bar thickness in row units (about 0.24 and 0.30 inch)


    def panel_B(ax, x_lab):
        """% of events with a severe shortfall in each income group (denominator: events in the group).
        Bars from zero with CI whiskers; open bar = income below benchmark, filled = at or above (as the squares in panel A).
        The numeric estimates and intervals are aligned in a column to the right."""
        rows = [("sev_below", "Below", "benchmark", (~above).sum(), False), ("sev_above", "At or above", "benchmark", above.sum(), True)]
        bare(ax, [0, 25, 50])
        tr = ax.get_yaxis_transform()
        for i, (k, l1, l2, n, filled) in enumerate(rows):
            r = ST.loc[k]
            ax.add_patch(Rectangle((0, i - BAR_B / 2), r.est, BAR_B, facecolor=TEAL if filled else "white", edgecolor=TEAL, lw=1.0, zorder=3, clip_on=False))
            ax.errorbar(r.est, i, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="none", ecolor=WHISK, elinewidth=1.1, capsize=3, capthick=1.1, zorder=5)
            if filled:      # the part of the whisker that lies on the filled bar is drawn in white
                ax.plot([r.lo, r.est - .25], [i, i], color="white", lw=1.1, zorder=6, solid_capstyle="butt")
                ax.plot([r.lo], [i], marker="|", ms=6, mew=1.1, color="white", zorder=6)
            ax.text(x_lab, i - .29, l1, transform=tr, ha="left", va="center", fontsize=8.6)
            ax.text(x_lab, i, l2, transform=tr, ha="left", va="center", fontsize=8.6)
            ax.text(x_lab, i + .29, f"n={n:,}", transform=tr, ha="left", va="center", fontsize=7.8, color=MUTED)
            ax.annotate(f"{r.est:.1f} ({r.lo:.1f} to {r.hi:.1f})", (50, i), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=8.6, annotation_clip=False)
        ax.set_xlabel("Weighted % of events (95% CI)", labelpad=3)


    def panel_C(ax):
        """income group of the severe-shortfall events (denominator: severe-shortfall events)"""
        a, b = ST.loc["below_among_sev"], ST.loc["above_among_sev"]
        bare(ax, [0, 25, 50, 75, 100])
        yb = 1.0
        ax.add_patch(Rectangle((0, yb - BAR_C / 2), a.est - .45, BAR_C, facecolor="white", edgecolor=TEAL, lw=1.0, zorder=3))
        ax.add_patch(Rectangle((a.est + .45, yb - BAR_C / 2), 100 - a.est - .45, BAR_C, facecolor=TEAL, edgecolor=TEAL, lw=1.0, zorder=3))
        ax.text(a.est / 2, yb, f"{a.est:.1f}", ha="center", va="center", fontsize=8.6, zorder=4)
        ax.text(a.est + b.est / 2, yb, f"{b.est:.1f} ({b.lo:.1f} to {b.hi:.1f})", ha="center", va="center", fontsize=8.6, weight="bold", color="white", zorder=4)
        for xx, ha, lab, n in ((0, "left", "Below benchmark", (sev & ~above).sum()), (100, "right", "At or above benchmark", (sev & above).sum())):
            ax.text(xx, -.06, lab, ha=ha, va="center", fontsize=8.6)
            ax.text(xx, .23, f"n={n:,}", ha=ha, va="center", fontsize=7.8, color=MUTED)
        ax.set_xlabel("Weighted % of severe-shortfall events", labelpad=3)


    def figure(output):
        W, H = 6.65, 5.94
        fig = plt.figure(figsize=(W, H))
        box = lambda l, b, w_, h_: fig.add_axes([l / W, b / H, w_ / W, h_ / H])     # inches
        L = .14                             # left edge of the panel titles
        yb, hb = .58, 1.14                  # bottom row: axis baseline and height (same for B and C)
        ytitle = yb + hb + .16
        ya = ytitle + .87
        A = box(.98, ya, 5.57, 2.86)
        panel_A(A)
        fig.text(L / W, (ya + 2.86 + .11) / H, "A   Household income with and without the worker’s earnings", ha="left", va="baseline", fontsize=10, weight="bold")
        # panel B: names from L, bars from bl (1.45 inch for 0-50%), values end near 3.65; panel C from cl to 6.55
        cl = 3.90
        bl, bw = 1.02, 1.45
        Bx = box(bl, yb, bw, hb)
        panel_B(Bx, x_lab=(L + .02 - bl) / bw)
        fig.text(L / W, ytitle / H, "B   Severe shortfall within each income group", ha="left", va="baseline", fontsize=10, weight="bold")
        Cx = box(cl, yb, 6.55 - cl, hb)
        panel_C(Cx)
        fig.text(cl / W, ytitle / H, "C   Where severe shortfalls occurred", ha="left", va="baseline", fontsize=10, weight="bold")
        fig.savefig(output, format="pdf", dpi=1200, bbox_inches="tight", pad_inches=.14)
        plt.close(fig)
    figure(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    work_dir = Path(os.environ.get("WORK_DIR", "./work"))
    output = args.output or (work_dir / "Figure2.pdf")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    build_figure(work_dir, output)


if __name__ == "__main__":
    main()
