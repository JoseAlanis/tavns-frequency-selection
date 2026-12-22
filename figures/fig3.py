"""Figure 3: baseline deviation from the HC DMN pattern vs depression severity (data-driven, house style).

    uv run python figures/fig3.py --source primary --scale HAMD17

Layout: two rows by two columns; A scatter with the association statistics, B whole-network versus single-edge
associations, C leave-one-participant-out and leave-one-control-out, D leave-one-edge-out.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import gaussian_kde

from style import (CM, FIGURE_WIDTH, GROUP, GREY, INK, REFERENCE_LINE, apply_style, export_figure)
from common import SCALE_NAME, base_parser, edge_label, load_tables, ols_band


def panel_letters(fig, panels, pad=0.012):
    """Bold letters aligned per column with the left edge of the widest label block; bold centred titles on the same line."""
    fig.canvas.draw(); ren = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    def left_edge(ax):
        arts = [a for a in ax.get_yticklabels() + [ax.yaxis.label] if a.get_text()]
        x0 = min([a.get_window_extent(ren).x0 for a in arts] + [ax.get_window_extent(ren).x0])
        return inv.transform((x0, 0))[0]
    columns = {}
    for ax, letter, title, col in panels:
        columns[col] = min(columns.get(col, 1.0), left_edge(ax))
    for ax, letter, title, col in panels:
        pos = ax.get_position()
        fig.text(columns[col], pos.y1 + pad, letter, ha="left", va="bottom", fontsize=12.0, fontweight="bold", color=INK)
        if title:
            fig.text((pos.x0 + pos.x1) / 2, pos.y1 + pad, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)


def main(argv=None):
    ap = base_parser(__doc__); ap.add_argument("--panel-d", choices=["rho", "delta"], default="delta",
                                              help="D: the change in rho with its paired interval (default, manuscript) or the recomputed rho")
    A = ap.parse_args(argv)
    apply_style()
    dist, fig3, cand = load_tables(A.source, A.results)
    scale, sname = A.scale, SCALE_NAME[A.scale]
    t = fig3[fig3.scale == scale]
    whole = t[t.kind == "whole_network"].iloc[0]
    x, y = dist["RS0"].to_numpy(), dist[scale].to_numpy(); n = len(x)
    # MDD participants are coloured by the rank of their baseline distance (light = closest to the template, dark = farthest);
    # the same colours identify the omitted participant in panel C
    rank = dist["RS0"].rank(method="first"); shade = colormaps["Blues"](0.3 + 0.7 * (rank - 1) / (n - 1))
    colour = dict(zip(dist.index, shade))

    fig = plt.figure(figsize=(FIGURE_WIDTH, 13.2 * CM))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], hspace=0.48, wspace=0.52, left=0.08, right=0.99, top=0.94, bottom=0.08)
    axA = fig.add_subplot(gs[0, 0]); axC = fig.add_subplot(gs[0, 1]); axD = fig.add_subplot(gs[1, 1])   # edge associations are panel B
    gsB = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.85)       # C: two stacked raincloud panels
    axB1 = fig.add_subplot(gsB[0]); axB2 = fig.add_subplot(gsB[1], sharex=axB1); axB = axB1

    # ---- A: scatter with descriptive OLS band; rho and fixed-template CI at the bottom right
    grid = np.linspace(0, max(x.max() * 1.05, .05), 100); fit, lo, hi = ols_band(x, y, grid)
    axA.fill_between(grid, lo, hi, color=GREY, alpha=.18, lw=0)
    axA.plot(grid, fit, color=INK, lw=1.4)
    axA.scatter(x, y, s=42, c=shade, edgecolors="white", linewidths=.7, zorder=3)
    axA.set_xlabel("Distance from HC template ($1 - r$)"); axA.set_ylabel(f"{sname} score")
    axA.set_xlim(-.01, grid[-1]); axA.set_ylim(min(y.min() - 2, 0) if y.min() < 5 else y.min() - 2.5, y.max() + 2.5)
    axA.text(.97, .04, f"Spearman $\\rho$ = {whole.rho:.2f}\n95% CI [{whole.ci_lo:.2f}, {whole.ci_hi:.2f}]",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=9.0, color=INK)

    # ---- C (bottom left): leave-one-out (top, one point per omitted patient) and template robustness (bottom, one point per omitted
    #         control = one run of template construction), horizontal rainclouds on a shared rho axis
    rng = np.random.default_rng(3)
    loo_rows = t[t.kind == "loo_mdd"]; loo = loo_rows.rho.to_numpy(); loh = t[t.kind == "loo_hc_template"].rho.to_numpy()
    stab = t[t.kind == "loo_hc_template"].rank_stability.to_numpy()
    loo_colours = [colour[i] for i in loo_rows.label]
    allv = np.concatenate([loo, loh, [whole.rho]]); span = allv.max() - allv.min()
    xs = np.linspace(allv.min() - .45 * span, allv.max() + .45 * span, 300)
    def raincloud(ax, values, point_colours, fill, label):
        dens = gaussian_kde(values)(xs); dens = .5 * dens / dens.max()
        ax.fill_between(xs, .42, .42 + dens, color=fill, alpha=.28, lw=0)
        ax.plot(xs, .42 + dens, color=fill, lw=1.0)
        ax.scatter(values, rng.uniform(.08, .34, len(values)), s=30, c=point_colours, edgecolors="white", linewidths=.6, zorder=3)
        ax.axvline(whole.rho, color=REFERENCE_LINE, lw=1.1, ls="--", zorder=1)
        ax.set_ylim(0, 1.0); ax.set_yticks([]); ax.set_ylabel(label)
    raincloud(axB1, loo, loo_colours, GROUP["MDD"], "leave one\nMDD out")
    raincloud(axB2, loh, GREY, GREY, "leave one\nHC out")
    axB1.tick_params(axis="x", labelbottom=True)         # tick labels on both raincloud panels
    axB2.set_xlim(xs[0], xs[-1]); axB2.set_xlabel("Spearman $\\rho$")
    # rank stability of the MDD ordering across rebuilt templates (mean/min) is stated in the caption and the text

    # ---- B (top right): whole-network vs single-edge associations
    dev = t[t.kind == "edge_deviation"].reset_index(drop=True)
    labels = ["whole network"] + [edge_label(l) for l in dev.label]
    rho = [whole.rho] + dev.rho.tolist(); lo = [whole.ci_lo] + dev.ci_lo.tolist(); hi = [whole.ci_hi] + dev.ci_hi.tolist()
    ypos = np.arange(len(labels))[::-1]
    axC.axvline(0, color=REFERENCE_LINE, lw=1.1, ls="--", zorder=1)   # same zero line as panel B
    for k, (yy, r, l, h) in enumerate(zip(ypos, rho, lo, hi)):   # black = interval excludes zero (same rule in D); whole network thicker
        col = INK if (l > 0 or h < 0) else GREY; lw, ms = (2.0, 5.5) if k == 0 else (1.4, 4.6)
        axC.errorbar(r, yy, xerr=[[r - l], [h - r]], fmt="o", color=col, ecolor=col, elinewidth=lw, capsize=0, ms=ms, mec="white", mew=.5)
    axC.set_yticks(ypos); axC.set_yticklabels(labels); axC.set_xlabel(f"Spearman $\\rho$ with {sname}")
    axC.set_xlim(-1.0, 1.0)                                # full rho range; major ticks every 0.5, minor at the quarters
    axC.set_xticks(np.arange(-1, 1.01, .5)); axC.set_xticks(np.arange(-.75, .76, .5), minor=True)
    axC.tick_params(axis="x", which="minor", length=1.8)
    axC.grid(axis="x", which="major", color="#E3E7EC", lw=.8); axC.set_axisbelow(True)   # light vertical grid at the major ticks
    
    # ---- D: leave-one-edge-out: the whole-network association recomputed without each edge, on panel B's rho scale
    #         (either the recomputed rho or the change with its paired interval)
    loe = t[t.kind == "leave_one_edge_out"].reset_index(drop=True); ypos = np.arange(len(loe))[::-1]
    axD.axvline(whole.rho, color=REFERENCE_LINE, lw=1.1, ls="--", zorder=1)   # full-sample rho, as in panel C
    if A.panel_d == "rho":
        for yy, row in zip(ypos, loe.itertuples()):           # dot: recomputed rho; bar: paired bootstrap interval of the change,
            lo, hi = whole.rho + row.ci_lo, whole.rho + row.ci_hi # translated onto the rho axis (rho_all + delta interval)
            axD.errorbar(row.rho, yy, xerr=[[row.rho - lo], [hi - row.rho]], fmt="o", color=INK, ecolor=GREY,
                         elinewidth=1.4, capsize=0, ms=4.6, mec="white", mew=.5, zorder=3)
        axD.set_xlim(-0.05, 1.0); axD.set_xlabel("Spearman $\\rho$ without the edge")
        axD.set_xticks(np.arange(0, 1.01, .25)); axD.set_xticks([], minor=True)  # major ticks and grid every 0.25
    else:                                                      # the change itself, zero line as reference
        axD.lines[0].set_xdata([0, 0])
        for yy, row in zip(ypos, loe.itertuples()):           # same rule as B: black only where the interval excludes zero
            col = INK if (row.ci_lo > 0 or row.ci_hi < 0) else GREY
            axD.errorbar(row.delta_rho, yy, xerr=[[row.delta_rho - row.ci_lo], [row.ci_hi - row.delta_rho]], fmt="o", color=col, ecolor=col,
                         elinewidth=1.4, capsize=0, ms=4.6, mec="white", mew=.5, zorder=3)
        axD.set_xlim(-.45, .45); axD.set_xlabel("$\\Delta\\rho = \\rho_{\\mathrm{edge\\ removed}} - \\rho_{\\mathrm{all\\ edges}}$")
        axD.set_xticks(np.arange(-.4, .41, .2)); axD.set_xticks(np.arange(-.3, .31, .2), minor=True)
    axD.set_yticks(ypos); axD.set_yticklabels([edge_label(l) for l in loe.label])
    axD.tick_params(axis="x", which="minor", length=1.8)
    axD.grid(axis="x", which="major", color="#E3E7EC", lw=.8); axD.set_axisbelow(True)
    for ax in (axA, axB1, axB2, axC, axD):                      # 9-pt ticks, 10-pt axis labels
        ax.tick_params(labelsize=9.0)
        ax.xaxis.label.set_fontsize(10.0); ax.yaxis.label.set_fontsize(10.0)

    pos = axC.get_position(); shift = 0.05                   # right column narrower: left edges moved right to make room for the edge labels
    axC.set_position([pos.x0 + shift, pos.y0, pos.width - shift, pos.height])
    pos = axD.get_position(); axD.set_position([pos.x0 + shift, pos.y0, pos.width - shift, pos.height])
    panel_letters(fig, [(axA, "A", "Relationship between depression\nand baseline DMN FC pattern", 0), (axC, "B", "Whole-network vs.\nsingle-edge associations", 1),
                        (axB1, "C", "MDD participant influence", 0), (axB2, "", "HC template robustness", 0), (axD, "D", "Leave-one-edge-out robustness", 1)])

    name = A.name or "Fig3"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}, scale {scale}, rho {whole.rho:.3f} CI [{whole.ci_lo:.3f}, {whole.ci_hi:.3f}] p {whole.p:.4f}, n {n} -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
