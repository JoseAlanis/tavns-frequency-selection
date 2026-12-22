"""Figure 2: schematic of the FC-pattern distance framework and candidate-frequency selection (four data panels, house style).

Every value shown is data-driven: the 4 x 4 matrix is the HC baseline template of the chosen source, the six-edge vectors
are the template and one example MDD participant (largest reduction from baseline to the candidate frequency, stated in the caption), and the bars are that participant's distances
at the four active frequencies. Three panels, letters A-C (template; patterns at baseline, sham and the four frequencies with distances; candidate); all descriptions live in the caption.

    uv run python figures/fig2.py --source primary
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from style import (CM, FIGURE_WIDTH, BLUE, VERMILLION, GREEN, INK, FREQ, ROOT, apply_style, export_figure, panel_title)
from common import ACTIVE, NODE_NAMES, base_parser, fc_file, load_tables
sys.path.insert(0, str(ROOT / "analysis"))
from fc_core import edges, hc_template, load_fc, edge_indices

NODE_COL = [INK] * 4   # node names in text colour


def main(argv=None):
    ap = base_parser(__doc__); ap.add_argument("--example", default=None, help="participant ID to show instead of the rule-based choice")
    A = ap.parse_args(argv)
    apply_style()
    hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(fc_file(A.source))
    names = [{"Precuneus": "Prec"}.get(NODE_NAMES.get(str(x), str(x)), NODE_NAMES.get(str(x), str(x))) for x in nodes[:4]]
    E_hc = edges(hc[..., :4, :4]); i0 = conds.index("RS0"); template = hc_template(E_hc, i0)
    dist, _, cand = load_tables(A.source, A.results)
    reduction = dist["RS0"] - dist[ACTIVE].min(axis=1)                         # baseline distance minus candidate distance
    example = reduction.idxmax()                                              # participant with the largest reduction (stated in the caption)
    if A.example: example = A.example
    ex_edges = edges(mdd[ids_mdd.index(example), i0, :4, :4]); ex_d = dist.loc[example, ACTIVE].to_numpy(float); best = int(np.argmin(ex_d))
    i, j = edge_indices(4); edge_names = [f"{names[a]}\u2013{names[b]}" for a, b in zip(i, j)]
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")

    ex_idx = ids_mdd.index(example); shown = ["Sham"] + list(ACTIVE)
    act_edges = {c: edges(mdd[ex_idx, conds.index(c), :4, :4]) for c in shown}
    act_d = {c: 1 - np.corrcoef(template, act_edges[c])[0, 1] for c in shown}

    fig = plt.figure(figsize=(FIGURE_WIDTH, 7.6 * CM))
    axA = fig.add_axes([0.03, 0.225, 0.227, 0.52])         # square in figure units (17.4 x 7.6 cm); centred on the vertical centre of B and C (0.485)
    axB = fig.add_axes([0.34, 0.14, 0.32, 0.72])           # data-unit scale: 0.0175 of the figure width per unit
    axC = fig.add_axes([0.80, 0.17, 0.19, 0.63])

    # A: HC baseline template, upper triangle only
    ax = axA; Mt = np.full((4, 4), np.nan); Mt[i, j] = template
    im = ax.imshow(np.ma.masked_invalid(Mt), cmap=cmap, vmin=-1, vmax=1)
    for r_, c_ in zip(i, j):
        ax.text(c_, r_, f"{Mt[r_, c_]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(Mt[r_, c_]) > .55 else INK)
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_facecolor("white")
    for k in range(4):                                               # node names on the empty diagonal cells
        ax.text(k, k, names[k], ha="center", va="center", fontsize=8.5, color=NODE_COL[k], fontweight="bold")
    cax = fig.add_axes([0.115, 0.163, 0.10, 0.026])       # below the matrix; its label on the level of the other bottom labels
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1]); cb.ax.tick_params(length=2, labelsize=8.5); cb.set_label("robust Pearson $r$", labelpad=1, fontsize=8.5); cb.outline.set_edgecolor("#8C949D")
    ax.text(0.625, 1.02, "HC FC template", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
    panel_title(ax, "A", x=-0.06, y=1.34)

    # B: six-edge patterns, HC template | baseline | sham | four active conditions, with the distance to the template
    ax = axB; ax.axis("off"); ax.set_xlim(-3.9, 14.4); ax.set_ylim(-1.4, 7.8)     # columns (y 0-6) shorter than the axes of C, centred on its vertical centre
    columns = [("HC template", template, INK, None), (f"{example} baseline", ex_edges, INK, 1 - np.corrcoef(template, ex_edges)[0, 1])]
    columns += [(f"{example} " + ("sham" if c == "Sham" else c), act_edges[c], FREQ.get(c, "#8C8C8C"), act_d[c]) for c in shown]
    xs = [2.2 * k for k in range(7)]                             # equally spaced columns
    for col_x, (title, vec, col, d) in zip(xs, columns):
        for k in range(6):
            ax.add_patch(Rectangle((col_x, 5 - k), 1, 1, fc=cmap((vec[k] + 1) / 2), ec=INK, lw=.6))
        sel = title.endswith(ACTIVE[best])
        if sel:
            ax.add_patch(Rectangle((col_x - .12, -.12), 1.24, 6.24, fc="none", ec=col, lw=1.6, zorder=4))
        ax.text(col_x + .5, 6.25, title, ha="left", va="bottom", rotation=45, rotation_mode="anchor", fontsize=8.5, color=col, fontweight="bold" if sel else "normal")
        if d is not None:
            ax.text(col_x + .5, -.4, f"{d:.2f}", ha="center", va="top", fontsize=8.5, color=col if sel else INK, fontweight="bold" if sel else "normal")
    ax.text(xs[1] + .5 + (xs[-1] - xs[1]) / 2, -1.95, "$d = 1 - r$, distance from the HC template", ha="center", va="top", fontsize=8.5)
    for k in range(6):
        ax.text(-.25, 5.5 - k, edge_names[k], ha="right", va="center", fontsize=8.5)
    panel_title(ax, "B", x=-0.09, y=1.08)

    # C: distances per active frequency for the example participant
    ax = axC
    ax.bar(range(4), ex_d, color=[FREQ[f] if k == best else "#C9D0D8" for k, f in enumerate(ACTIVE)], edgecolor=INK, lw=.5, width=.7)
    ax.set_xticks(range(4)); ax.set_xticklabels([f.replace(" Hz", "") for f in ACTIVE]); ax.set_xlabel("frequency (Hz)", labelpad=2, fontsize=8.5); ax.set_ylabel("$d$", fontsize=8.5); ax.tick_params(labelsize=8.5)
    ax.set_ylim(0, max(ex_d) * 1.35)
    ax.annotate("selected", (best, ex_d[best]), (best, max(ex_d) * 1.25), ha="center", fontsize=8.5, color=FREQ[ACTIVE[best]], arrowprops=dict(arrowstyle="-|>", color=FREQ[ACTIVE[best]], lw=.9, mutation_scale=8))
    ax.text(0.5, 1.02, f"{example} candidate frequency", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
    panel_title(ax, "C", x=-0.40, y=1.19)

    paths = export_figure(fig, A.out, A.name or "Fig2")
    print(f"Fig2: source {A.source}, nodes {names}, example participant {example}, selected {ACTIVE[best]} -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
