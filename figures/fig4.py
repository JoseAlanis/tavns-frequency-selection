"""Figure 4: DMN FC-pattern distance by condition and candidate connectivity-defined frequencies (data-driven).

    uv run python figures/fig4.py --source primary

Layout: A full-width heatmap (conditions on y in session order from the bottom, participants on x ordered by
baseline distance), B advantage over baseline (positive = closer), C candidate counts. `draw()` is shared with figS5.py (same figure for the
healthy controls against leave-one-out references).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from style import (CM, FIGURE_WIDTH, FREQ, FREQ_MARKER, INK, REFERENCE_LINE, apply_style, export_figure, legend_handle, panel_title)
from common import ACTIVE, base_parser, load_tables


def draw(order, D, sham, cands, group="MDD", reference="HC template", title_a="DMN functional connectivity distance by condition in the MDD sample", minimal=False):
    """order: participant IDs; D: n x 5 (baseline + four active distances); sham: n; cands: candidate frequency per participant.

    minimal=True: no panel titles, participant IDs or bar annotations, short axis labels;
    the caption carries the explanations."""
    n = len(order)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 15.8 * CM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1], height_ratios=[1, 1.6], hspace=0.75 if not minimal else 0.3, wspace=0.5 if not minimal else 0.4,
                  left=0.07, right=0.98, top=0.95 if not minimal else 0.97, bottom=0.08)
    axA = fig.add_subplot(gs[0, :]); axB = fig.add_subplot(gs[1, 0]); axC = fig.add_subplot(gs[1, 1])

    # ---- A: heatmap, rows = conditions in session order from the bottom (baseline, sham, four frequencies), columns = participants
    rows = ["baseline", "sham"] + ACTIVE
    M = np.vstack([D[:, 0], sham, D[:, 1:].T])                         # 6 conditions x n participants
    vmax = np.nanmax(M)
    im = axA.imshow(M, aspect="auto", cmap="Reds", vmin=0, vmax=vmax, interpolation="nearest", origin="lower")   # redder = farther from the reference
    for i, c in enumerate(cands):
        r = 2 + ACTIVE.index(c); axA.add_patch(Rectangle((i - .5, r - .5), 1, 1, fill=False, ec=INK, lw=1.3))
    axA.set_yticks(range(len(rows))); axA.set_yticklabels(rows); axA.set_xticks(range(n)); axA.set_xticklabels(order, rotation=90)
    axA.set_xlabel(f"{group} participant\n(ordered by distance from {reference} at baseline)"); axA.set_ylabel("Condition")
    if minimal:
        axA.set_xticks([]); axA.set_xlabel("Participants"); axA.set_ylabel("")
    axA.tick_params(axis="both", length=0)
    for spine in axA.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=axA, fraction=.025, pad=.02); cb.set_label("Distance ($1 - r$)" if minimal else f"Distance from {reference}\n($1 - r$)", fontsize=10.0); cb.ax.tick_params(labelsize=9.0)
    cb.outline.set_edgecolor("#8C949D")
    panel_title(axA, "A", None if minimal else title_a, x=-0.06)

    # ---- B: advantage over baseline = baseline minus active distance, positive = closer to the reference (same sign as
    #      Fig. 5); symmetric range in steps of 0.2 around the largest value
    change = D[:, [0]] - D[:, 1:]; ypos = np.arange(n)[::-1]
    axB.axvline(0, color=REFERENCE_LINE, lw=1.1, ls="--", zorder=1)
    for i in range(n):
        for k, f in enumerate(ACTIVE):
            sel = cands[i] == f
            axB.plot(change[i, k], ypos[i], FREQ_MARKER[f], ms=6.2 if sel else 3.6, mfc=FREQ[f], mec=INK if sel else FREQ[f], mew=1.0 if sel else .4, zorder=3 if sel else 2)
    axB.set_yticks(ypos); axB.set_yticklabels(order); axB.set_ylim(-.8, n - .2)
    axB.set_xlabel("Advantage over baseline" if minimal else f"Advantage over baseline\n(positive = closer to {reference})")
    if minimal:
        axB.set_yticks([]); axB.set_ylabel("Participants")
    lim = np.ceil(np.nanmax(np.abs(change)) / .2) * .2
    axB.set_xlim(-lim - .05, lim + .05); axB.set_xticks(np.arange(-lim, lim + .01, .2)); axB.set_xticks(np.arange(-lim + .1, lim, .2), minor=True)
    axB.tick_params(axis="x", which="minor", length=1.8)
    axB.grid(axis="x", which="major", color="#E3E7EC", lw=.8); axB.set_axisbelow(True)
    axB.grid(axis="y", which="major", color="#E3E7EC", lw=.6, ls=(0, (1, 2.5)))   # faint dotted row guides
    axB.legend(handles=[legend_handle(f, FREQ[f], FREQ_MARKER[f]) for f in ACTIVE], loc="upper left", bbox_to_anchor=(1.01, 1.02), fontsize=9.0, handletextpad=.3, borderaxespad=0)
    panel_title(axB, "B", None if minimal else "Advantage over baseline", x=-0.16 if not minimal else -0.08)

    # ---- C: candidate distribution
    counts = [cands.count(f) for f in ACTIVE]
    bars = axC.bar(range(4), counts, color=[FREQ[f] for f in ACTIVE], edgecolor=INK, lw=.6, width=.68)
    if not minimal:
        for b, c in zip(bars, counts):
            axC.text(b.get_x() + b.get_width() / 2, c + .25, f"{c}\n({100 * c / n:.1f} %)", ha="center", va="bottom", fontsize=9.0)
    axC.set_xticks(range(4)); axC.set_xticklabels(ACTIVE); axC.set_ylabel("Number of participants")
    axC.set_xlabel("Candidate frequency" if minimal else "Active frequency with the smallest distance")
    axC.set_ylim(0, max(counts) + (1 if minimal else 3)); axC.set_yticks(range(0, max(counts) + (2 if minimal else 4), 2))
    panel_title(axC, "C", None if minimal else "Candidate frequencies", x=-0.14)

    for ax in (axA, axB, axC):                               # same sizes as Fig. 3: 9-pt ticks, 10-pt axis labels
        ax.tick_params(axis="both", which="major", labelsize=9.0); ax.xaxis.label.set_fontsize(10.0); ax.yaxis.label.set_fontsize(10.0)
    for lab in axA.get_xticklabels() + axB.get_yticklabels():
        lab.set_fontsize(8.0)                                  # participant IDs slightly smaller so 19 rows/columns fit
    return fig, counts


def main(argv=None):
    A = base_parser(__doc__).parse_args(argv)
    apply_style()
    dist, fig3, cand = load_tables(A.source, A.results)
    order = dist["RS0"].sort_values().index.tolist()                     # participants ordered by baseline distance
    D = dist.loc[order, ["RS0"] + ACTIVE].to_numpy(); cands = cand.loc[order, "candidate"].tolist()
    sham = dist.loc[order, "Sham"].to_numpy()
    fig, counts = draw(order, D, sham, cands)
    name = A.name or "Fig4"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; candidates " + ", ".join(f"{f} {c}/{len(order)}" for f, c in zip(ACTIVE, counts)) + f" -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
