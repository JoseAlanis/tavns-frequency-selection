"""Figure 5: candidate frequency versus baseline and sham, with the best-of-four selection-adjusted null (MDD sample).

Advantage = reference distance minus candidate
distance, so positive values mean the candidate is closer to the HC template than the reference (same sign as Fig. 4B).
Panel C uses the stored selection-adjusted null for the advantage over sham; the baseline comparisons are descriptive.
Layout: A upper left, C lower left, B full height on the right.

    uv run python figures/fig5.py --source primary
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy import stats

from style import (CM, FIGURE_WIDTH, FREQ, FREQ_MARKER, GREY, INK, REFERENCE_LINE, apply_style, export_figure, legend_handle, panel_title)
from common import ACTIVE, base_parser, load_tables, results_dir


def main(argv=None):
    A = base_parser(__doc__).parse_args(argv)
    apply_style()
    dist, fig3, cand = load_tables(A.source, A.results)
    null = np.load((A.results or results_dir(A.source)) / f"fc_selection_null_{A.source}.npz")
    order = cand.sort_values("advantage").index.tolist(); c = cand.loc[order]; n = len(c)
    adv_sham = c.d_sham - c.d_selected; adv_base = c.d_baseline - c.d_selected
    w = stats.wilcoxon(c.d_sham, c.d_selected).pvalue

    fig = plt.figure(figsize=(FIGURE_WIDTH, 14.5 * CM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.15], height_ratios=[1, 1], wspace=.32, hspace=.5, left=.08, right=.98, top=.93, bottom=.08)
    axA = fig.add_subplot(gs[0, 0]); axC = fig.add_subplot(gs[1, 0]); axB = fig.add_subplot(gs[:, 1])

    # ---- A: baseline, sham and candidate distances per participant
    for row in c.itertuples():
        col = FREQ[row.candidate]
        axA.plot([0, 1, 2], [row.d_baseline, row.d_sham, row.d_selected], color=col, lw=.9, alpha=.7)
        for x, v in ((0, row.d_baseline), (1, row.d_sham)):
            axA.plot(x, v, "o", ms=4, mfc="white", mec=col, mew=.9)
        axA.plot(2, row.d_selected, FREQ_MARKER[row.candidate], ms=4.6, mfc=col, mec=INK, mew=.4)
    axA.set_xticks([0, 1, 2]); axA.set_xticklabels(["baseline", "sham", "candidate\nfrequency"]); axA.set_xlim(-.3, 2.3)
    axA.set_ylabel("Distance ($1 - r$)")
    top = max(c.d_baseline.max(), c.d_sham.max(), c.d_selected.max()); axA.set_ylim(-.03, top * 1.08)
    panel_title(axA, "A", "Paired distances", x=-0.25)

    # ---- B: advantage over sham (solid) and over baseline (dashed, lighter), one row per participant; both markers filled,
    #      since both rows describe the candidate (open circles are reserved for the baseline and sham distances in A)
    ypos = np.arange(n) * 1.0; off = .17
    axB.axvline(0, color=REFERENCE_LINE, lw=1, ls="--", zorder=1)
    for yy, row, a_s, a_b in zip(ypos, c.itertuples(), adv_sham, adv_base):
        col = FREQ[row.candidate]; m = FREQ_MARKER[row.candidate]
        axB.plot([0, a_s], [yy + off, yy + off], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
        axB.plot([0, a_b], [yy - off, yy - off], color=col, lw=1.6, ls=(0, (2.2, 1.4)), alpha=.5, zorder=2)
        axB.plot(a_s, yy + off, m, ms=4.6, mfc=col, mec=INK, mew=.4, zorder=3)
        axB.plot(a_b, yy - off, m, ms=4.6, mfc=col, mec=col, mew=.4, alpha=.5, zorder=3)
    axB.set_yticks(ypos); axB.set_yticklabels(order); axB.set_ylim(-.7, n - .3)   # participant codes as in Fig. 4
    axB.set_xlabel("Advantage (reference $-$ candidate frequency)")
    axB.grid(axis="x", color="#E3E7EC", lw=.8); axB.set_axisbelow(True)
    axB.grid(axis="y", color="#E3E7EC", lw=.6, ls=(0, (1, 2.5)))                  # faint dotted row guides, as in Fig. 4B
    freq_handles = [legend_handle(f, FREQ[f], FREQ_MARKER[f]) for f in ACTIVE]
    ref_handles = [Line2D([], [], color=INK, lw=1.6, label="vs sham"), Line2D([], [], color=INK, lw=1.6, ls=(0, (2.2, 1.4)), alpha=.5, label="vs baseline")]
    axB.legend(handles=freq_handles + ref_handles, loc="lower right", fontsize=7, handletextpad=.4, handlelength=1.8)
    panel_title(axB, "B", "Per-participant advantage", x=-0.08, y=1.025)

    # ---- C: selection-adjusted null for the median advantage over sham
    nulls, observed, p = null["null"], float(null["observed"]), float(null["p"])
    #      the shaded tail (null >= observed) is the selection-adjusted p; one bin edge sits on the observed value so no bar straddles it
    width = (nulls.max() - nulls.min()) / 40
    edges = observed + width * np.arange(np.floor((nulls.min() - observed) / width) - 1, np.ceil((nulls.max() - observed) / width) + 2)
    tail = nulls >= observed - 1e-12; null_med = np.median(nulls)
    c_lo, _, _ = axC.hist(nulls[~tail], bins=edges, color=GREY, alpha=.45, edgecolor="white", lw=.3)
    c_hi, _, _ = axC.hist(nulls[tail], bins=edges, color=GREY, alpha=1, edgecolor="white", lw=.3)
    top = max(c_lo.max(), c_hi.max()); axC.set_ylim(0, top * 1.3)
    axC.axvline(observed, color=INK, lw=1.6); axC.axvline(null_med, color=REFERENCE_LINE, lw=1.1, ls="--")
    axC.text(observed - .003, top * 1.22, "observed", ha="right", va="top", fontsize=8.0, color=INK)
    axC.text(null_med + .003, top * 1.22, "null median", ha="left", va="top", fontsize=8.0, color=REFERENCE_LINE)
    axC.set_xlabel("Median advantage over sham"); axC.set_ylabel("Permutations")
    panel_title(axC, "C", "Selection-adjusted null", x=-0.25)

    name = A.name or "Fig5"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; vs sham closer {int((adv_sham > 0).sum())}/{n} (median {adv_sham.median():.3f}, Wilcoxon p {w:.4f}); "
          f"vs baseline closer {int((adv_base > 0).sum())}/{n} (median {adv_base.median():.3f}); both {int(((adv_sham > 0) & (adv_base > 0)).sum())}; "
          f"null median {np.median(nulls):.3f}, adjusted p {p:.3f} -> {[p_.name for p_ in paths]}")


if __name__ == "__main__":
    main()
