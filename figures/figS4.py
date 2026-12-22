"""Figure S4: end-of-session change after mixed-frequency stimulation, HC and MDD.

Minimal layout: concise panel titles, no in-plot annotations; numbers and explanations are in the caption.

    uv run python figures/figS4.py --source primary
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from style import (CM, FIGURE_WIDTH, BLUE, GREY, INK, FREQ, FREQ_MARKER, REFERENCE_LINE, ROOT, apply_style, export_figure, legend_handle, panel_title)

GROUP_COL = {"HC": GREY, "MDD": BLUE}
COND_LABEL = {"RS0": "baseline", "Sham": "sham", "RS1": "final\nrest"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="primary"); ap.add_argument("--results", type=Path, default=ROOT / "results/session_change")
    ap.add_argument("--out", type=Path, default=ROOT / "results/figures"); ap.add_argument("--name", default=None)
    A = ap.parse_args(argv)
    apply_style()
    per = pd.read_csv(A.results / f"session_change_{A.source}.csv"); est = pd.read_csv(A.results / f"estimates_{A.source}.csv")
    cond = pd.read_csv(A.results / f"condition_distances_{A.source}.csv"); cond = cond[cond.analysis == "primary"]
    P = est[est.analysis == "primary"].set_index("quantity")
    rng = np.random.default_rng(4)

    fig = plt.figure(figsize=(FIGURE_WIDTH, 12.2 * CM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1], height_ratios=[1, 1], hspace=.5, wspace=.35, left=.08, right=.98, top=.93, bottom=.1)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])

    # ---- A: paired RS0 -> RS1 per participant, by group
    for g, x0 in (("HC", 0), ("MDD", 2.4)):
        sub = per[per.group == g]
        for r in sub.itertuples():
            axA.plot([x0, x0 + 1], [r.d_RS0, r.d_RS1], color=GROUP_COL[g], lw=.8, alpha=.55)
            axA.plot(x0, r.d_RS0, "o", ms=3.4, mfc="white", mec=GROUP_COL[g], mew=.8); axA.plot(x0 + 1, r.d_RS1, "o", ms=3.4, color=GROUP_COL[g])
        axA.plot([x0 - .18, x0 - .18], [sub.d_RS0.mean()] * 2, color=INK); axA.plot([x0 + 1.18, x0 + 1.18], [sub.d_RS1.mean()] * 2, color=INK)
        axA.plot([x0 - .18, x0 + 1.18], [sub.d_RS0.mean(), sub.d_RS1.mean()], color=INK, lw=1.8, ls="--", zorder=4)
        axA.text(x0 + .5, .97, g, ha="center", va="top", fontsize=8.5, fontweight="bold", color=GROUP_COL[g] if g == "MDD" else "#555555", transform=axA.get_xaxis_transform())
    axA.set_xticks([0, 1, 2.4, 3.4]); axA.set_xticklabels(["baseline", "final\nrest"] * 2, fontsize=7.5); axA.set_xlim(-.6, 4.0)
    axA.set_ylabel("Distance ($1 - r$)"); axA.set_ylim(-.04, max(per.d_RS0.max(), per.d_RS1.max()) * 1.15)
    panel_title(axA, "A", "Baseline and final rest", x=-0.2)

    # ---- B: changes per group with means and CIs, and the contrast
    for g, x0 in (("HC", 0), ("MDD", 1)):
        sub = per[per.group == g]; jitter = rng.uniform(-.16, .16, len(sub))
        axB.plot(x0 + jitter, sub.delta, "o", ms=4, color=GROUP_COL[g], mec="white", mew=.5, alpha=.9)
        r = P.loc[f"mean_change_{g}"]
        axB.errorbar(x0 + .32, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt="D", ms=5, color=INK, ecolor=INK, elinewidth=1.4, capsize=3)
    axB.axhline(0, color=REFERENCE_LINE, lw=1, ls="--"); axB.set_xticks([0, 1]); axB.set_xticklabels(["HC", "MDD"]); axB.set_xlim(-.5, 1.7)
    axB.set_ylabel("$\\Delta$ distance")
    c = P.loc["contrast_MDD_minus_HC"]
    lo = min(per.delta.min(), P.loc["mean_change_HC"].ci_lo, P.loc["mean_change_MDD"].ci_lo); hi = max(per.delta.max(), P.loc["mean_change_HC"].ci_hi, P.loc["mean_change_MDD"].ci_hi)
    axB.set_ylim(lo - .1 * (hi - lo), hi + .1 * (hi - lo))
    panel_title(axB, "B", "Paired change", x=-0.2)

    # ---- C: per-condition distances, both groups (categorical; no trajectory lines)
    conds = ["RS0", "Sham", "2 Hz", "10 Hz", "25 Hz", "40 Hz", "RS1"]
    for k, cname in enumerate(conds):
        for g, dx in (("HC", -.18), ("MDD", .18)):
            v = cond[(cond.condition == cname) & (cond.group == g)].distance.to_numpy()
            axC.plot(k + dx + rng.uniform(-.08, .08, len(v)), v, "o", ms=2.8, color=GROUP_COL[g], alpha=.6, mec="none")
            axC.plot([k + dx - .12, k + dx + .12], [np.median(v)] * 2, color=INK, lw=1.4)
    axC.set_xticks(range(7)); axC.set_xticklabels([COND_LABEL.get(c, c) for c in conds], fontsize=7.2)
    axC.set_ylabel("Distance ($1 - r$)"); axC.set_yscale("log")
    axC.legend(handles=[legend_handle("HC", GREY, "o"), legend_handle("MDD", BLUE, "o")], fontsize=7, loc="lower right", ncol=2, handletextpad=.3, columnspacing=1)
    panel_title(axC, "C", "All conditions", x=-0.2)

    # ---- D: last frequency and trimmed gap (recorded, not tested)
    freqs = ["2 Hz", "10 Hz", "25 Hz", "40 Hz"]
    for g, dx in (("HC", -.18), ("MDD", .18)):
        sub = per[per.group == g]
        counts = [int((sub.last_frequency == f).sum()) for f in freqs]
        axD.bar(np.arange(4) + dx, counts, width=.34, color=[FREQ[f] for f in freqs], edgecolor=INK, lw=.5, alpha=1 if g == "MDD" else .45)
    axD.set_xticks(range(4)); axD.set_xticklabels(freqs); axD.set_ylabel("Number of participants")
    axD.set_ylim(0, per.groupby("group").last_frequency.value_counts().max() + 2)
    axD.legend(handles=[legend_handle("HC", "#B0B7BE", "s"), legend_handle("MDD", INK, "s")], fontsize=7, loc="upper left", ncol=2, handletextpad=.3, borderaxespad=.3)
    g_hc, g_mdd = per.query("group == 'HC'").trimmed_gap_s, per.query("group == 'MDD'").trimmed_gap_s
    panel_title(axD, "D", "Last active frequency", x=-0.2)

    name = A.name or "FigS4"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; contrast {c.estimate:+.3f} [{c.ci_lo:+.3f}, {c.ci_hi:+.3f}]; gap to final rest HC median {g_hc.median():.0f} s "
          f"({g_hc.min():.0f}-{g_hc.max():.0f}), MDD {g_mdd.median():.0f} s ({g_mdd.min():.0f}-{g_mdd.max():.0f}) -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
