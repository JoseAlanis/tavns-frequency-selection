"""Figure S2: individually calibrated taVNS current per stimulation frequency, analysed sample.

One panel per group: every participant's calibrated current at the four active frequencies (lines connect one participant's
blocks; horizontal bars are the group medians). Prints the statistics quoted in the caption (means +- SD, Mann-Whitney per
frequency, Friedman over frequencies, participants at 5 mA, the highest calibrated current).
    uv run python figures/figS2.py [--out results/figures] [--name FigS2]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from style import CM, FIGURE_WIDTH, GROUP, INK, REFERENCE_LINE, ROOT, apply_style, export_figure, panel_title

FREQS = [2, 10, 25, 40]


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", type=Path, default=ROOT / "results/figures"); ap.add_argument("--name", default="FigS2")
    A = ap.parse_args(); apply_style()
    cohort = pd.read_csv(ROOT / "inputs/cohort.csv"); cohort = cohort[cohort.primary == 1]
    clin = pd.read_csv(ROOT / "results/tables/participants_clinical_scores.csv").set_index("ID").loc[cohort.ID]
    cur = pd.DataFrame({f: clin[f"intensity_{f}Hz_uA"] / 1000.0 for f in FREQS}); cur["group"] = clin.group
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 7.0 * CM), sharey=True)
    fig.subplots_adjust(left=.09, right=.99, top=.86, bottom=.17, wspace=.12)
    rng = np.random.default_rng(3)
    for ax, g, letter in zip(axes, ("MDD", "HC"), "AB"):
        sub = cur[cur.group == g]; col = GROUP[g]; x = np.arange(4)
        jit = rng.uniform(-.09, .09, len(sub))
        for (pid, r), j in zip(sub.iterrows(), jit):
            ax.plot(x + j, r[FREQS].to_numpy(float), color=col, lw=.7, alpha=.35, zorder=1)
            ax.plot(x + j, r[FREQS].to_numpy(float), "o", ms=3.6, mfc=col, mec="white", mew=.6, alpha=.9, zorder=2)
        med = sub[FREQS].median()
        for k, f in enumerate(FREQS):
            ax.plot([k - .22, k + .22], [med[f]] * 2, color=INK, lw=2.0, solid_capstyle="butt", zorder=3)
        ax.axhline(5.0, color=REFERENCE_LINE, lw=.9, ls="--", zorder=0)
        ax.set_xticks(x); ax.set_xticklabels([f"{f} Hz" for f in FREQS]); ax.set_xlim(-.5, 3.5); ax.set_ylim(0, 5.6)
        ax.grid(axis="y", color="#E3E7EC", lw=.8); ax.set_axisbelow(True)
        panel_title(ax, letter, f"{g} (n = {len(sub)})", x=-0.12 if g == "MDD" else -0.06)
    axes[0].set_ylabel("Calibrated current (mA)")   # the dashed line marks 5 mA, the highest calibrated current (explained in the caption)
    fig.text(0.54, 0.02, "Stimulation frequency", ha="center", fontsize=9.5)
    paths = export_figure(fig, A.out, A.name)
    # ---- statistics for the caption
    lines = []
    for f in FREQS:
        m, h = cur.loc[cur.group == "MDD", f], cur.loc[cur.group == "HC", f]
        u, p = stats.mannwhitneyu(m, h, alternative="two-sided")
        lines.append(f"{f} Hz: MDD {m.mean():.2f} +- {m.std(ddof=1):.2f} mA, HC {h.mean():.2f} +- {h.std(ddof=1):.2f}; U = {u:.0f}, p = {p:.3f}; medians {m.median():.2f} / {h.median():.2f}")
    chi2, pf = stats.friedmanchisquare(*[cur[f] for f in FREQS])
    at_max = (cur[FREQS] >= 5.0).sum(axis=1)
    lines.append(f"Friedman over the four frequencies (n = {len(cur)}): chi2 = {chi2:.1f}, p = {pf:.2g}")
    lines.append("participants at 5 mA: " + ", ".join(f"{pid} ({g}) in {n} block(s)" for (pid, g, n) in zip(cur.index[at_max > 0], cur.group[at_max > 0], at_max[at_max > 0])))
    print(f"{A.name} -> {[p.name for p in paths]}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
