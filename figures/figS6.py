"""Figure S6: within-network FC-pattern distances of the networks the montage covers, association with HAMD-17.
Rows: the primary four-node DMN measure and the region-level patterns of the default, control, dorsal attention and
somatomotor networks (results/within_network/within_network_summary.csv, analysis/within_network_patterns.py), with
template-rebuilding bootstrap intervals.

    uv run python figures/figS6.py
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

from style import CM, FIGURE_WIDTH, BLUE, INK, REFERENCE_LINE, ROOT, apply_style, export_figure

REGION = {"PFCd": "dorsal PFC", "PFCm": "medial PFC", "IPL": "IPL", "Temp": "temporal", "PFCld": "dorsolateral PFC", "PFClv": "ventrolateral PFC", "PFCl": "lateral PFC",
          "SPL": "superior parietal", "PostC": "postcentral", "TempOcc": "temporo-occipital", "Cent": "central", "Aud": "auditory", "10": "lateral", "mPFC": "mPFC", "dPPC": "dPPC", "LTC": "LTC"}
LABEL = {"DMN_primary": "DMN (primary)", "Default": "Default", "Cont": "Control", "DorsAttn": "Dorsal attention", "SomMot": "Somatomotor"}
# short row labels; the regions, channel counts and n of each pattern are printed and listed in the caption


def main():
    apply_style()
    S = pd.read_csv(ROOT / "results/within_network/within_network_summary.csv")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 6.6 * CM)); fig.subplots_adjust(left=.2, right=.97, top=.95, bottom=.2)
    labels = []
    for y, r in enumerate(S.itertuples()):
        col = INK if r.network == "DMN_primary" else BLUE
        ax.errorbar(r.rho_hamd17, y, xerr=[[r.rho_hamd17 - r.ci_rebuild_lo], [r.ci_rebuild_hi - r.rho_hamd17]], fmt="D", ms=5.2, color=col, ecolor=col, elinewidth=1.4, capsize=0, zorder=3)
        regions = ", ".join(REGION.get(n.split(" (")[0], n.split(" (")[0]) + " (" + n.split(" (")[1] for n in r.nodes.split("; "))
        labels.append(LABEL[r.network]); print(f"  {LABEL[r.network]}: {regions}; n = {r.n_mdd}")
    ax.axvline(0, color=REFERENCE_LINE, lw=1, ls="--", zorder=1); ax.set_yticks(range(len(S))); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(-1, 1); ax.set_xlabel("Spearman $\\rho$ with HAMD-17")
    ax.grid(axis="x", color="#E3E7EC", lw=.8); ax.set_axisbelow(True)
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "FigS6"
    print(name, export_figure(fig, ROOT / "results/figures", name))


if __name__ == "__main__":
    main()
