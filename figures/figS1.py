"""Figure S1: fNIRS data quality in the baseline block of every recorded participant, with the exclusions marked.

Good long and short channels under the quality rule (SCI >= 0.7, PSP >= 0.1, >= 60 % good windows) from the per-block
quality table of the all-participant run (results/pipeline/all_recorded/blocks_qc.csv, written by the pipeline for every
eligible recorded participant), joined to the primary cohort. Participants in the cohort file with primary = 0 passed the
rule only when the short-channel requirement was waived; all other missing participants failed the coverage criteria.
    uv run python figures/figS1.py [--qc results/pipeline/all_recorded/blocks_qc.csv]
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import (CM, FIGURE_WIDTH, BLUE, AMBER, GREY, INK, VERMILLION, REFERENCE_LINE, ROOT, apply_style, export_figure, legend_handle, panel_title)
from matplotlib.lines import Line2D
from common import base_parser


def quality_table(qc_file):
    q = pd.read_csv(qc_file)
    q = q[q.condition == "RS0"][["ID", "group", "good_long", "good_short"]]
    cohort = pd.read_csv(ROOT / "inputs/cohort.csv")
    q["analysed"] = q.ID.isin(cohort.ID[cohort.primary == 1])
    waived = set(cohort.ID[cohort.primary == 0])
    q["reason"] = np.where(q.analysed, "", np.where(q.ID.isin(waived), "no usable short channel", "QC criteria not met"))
    return q


def main(argv=None):
    ap = base_parser(__doc__); ap.add_argument("--qc", type=Path, default=ROOT / "results/pipeline/all_recorded/blocks_qc.csv"); A = ap.parse_args(argv)
    apply_style()
    table = quality_table(A.qc)
    fig, axes = plt.subplots(2, 1, figsize=(FIGURE_WIDTH, 10.5 * CM), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=10 / 72, hspace=.14)
    for ax, (g, letter, title) in zip(axes, (("MDD", "A", "MDD participants"), ("HC", "B", "Healthy controls"))):
        t = table[table.group == g].sort_values("ID").reset_index(drop=True); x = np.arange(len(t))
        ax.bar(x - .2, t.good_long, width=.4, color=BLUE, edgecolor=INK, lw=.4, label="good long-separation channels")
        ax.bar(x + .2, t.good_short * 10, width=.4, color=AMBER, edgecolor=INK, lw=.4, label="good short-separation channels (x10)")
        ax.axhline(89, color=REFERENCE_LINE, lw=1, ls="--")
        ax.axhline(63, color=BLUE, lw=.8, ls=":")
        ax.text(-.4, 90.5, "89 long channels", ha="left", va="bottom", fontsize=6.8, color="#444444")
        ax.set_xticks(x); ax.set_xticklabels(t.ID, rotation=90, fontsize=7)
        for xi, row in zip(x, t.itertuples()):
            if not row.analysed:
                ax.get_xticklabels()[xi].set_color(VERMILLION); ax.get_xticklabels()[xi].set_fontweight("bold")
                ax.text(xi, max(row.good_long, row.good_short * 10) + 3, "excl.", ha="center", va="bottom", fontsize=6.5, color=VERMILLION, rotation=90)
        ax.set_ylim(0, 104); ax.set_ylabel("Good channels"); ax.set_xlim(-.7, len(t) - .3)
        panel_title(ax, letter, title + " (baseline block)", x=-0.045, y=1.03)
    fig.legend(handles=[legend_handle("good long-separation channels", BLUE, "s"), legend_handle("good short-separation channels (count x 10; 8 = all)", AMBER, "s"),
                        legend_handle("excluded from the analyzed sample", VERMILLION, "s", filled=False)]
               + [Line2D([], [], color=BLUE, ls=":", lw=1, label="block rule: >= 63 good long channels (70 %)")],
               loc="outside lower center", ncol=2, fontsize=8, handlelength=1.8, columnspacing=1.6)
    name = A.name or "FigS1"
    excl = table[~table.analysed]
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; {len(table)} participants shown, excluded {excl.ID.tolist()} -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
