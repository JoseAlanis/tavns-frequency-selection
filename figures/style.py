"""House style of the figures.

Figures are generated at production width (17.4 cm) so the font sizes below are the printed sizes.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CM = 1 / 2.54
FIGURE_WIDTH = 17.4 * CM
PANEL_BG, PANEL_EDGE, SERIES_ALPHA = "#FCFDFE", "#8C949D", 0.72
REFERENCE_LINE = "#666666"
# Okabe-Ito
BLUE, VERMILLION, GREEN, PINK, SKY, AMBER, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E0A23C", "#8C8C8C", "#2C3038"
GROUP = {"MDD": BLUE, "HC": GREY}
# stimulation frequencies: blue, teal, orange, purple (all pairs distinguishable under the common colour-vision deficiencies)
FREQ = {"2 Hz": "#648FFF", "10 Hz": "#1B9E77", "25 Hz": "#FE6100", "40 Hz": "#AA3377"}
FREQ_MARKER = {"2 Hz": "o", "10 Hz": "s", "25 Hz": "D", "40 Hz": "^"}
ROOT = Path(__file__).resolve().parents[1]


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 8.5, "axes.linewidth": 0.9,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.edgecolor": PANEL_EDGE, "axes.facecolor": PANEL_BG,
        "axes.labelsize": 9.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "mathtext.default": "it", "pdf.fonttype": 42,
    })


def panel_title(ax, letter, title=None, x=-0.16, y=1.06):
    """Bold panel letter at the top left of the axes and an optional bold centred title on the same baseline."""
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=12.0, fontweight="bold", color=INK)
    if title:
        ax.text(0.5, y, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)


def legend_handle(label, color, marker="o", ls="none", filled=True, lw=1.6):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=lw, ms=5, mfc=color if filled else "white", mec=color, label=label)


def export_figure(fig, directory, base_name, dpi=400, formats=("pdf", "png")):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        path = directory / f"{base_name}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        paths.append(path)
    plt.close(fig)
    return paths
