"""Figure S3: forward-model sensitivity of the montage on the ICBM152 cortex and the DMN node assignment.

Composes the off-screen pyvista renders written by forward_model/figS3_renders.py (results/forward_model/renders/
FigS3_<panel>_<view>.png, FigS3_meta.json) into the house-style figure: row A summed sensitivity (log10 relative), row B
node assignment, views as in Figure 1B (left lateral, dorsal, right lateral), with a colour bar and a node legend.
Run:  uv run python figures/figS3.py [--out results/figures] [--name FigS3]
"""
import argparse, json
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import Patch
from style import FIGURE_WIDTH, ROOT, apply_style, export_figure, panel_title

RENDERS = ROOT / "results/forward_model/renders"; VIEWS = [("left", "Left"), ("top", "Dorsal"), ("right", "Right")]

def crop(img, pad=10):
    mask = (img[..., :3] < 0.985).any(-1); ys, xs = np.where(mask)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return img[y0:y1, x0:x1]

def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", type=Path, default=ROOT / "results/figures"); ap.add_argument("--name", default="FigS3")
    A = ap.parse_args(); apply_style(); meta = json.loads((RENDERS / "FigS3_meta.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, FIGURE_WIDTH * 0.72))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.13, wspace=0.03, hspace=0.62)
    for r, panel in enumerate(("sens", "nodes")):
        for c, (view, label) in enumerate(VIEWS):
            ax = axes[r, c]; ax.imshow(crop(plt.imread(RENDERS / f"FigS3_{panel}_{view}.png"))); ax.set_axis_off()
            if r == 1: ax.set_title(label, y=-0.13, fontsize=8.5)
    yA, yB = axes[0, 0].get_position().y1, axes[1, 0].get_position().y1
    for letter, title, y in (("A", "Summed sensitivity of the 89 long channels", yA + 0.015), ("B", "DMN node assignment of the primary analysis", yB + 0.015)):
        fig.text(0.015, y, letter, fontsize=12, fontweight="bold", va="bottom", ha="left")
        fig.text(0.5, y, title, fontsize=9.5, fontweight="bold", va="bottom", ha="center")
    gap_bottom = yB + 0.015 + 0.035
    cax = fig.add_axes([0.32, gap_bottom + 0.035, 0.36, 0.013])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=mpl.colormaps["viridis"], norm=mpl.colors.Normalize(meta["log_floor"], 0), orientation="horizontal")
    cb.set_ticks([-3, -2, -1, 0]); cb.set_ticklabels(["0.1 %", "1 %", "10 %", "100 %"]); cb.ax.tick_params(labelsize=7.5, pad=1.5)
    cax.xaxis.set_label_position("top"); cb.set_label("Sensitivity, percent of the maximum (log scale)", fontsize=8, labelpad=3)
    handles = [Patch(facecolor=col, edgecolor="none", label=f"{n} ({meta['n_assigned'][n]} channels)") for n, col in meta["node_colors"].items()]
    handles.append(Patch(facecolor="#d9d9d9", edgecolor="none", label=f"below {int(meta['node_frac']*100)} % of the maximum in A"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.4)
    paths = export_figure(fig, A.out, A.name)
    print(f"{A.name}: long channels {meta['n_long']}, assigned {meta['n_assigned']}, share above floor {meta['share_above_floor']:.2f} -> {[p.name for p in paths]}")

if __name__ == "__main__":
    main()
