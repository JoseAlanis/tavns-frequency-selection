"""Figure S7: baseline DMN FC-pattern geometry (classical MDS of correlation distances) and representative matrices.

    uv run python figures/figS7.py --source primary --scale HAMD17

Layout: A (MDS) fills the left column; B holds the three 4 x 4 matrices and their colour bar in a 2 x 2
sub-grid on the right. House style as Figs. 3–4: Blues for the participant colouring, light grid, 9/10-pt labels.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from style import (CM, FIGURE_WIDTH, INK, REFERENCE_LINE, ROOT, apply_style, export_figure)
from common import NODE_NAMES, SCALE_NAME, base_parser, fc_file, load_tables
sys.path.insert(0, str(ROOT / "analysis"))
from fc_core import edges, hc_template, load_fc, edge_indices


def classical_mds(D, k=2):
    n = len(D); J = np.eye(n) - 1 / n; B = -.5 * J @ (D ** 2) @ J
    w, v = np.linalg.eigh(B); idx = np.argsort(w)[::-1]; w, v = w[idx], v[:, idx]
    X = v[:, :k] * np.sqrt(np.clip(w[:k], 0, None)); explained = w[:k] / w[w > 0].sum()
    return X, explained


def main(argv=None):
    A = base_parser(__doc__).parse_args(argv)
    apply_style()
    hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(fc_file(A.source))
    nodes = [NODE_NAMES.get(str(x), str(x)) for x in nodes[:4]]
    E_hc, E_mdd = edges(hc[..., :4, :4]), edges(mdd[..., :4, :4]); i0 = conds.index("RS0")
    template = hc_template(E_hc, i0); base = E_mdd[:, i0]
    dist, _, _ = load_tables(A.source, A.results); hamd = dist.loc[ids_mdd, A.scale].to_numpy(); d0 = dist.loc[ids_mdd, "RS0"].to_numpy()
    P = np.vstack([base, template]); n = len(P)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = 1 - np.corrcoef(P[i], P[j])[0, 1]
    X, expl = classical_mds(D); X = X - X[-1]                                   # template at the origin
    close, far = int(np.argmin(d0)), int(np.argmax(d0))

    fig = plt.figure(figsize=(FIGURE_WIDTH, 9.6 * CM))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1], wspace=.3, left=.08, right=.98, top=.9, bottom=.12)
    ax = fig.add_subplot(gs[0, 0])

    # ---- A: MDS of the baseline patterns, template at the origin, participants shaded by severity (Blues, as in Fig. 3)
    cmap = colormaps["Blues"]; norm = plt.Normalize(hamd.min(), hamd.max())
    sc = ax.scatter(X[:-1, 0], X[:-1, 1], c=hamd, cmap=cmap, norm=norm, s=52, edgecolor="white", lw=.7, zorder=3)
    ax.plot(0, 0, "D", ms=8, color=INK, zorder=4)
    ax.plot(X[close, 0], X[close, 1], "o", ms=14, mfc="none", mec=INK, mew=1.2, zorder=4); ax.plot(X[far, 0], X[far, 1], "s", ms=14, mfc="none", mec=INK, mew=1.2, zorder=4)
    ax.annotate(f"closest ({ids_mdd[close]})", X[close], (10, 10), textcoords="offset points", fontsize=9, bbox=dict(boxstyle="round,pad=.15", fc="#FCFDFE", ec="none", alpha=.85))
    ax.texts[-1].set_zorder(5)
    ax.annotate(f"farthest ({ids_mdd[far]})", X[far], (10, 8), textcoords="offset points", fontsize=9)
    ax.axhline(0, color=REFERENCE_LINE, lw=1.0, ls="--", zorder=1); ax.axvline(0, color=REFERENCE_LINE, lw=1.0, ls="--", zorder=1)
    span = np.abs(X[:, :2]).max() * 1.25; lim = np.ceil(span / .25) * .25        # symmetric range with air around the data
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ticks = np.arange(-lim, lim + .01, .25); ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.grid(which="major", color="#E3E7EC", lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel(f"MDS dimension 1 ({100 * expl[0]:.1f} %)"); ax.set_ylabel(f"MDS dimension 2 ({100 * expl[1]:.1f} %)")
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=.035, pad=.22, shrink=.55, aspect=28); cb.set_label(f"{SCALE_NAME[A.scale]} score", fontsize=10); cb.ax.tick_params(labelsize=9); cb.outline.set_edgecolor("#8C949D")
    cb.set_ticks(np.arange(np.ceil(hamd.min() / 2) * 2, hamd.max() + .1, 2))   # every 2 points
    ax.tick_params(labelsize=9); ax.xaxis.label.set_fontsize(10); ax.yaxis.label.set_fontsize(10)

    # ---- B: three matrices and their colour bar in a 2 x 2 sub-grid
    gsB = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1], hspace=.75, wspace=.45)
    i, j = edge_indices(4)
    def matrix(vec):
        M = np.full((4, 4), np.nan); M[i, j] = vec; M[j, i] = vec; return M
    mats = [("HC template\n(baseline mean)", template), (f"closest MDD\n{ids_mdd[close]}, $d$ = {d0[close]:.2f}", base[close]),
            (f"farthest MDD\n{ids_mdd[far]}, $d$ = {d0[far]:.2f}", base[far])]
    cells = [gsB[0, 0], gsB[0, 1], gsB[1, 0]]; axes_b = []
    for k, ((title, vec), cell) in enumerate(zip(mats, cells)):
        axm = fig.add_subplot(cell); M = matrix(vec); axes_b.append(axm)
        im = axm.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for a in range(4):
            for b in range(4):
                if a != b:
                    axm.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(M[a, b]) > .55 else INK)
        axm.set_xticks(range(4)); axm.set_yticks(range(4)); axm.set_xticklabels(nodes, rotation=45, ha="right", fontsize=9); axm.set_yticklabels(nodes, fontsize=9)
        axm.set_title(title, fontsize=9, fontweight="normal", pad=5)
        for spine in axm.spines.values():
            spine.set_visible(False)
        axm.tick_params(length=0)
    cax_host = fig.add_subplot(gsB[1, 1]); cax_host.axis("off")
    pos = cax_host.get_position(); cax = fig.add_axes([pos.x0 + .1 * pos.width, pos.y0 + .45 * pos.height, .8 * pos.width, .08 * pos.height])
    cb2 = fig.colorbar(im, cax=cax, orientation="horizontal"); cb2.set_label("robust Pearson $r$", fontsize=10); cb2.ax.tick_params(labelsize=9); cb2.outline.set_edgecolor("#8C949D")
    cb2.set_ticks([-1, 0, 1])

    # panel letters, aligned with the left edge of each block's tick labels
    fig.canvas.draw(); ren = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    def left_edge(a):
        return inv.transform((min([t.get_window_extent(ren).x0 for t in a.get_yticklabels() + [a.yaxis.label] if t.get_text()] + [a.get_window_extent(ren).x0]), 0))[0]
    top_b = inv.transform((0, axes_b[0].title.get_window_extent(ren).y1))[1]
    pa = ax.get_position(); dy = top_b - pa.y1                            # lift A (with its colour bar) to the top of the B block
    ax.set_position([pa.x0, pa.y0 + dy, pa.width, pa.height])
    pc = cb.ax.get_position(); cb.ax.set_position([pc.x0, pc.y0 + dy, pc.width, pc.height])
    fig.canvas.draw(); ren = fig.canvas.get_renderer()
    y_letters = top_b + .012
    fig.text(left_edge(ax), y_letters, "A", fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(left_edge(axes_b[0]), y_letters, "B", fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")   # both letters on one line

    name = A.name or "FigS7"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; MDS variance {100*expl[0]:.1f} % / {100*expl[1]:.1f} %; closest {ids_mdd[close]}, farthest {ids_mdd[far]} -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
