"""Figure S5: Figure 4 for the healthy controls.

Each control is assessed against the mean baseline pattern of the other controls (the leave-one-out references of the
end-of-session analysis, results/session_change/condition_distances_<config>.csv, analysis == "primary"); the
"candidate" is the active frequency with the smallest distance, as in the MDD selection.

    uv run python figures/figS5.py --source primary
"""
from pathlib import Path
import pandas as pd

from style import apply_style, export_figure
from common import ACTIVE, base_parser
from fig4 import draw

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    A = base_parser(__doc__).parse_args(argv)
    apply_style()
    c = pd.read_csv(ROOT / f"results/session_change/condition_distances_{A.source}.csv")
    c = c[(c.analysis == "primary") & (c.group == "HC")]
    w = c.pivot_table(index="ID", columns="condition", values="distance")
    order = w["RS0"].sort_values().index.tolist()
    D = w.loc[order, ["RS0"] + ACTIVE].to_numpy(); sham = w.loc[order, "Sham"].to_numpy()
    cands = w.loc[order, ACTIVE].idxmin(axis=1).tolist()
    fig, counts = draw(order, D, sham, cands, group="HC", reference="HC reference",
                       title_a="DMN functional connectivity distance by condition in the healthy controls")
    name = A.name or "FigS5"
    paths = export_figure(fig, A.out, name)
    print(f"{name}: source {A.source}; HC candidates " + ", ".join(f"{f} {k}/{len(order)}" for f, k in zip(ACTIVE, counts)) + f" -> {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
