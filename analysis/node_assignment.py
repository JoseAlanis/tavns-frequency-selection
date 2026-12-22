"""Write the channel-to-node assignment of the four DMN nodes (inputs/node_assignment.csv) from the forward-model weights.

One row per assigned long channel: channel, node, weight (the exclusive weight before renormalisation). The same rule is
applied inside the MATLAB pipeline; this table is used by the figure scripts and the within-network analysis.
    uv run python analysis/node_assignment.py [--weights inputs/channel_parcel_weights.csv] [--out inputs/node_assignment.csv]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
from node_aggregation import ROOT, WEIGHTS, four_node_definition


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=WEIGHTS); ap.add_argument("--out", type=Path, default=ROOT / "inputs/node_assignment.csv")
    ap.add_argument("--probe", type=Path, default=None, help="participant export (.mat) that carries the probe's channel order; default: the 97 channels in weight-file order")
    A = ap.parse_args()
    weights = pd.read_csv(A.weights)
    if A.probe:
        pairs = np.asarray(sio.loadmat(A.probe, simplify_cells=True)["pairs97"], int)
    else:
        chan = weights.channel.drop_duplicates().tolist()
        pairs = np.array([[int(c[1:].split("D")[0]), int(c.split("D")[1])] for c in chan])
    d = four_node_definition(weights, pairs)
    rows = [dict(channel=f"S{s}D{t}", node=d["labels"][k], weight=d["weights"][i, k])
            for i, (s, t) in enumerate(pairs) for k in range(len(d["labels"])) if d["weights"][i, k] > 0]
    out = pd.DataFrame(rows).sort_values(["node", "channel"], key=lambda c: c.map({n: i for i, n in enumerate(d["labels"])}) if c.name == "node" else c)
    out.to_csv(A.out, index=False)
    print(out.groupby("node", sort=False).size().to_dict(), "->", A.out)


if __name__ == "__main__":
    main()
