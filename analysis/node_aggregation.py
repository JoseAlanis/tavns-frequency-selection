"""Four DMN nodes from the forward-model channel weights, and weighted node time courses from channel data.

The node definition mirrors the MATLAB pipeline: a channel's weight for a node is the sum of its parcel weights over the
node's Schaefer parcels; every long channel is assigned exclusively to the node with its largest weight, and dropped when
that weight is below 1 %. Node time courses are weighted averages of the retained channels with the weights renormalised
over those channels; a node needs at least two retained channels.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "inputs/channel_parcel_weights.csv"
CONDITIONS = ["RS0", "Sham", "2 Hz", "10 Hz", "25 Hz", "40 Hz", "RS1"]
FOUR = {"mPFC": r"^Default[ABC]_PFCm", "IPL": r"^Default[ABC]_IPL",
        "dPPC": r"^DorsAttnA_SPL|^ContC_pCun", "LTC": r"^Default[ABC]_Temp"}
WEIGHT_FLOOR, NODE_MIN_CHANNELS = .01, 2


def four_node_definition(weights, pairs):
    """Exclusive channel-to-node weights (97 x 4) for the probe's channel order (pairs: source, detector per channel)."""
    channels = [f"S{s}D{d}" for s, d in pairs]
    long = np.asarray(pairs)[:, 1] <= 30                                  # detectors 31-38 are the eight short-channel bundles
    table = pd.DataFrame({k: weights.loc[weights.parcel.str.contains(pattern)].groupby("channel").weight.sum()
                          for k, pattern in FOUR.items()}).fillna(0)
    w = table.reindex(channels, fill_value=0).fillna(0).to_numpy(float)
    winner = w.argmax(axis=1)
    w *= np.arange(w.shape[1])[None, :] == winner[:, None]
    w[(w < WEIGHT_FLOOR) | ~long[:, None]] = 0
    return dict(labels=list(FOUR), weights=w, minimum=NODE_MIN_CHANNELS)


def aggregate(x, definition):
    """Weighted node averages of the channel data x (samples x channels); nodes with too few retained channels are NaN.
    Returns (time courses, retained channel count per node)."""
    good = np.isfinite(x).all(axis=0)
    w = definition["weights"] * good[:, None]
    counts = (w > 0).sum(axis=0)
    den = w.sum(axis=0)
    ts = np.nan_to_num(x) @ np.divide(w, den, out=np.zeros_like(w), where=den > 0)
    ts[:, counts < definition["minimum"]] = np.nan
    return ts, counts


def filter_channels(x, fs, band):
    """Zero-phase third-order Butterworth band-pass of every finite channel; None leaves the data unchanged."""
    x = np.asarray(x, float).copy()
    if band is not None:
        b, a = signal.butter(3, band, btype="bandpass", fs=fs)
        good = np.isfinite(x).all(axis=0)
        x[:, good] = signal.filtfilt(b, a, x[:, good], axis=0, padlen=3 * (max(len(a), len(b)) - 1))
    return x
