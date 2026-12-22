"""Shared loading for the figures: where the outputs of a configuration live, node and condition labels, argument parser."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from style import ROOT

RESULTS = ROOT / "results/analysis"
# display names of the nodes (the alternative pipeline labels the lateral temporal node MTL and the posterior node Prec)
NODE_NAMES = {"Prec": "Precuneus", "MTL": "LTC", "mPFC": "mPFC", "IPL": "IPL", "LTC": "LTC", "dPPC": "dPPC"}
CONDITION_NAMES = {"RS0": "baseline", "RS1": "post-stim. rest", "Sham": "sham"}
ACTIVE = ["2 Hz", "10 Hz", "25 Hz", "40 Hz"]
SCALE_NAME = {"HAMD17": "HAMD-17", "HAMD24": "HAMD-24"}


def results_dir(config):
    return RESULTS


def fc_file(config):
    if config == "alternative_pipeline":
        return ROOT / "results/alternative_pipeline/FC.mat"
    return ROOT / "results/pipeline" / config / "FC.mat"


def base_parser(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--source", default="primary", help="configuration name: primary, hbr, ...")
    ap.add_argument("--scale", choices=["HAMD17", "HAMD24"], default="HAMD17")
    ap.add_argument("--results", type=Path, default=None, help="folder with fc_*_<source>.csv (default results/analysis)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/figures")
    ap.add_argument("--name", default=None, help="output base name (default Fig<N>)")
    return ap


def load_tables(config, results=None):
    d = results or results_dir(config)
    dist = pd.read_csv(d / f"fc_distances_{config}.csv").set_index("ID")
    fig3 = pd.read_csv(d / f"fc_fig3_{config}.csv")
    cand = pd.read_csv(d / f"fc_candidates_{config}.csv").set_index("ID")
    return dist, fig3, cand


def edge_label(label):
    a, b = label.split("-")
    return f"{NODE_NAMES.get(a, a)}–{NODE_NAMES.get(b, b)}"


def ols_band(x, y, grid):
    """Descriptive least-squares line with a 95% confidence band for the mean."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    X = np.column_stack([np.ones(n), x]); beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta; s2 = resid @ resid / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X); G = np.column_stack([np.ones_like(grid), grid])
    se = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    from scipy import stats
    t = stats.t.ppf(.975, n - 2)
    fit = G @ beta
    return fit, fit - t * se, fit + t * se
