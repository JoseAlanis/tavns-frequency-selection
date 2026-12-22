"""Connectivity statistics shared by the analysis scripts: FC file loading, edge extraction, the HC template,
correlation and cosine distances, the permutation/bootstrap association test, candidate-frequency selection and the
selection-adjusted test."""
from pathlib import Path

import h5py
import numpy as np
from scipy import io, stats


def load_fc(path):
    """Read an FC file (MATLAB v7 or v7.3) as subject x condition x node x node arrays per group."""
    path = Path(path)
    try:
        m = io.loadmat(path, squeeze_me=True)
        strings = lambda key: [str(x) for x in np.atleast_1d(m[key])]
        ids = [strings(f"Desired_subjects_{g}") for g in ("HC", "MDD")]
        conditions = strings("condition_names")
        nodes = strings("network_labels" if "network_labels" in m else "node_labels")
        arrays = [np.asarray(m[f"FC_{g}_all"], float).reshape(
            len(i), len(conditions), len(nodes), len(nodes))
            for g, i in zip(("HC", "MDD"), ids)]
        created = str(m.get("created_on", "?"))
    except NotImplementedError:
        with h5py.File(path, "r") as f:
            strings = lambda key: ["".join(chr(int(c)) for c in np.asarray(f[r]).ravel())
                                   for r in np.asarray(f[key]).ravel()]
            ids = [strings(f"Desired_subjects_{g}") for g in ("HC", "MDD")]
            conditions, nodes = strings("condition_names"), strings("network_labels")
            arrays = [np.asarray(f[f"FC_{g}_all"], float) for g in ("HC", "MDD")]
            created = ("".join(chr(int(c)) for c in np.asarray(f["processing_info/created_on"]).ravel())
                       if "processing_info" in f else "?")
    for a, i in zip(arrays, ids):
        if a.shape != (len(i), len(conditions), len(nodes), len(nodes)):
            raise ValueError(f"FC shape does not match metadata in {path}")
        if len(i) != len(set(i)):
            raise ValueError(f"Duplicate participant IDs in {path}")
    if len(set(conditions)) != len(conditions) or len(set(nodes)) != len(nodes):
        raise ValueError(f"Duplicate conditions or nodes in {path}")
    return *arrays, *ids, conditions, nodes, created


def edge_indices(n_nodes):
    """Upper triangle in MATLAB's column-major order."""
    i, j = np.triu_indices(n_nodes, 1)
    order = np.lexsort((i, j))
    return i[order], j[order]


def edges(fc, n_nodes=None):
    n_nodes = fc.shape[-1] if n_nodes is None else n_nodes
    i, j = edge_indices(n_nodes)
    return np.asarray(fc)[..., i, j]


def hc_template(hc_edges, baseline=0):
    values = np.asarray(hc_edges)
    values = values[:, baseline] if values.ndim == 3 else values
    if not np.isfinite(values).all():
        raise ValueError("HC template requires finite edges and an explicit common edge set")
    return values.mean(axis=0)


def cdist(v, template, metric="correlation"):
    v, template = np.asarray(v, float), np.asarray(template, float)
    if not (np.isfinite(v).all() and np.isfinite(template).all()):
        return np.nan
    if metric == "correlation":
        if np.std(v) == 0 or np.std(template) == 0:
            return np.nan
        return 1 - np.corrcoef(v, template)[0, 1]
    if metric == "cosine":
        den = np.linalg.norm(v) * np.linalg.norm(template)
        return 1 - v @ template / den if den else np.nan
    raise ValueError(f"Unknown distance metric: {metric}")


def spearman_perm(x, y, rng, nperm=10000, nboot=10000):
    """Spearman rho with a two-sided permutation p and a participant-bootstrap 95% interval (template held fixed).

    The permutation draws come first and the bootstrap draws second from the same generator, so results are
    reproducible for a given seed. Intervals that resample the template as well are in pattern_statistics.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Supply explicitly selected finite participants")
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(nperm)])
    p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (nperm + 1)
    boot = np.array([stats.spearmanr(x[i], y[i]).statistic
                     for i in (rng.integers(0, len(x), len(x)) for _ in range(nboot))])
    return rho, p, np.nanpercentile(boot, [2.5, 97.5])


def candidate_frequency(distances, conditions):
    active = [conditions.index(c) for c in ("2 Hz", "10 Hz", "25 Hz", "40 Hz")]
    sham = conditions.index("Sham")
    five = np.asarray(distances)[:, [sham] + active]
    if not np.isfinite(five).all():
        raise ValueError("Frequency selection requires all five finite condition distances")
    best = five[:, 1:].argmin(axis=1)
    selected = five[np.arange(len(five)), best + 1]
    return dict(candidate=[conditions[active[b]] for b in best], best=best,
                selected=selected, advantage=five[:, 0] - selected,
                margin=np.diff(np.sort(five[:, 1:], axis=1)[:, :2], axis=1)[:, 0], five=five)


def selection_adjusted_test(five, rng, nsim=100000, return_null=False):
    """Selection-adjusted test of the candidate's advantage over the sham block.

    The five condition values (sham + four active) are permuted within each participant, the minimum of the four
    permuted active values is re-selected and the median advantage over the permuted sham recomputed, so that the
    null distribution contains the best-of-four selection effect. Returns the one-sided p value (advantage at least as
    large as observed); with return_null=True a (p, observed, null) tuple.
    """
    five = np.asarray(five, float)
    if five.ndim != 2 or five.shape[1] != 5 or not np.isfinite(five).all():
        raise ValueError("Expected finite subject x (sham + four active) distances")
    observed = np.median(five[:, 0] - five[:, 1:].min(axis=1))
    null = np.empty(nsim)
    for k in range(nsim):
        perm = rng.permuted(five, axis=1)
        null[k] = np.median(perm[:, 0] - perm[:, 1:].min(axis=1))
    p = (np.sum(null >= observed) + 1) / (nsim + 1)
    return (p, observed, null) if return_null else p
