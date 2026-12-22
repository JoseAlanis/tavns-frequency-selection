"""Vectorised statistics for template distances: rank correlation, correlation and cosine distances along the edge axis,
the template-rebuilding bootstrap, the selection-adjusted test, Benjamini-Hochberg adjustment and the maximum-statistic
permutation family. No file I/O on import."""
import numpy as np
import pandas as pd
from scipy import stats


def rank_correlation(x, y):
    """Spearman correlation along the last axis, including batched inputs."""
    x, y = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    numerator = np.sum(x * y, axis=-1)
    denominator = np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def distances(values, template, metric):
    """Template distances on the last (edge) axis, preserving leading axes."""
    values, template = np.asarray(values, float), np.asarray(template, float)
    if metric == "correlation":
        values = values - values.mean(axis=-1, keepdims=True)
        template = template - template.mean(axis=-1, keepdims=True)
    elif metric != "cosine":
        raise ValueError(metric)
    den = np.linalg.norm(values, axis=-1) * np.linalg.norm(template, axis=-1)
    num = np.sum(values * template, axis=-1)
    return 1 - np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def bootstrap_template(hc, mdd, clinical, metric, rng, nboot):
    """Bootstrap of the severity association that resamples both groups and rebuilds the HC template in every draw.
    Returns the 2.5/97.5 percentiles per clinical column and the number of finite draws."""
    out = []
    for start in range(0, nboot, 500):
        count = min(500, nboot - start)
        h = rng.integers(len(hc), size=(count, len(hc)))
        s = rng.integers(len(mdd), size=(count, len(mdd)))
        template = hc[h].mean(axis=1)
        d = distances(mdd[s], template[:, None, :], metric)
        out.append(np.column_stack([rank_correlation(d, clinical[s, k]) for k in range(clinical.shape[1])]))
    boot = np.concatenate(out)
    return np.nanpercentile(boot, [2.5, 97.5], axis=0), np.isfinite(boot).sum(axis=0)


def selection_test(five, rng, nsim=100000):
    """Selection-adjusted test of the candidate's advantage over sham (vectorised version of fc_core.selection_adjusted_test)."""
    observed = np.median(five[:, 0] - five[:, 1:].min(axis=1))
    extreme = 0
    for start in range(0, nsim, 1000):
        n = min(1000, nsim - start)
        perm = rng.permuted(np.broadcast_to(five, (n, *five.shape)), axis=2)
        null = np.median(perm[:, :, 0] - perm[:, :, 1:].min(axis=2), axis=1)
        extreme += np.count_nonzero(null >= observed)
    return (extreme + 1) / (nsim + 1)


def bh_adjust(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return q


def clinical_family(features, clinical, rng, nperm=10000):
    """Maximum-statistic permutation family: one common permutation of the severity scores across every feature and
    both clinical scales. Missing-feature masks stay fixed and ranks are computed within each mask. Returns the nominal
    and the family-corrected (max-|rho|) p value per feature and scale, plus Benjamini-Hochberg q values.
    """
    if not np.isfinite(clinical).all():
        raise ValueError("The frozen clinical cohort must have both clinical scores")
    groups, skipped = {}, []
    for name, x in features.items():
        x = np.asarray(x, float)
        mask = np.isfinite(x)
        if mask.sum() < 8 or np.ptp(x[mask]) == 0:
            skipped.append(dict(feature=name, n=int(mask.sum()), reason="fewer than 8 observations or constant feature"))
            continue
        groups.setdefault(mask.tobytes(), (mask, []))[1].append((name, x[mask]))
    order = np.array([rng.permutation(len(clinical)) for _ in range(nperm)])
    max_null = np.zeros(nperm)
    rows = []
    for mask, items in groups.values():
        x = stats.rankdata(np.column_stack([v for _, v in items]), axis=0)
        x -= x.mean(axis=0)
        x /= np.linalg.norm(x, axis=0)
        for scale, column in enumerate(("HAMD24", "HAMD17")):
            y = stats.rankdata(clinical[mask, scale]); y -= y.mean()
            norm = np.linalg.norm(y)
            if norm == 0:
                raise ValueError(f"Constant clinical scores in a tested coverage subset: {column}")
            observed = y @ x / norm
            perm_y = stats.rankdata(clinical[order[:, mask], scale], axis=1)
            perm_y -= perm_y.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(perm_y, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("A clinical permutation has no rank variance in a coverage subset")
            null = (perm_y / norms) @ x
            max_null = np.maximum(max_null, np.max(np.abs(null), axis=1))
            for k, (name, _) in enumerate(items):
                rows.append(dict(feature=name, scale=column, n=int(mask.sum()), rho=observed[k],
                                 p=(1 + np.count_nonzero(np.abs(null[:, k]) >= abs(observed[k]) - 1e-12)) / (nperm + 1)))
    for row in rows:
        row["p_maxstat"] = (1 + np.count_nonzero(max_null >= abs(row["rho"]) - 1e-12)) / (nperm + 1)
    result = pd.DataFrame(rows)
    if len(result):
        result["q_bh"] = bh_adjust(result.p)
    return result, pd.DataFrame(skipped)
