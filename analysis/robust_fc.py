"""Python implementation of the robust correlation estimator of the NIRS Brain AnalyzIR toolbox (robust_corrcoef).

Finite samples only. The observation weights are global, so an estimate depends on every column passed in.
Returns the correlations only, without p values.
"""
import numpy as np


def _bisquare_slope(x, y):
    den = x @ x
    if den <= 0:
        return np.nan
    b = x @ y / den
    leverage = np.minimum(.9999, x * x / den)
    adjustment = 1 / np.sqrt(1 - leverage)
    tiny = 1e-6 * np.std(y, ddof=1)
    if tiny == 0:
        tiny = 1.
    tolerance = np.sqrt(np.finfo(float).eps)
    for _ in range(50):
        residual = (y - x * b) * adjustment
        scale = max(np.median(np.abs(residual)) / .6745, tiny)
        u = residual / (scale * 4.685)
        w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.)
        den = x @ (w * x)
        if den == 0:
            return np.nan
        new = x @ (w * y) / den
        if abs(new - b) <= tolerance * max(abs(new), abs(b)):
            return new
        b = new
    return b


def robust_corrcoef(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x).all(axis=1)]
    if x.ndim != 2 or len(x) < 10:
        return np.full((x.shape[1], x.shape[1]), np.nan)
    x = x - np.median(x, axis=0)
    scale = 1.4826 * np.median(np.abs(x), axis=0)
    if np.any(scale == 0):
        return np.full((x.shape[1], x.shape[1]), np.nan)
    x = x / scale
    # MATLAB mad(x,0) is MEAN absolute deviation from the mean.
    s = np.mean(np.abs(x - x.mean(axis=0)), axis=0) / .6745
    u = x / s / 4.685
    w = np.where(np.abs(u) < 1, 1 - u * u, 0.).min(axis=1)
    x = x * w[:, None]
    slopes = np.array([[_bisquare_slope(x[:, i], x[:, j])
                         for j in range(x.shape[1])] for i in range(x.shape[1])])
    r = np.sign(slopes + slopes.T) * np.sqrt(np.abs(slopes * slopes.T))
    r[np.abs(r) > 1] = np.fix(r[np.abs(r) > 1])
    return r
