"""Statistical building blocks shared across endpoints."""

import numpy as np
import pandas as pd
from scipy import stats

from .data import check


def zscore(x, axis=0):
    return (x - np.nanmean(x, axis=axis)) / np.nanstd(x, axis=axis, ddof=1)


def dummies(values):
    return [np.asarray(values == k, float) for k in np.unique(values)[1:]]


def adjust(df, by, p="p", q="q"):
    """Apply BH within the specified families, excluding inestimable contrasts."""
    df[q] = np.nan
    valid = df.loc[np.isfinite(df[p])]
    for _, group in valid.groupby(by, sort=False, dropna=False):
        df.loc[group.index, q] = stats.false_discovery_control(group[p].to_numpy())
    return df


def basis(z):
    u, s, _ = np.linalg.svd(np.asarray(z, float), full_matrices=False)
    rank = (s > s[0]*max(z.shape)*np.finfo(float).eps).sum()
    return u[:, :rank]


def residual(x, q):
    return x - q @ (q.T @ x)


def regression(y, x, z, cluster=None):
    """OLS coefficient for x. z includes an intercept. CR1 if cluster is supplied."""
    n = len(y)
    check(x.shape == (n,) and z.shape[0] == n and np.isfinite(y).all()
          and np.isfinite(x).all() and np.isfinite(z).all(), "Invalid regression inputs")
    q = basis(z)
    df = n-q.shape[1]-1
    rx = residual(x, q)
    ss = rx @ rx
    blank = dict(n=n, beta=np.nan, se=np.nan, lo=np.nan, hi=np.nan, p=np.nan, f2=np.nan, df=df)
    if ss <= 1e-10*max(1., x@x) or df < 1:
        return blank
    beta = (rx @ y) / ss
    err = residual(y, q) - beta*rx
    rss = err @ err
    if rss <= np.finfo(float).eps*max(1., y@y):
        return blank
    se = np.sqrt(rss / (ss*df))
    if cluster is not None:
        groups, idx = np.unique(cluster, return_inverse=True)
        g = len(groups)
        check(g > 1, "Need at least two clusters for cluster-robust inference")
        score = np.bincount(idx, weights=rx*err)
        se = np.linalg.norm(score) / ss * np.sqrt(g/(g-1) * (n-1)/df)
        df = g - 1
    critical = stats.t.ppf(.975, df)
    return dict(n=n, beta=beta, se=se, lo=beta-critical*se, hi=beta+critical*se,
                p=2*stats.t.sf(abs(beta/se), df), f2=beta**2*ss/rss, df=df)


def cliffs_delta(a, b):
    """P(A>B) minus P(A<B), including ties in the denominator."""
    b = np.sort(b)
    return (np.searchsorted(b, a, side="left").sum() +
            np.searchsorted(b, a, side="right").sum())/(len(a)*len(b)) - 1.


def delta_ci(a, b, rng, reps):
    result = dict(n1=len(a), n2=len(b), delta=cliffs_delta(a, b))
    if reps:
        boot = []
        for first in range(0, reps, 100):
            length = min(reps-first, 100)
            xx = a[rng.integers(0, len(a), (length, len(a)))]
            yy = b[rng.integers(0, len(b), (length, len(b)))]
            boot.extend(cliffs_delta(x, y) for x, y in zip(xx, yy))
        result["lo"], result["hi"] = np.quantile(boot, [.025, .975])
    return result
