"""Figure 6 and Supplementary Table 10. Separate and joint outcome models."""

import numpy as np
import pandas as pd
from scipy import stats

from .associations import covariates
from .data import check, load_config
from .statistics import adjust, basis, residual

SCORES = ("CAG", "MMSE", "battery")


def variance_models(y, x, z, joint=True):
    """Added fractions are scaled by total outcome SS, not residual SS."""
    q = basis(z)
    ry, rx = residual(y, q), residual(x, q)
    total = ((y-y.mean())**2).sum()
    df = len(y)-q.shape[1]-2
    check(total > 0 and df > 0 and np.linalg.matrix_rank(rx) == x.shape[1],
          "Insufficient variation to compare cognitive predictors")
    sxx = (rx**2).sum(axis=0)
    xy = ry@rx
    scales = x.std(axis=0, ddof=1)/y.std(ddof=1)
    beta, ss = xy/sxx*scales, xy**2/sxx
    separate = dict(n=len(y))
    for i, name in enumerate(SCORES):
        separate["beta_"+name] = beta[i]
        separate["R2_"+name] = ss[i]/total
    pairs = []
    if joint:
        for j in (1, 2):
            design = rx[:, [0, j]]
            w = np.linalg.lstsq(design, ry, rcond=None)[0]
            ss_both = ry @ (design @ w)
            mse = (ry@ry - ss_both)/df
            check(mse > 0, "Degenerate joint model")
            inc_cag, inc_other = max(ss_both-ss[j], 0.), max(ss_both-ss[0], 0.)
            pairs.append(dict(comparator=SCORES[j], n=len(y), df=df, R2_joint=ss_both/total,
                              inc_CAG=inc_cag/total, inc_other=inc_other/total,
                              b_CAG=w[0]*scales[0], b_other=w[1]*scales[j],
                              p_CAG=stats.f.sf(inc_cag/mse, 1, df),
                              p_other=stats.f.sf(inc_other/mse, 1, df)))
    return separate, pairs


def classify(table):
    """Codes refer to the two partial F tests, not a direct test of a slope difference."""
    for name in ("CAG", "other"):
        adjust(table, ["diagnosis", "comparator", "family"], "p_"+name, "q_"+name)
        positive = table["b_"+name] > 0
        table["fdr_"+name] = positive & (table["q_"+name] < .05)
        table["nom_"+name] = positive & (table["p_"+name] < .05)
    dark = table.fdr_CAG & ~table.fdr_other
    light = ~table.fdr_CAG & table.nom_CAG & ~table.nom_other
    table["code"] = np.select([dark, light], [2, 1], 0)
    return table


def compare(data, people, fit, cognition, outcomes):
    plan = load_config("figure6")
    epi = [m["key"] for m in plan if m["family"] in
           ("First generation", "Second generation", "Organ clocks", "Systems")]
    check(len(epi) == 23, "Unexpected epigenetic panel")
    epi_all = np.isfinite(np.column_stack([outcomes[k] for k in epi])).all(axis=1)
    scores = np.column_stack([cognition[k] for k in SCORES])
    eligible = (fit.analyzed & np.isfinite(people["education"]) & np.isfinite(people["sex"])
                & np.isfinite(scores).all(axis=1) & np.isfinite(cognition["selected"]))
    results, comparisons = [], []
    for group in ["AD", "FTD"]:
        for m in plan:
            key = m["key"]
            y = outcomes[key]
            k = eligible & (data.diagnosis == group) & np.isfinite(y)
            if key in epi:
                k &= epi_all
            z = covariates(data, people, k, ("education", "site"))
            separate, pairs = variance_models(y[k], scores[k], z, joint=key != "BBAG")
            results.append(dict(diagnosis=group, **m, **separate))
            comparisons.extend(dict(diagnosis=group, key=key, family=m["family"], **p) for p in pairs)
    return pd.DataFrame(results), classify(pd.DataFrame(comparisons))
