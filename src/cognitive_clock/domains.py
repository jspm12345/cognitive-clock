"""CN prediction summaries, age contributions and observed performance."""

import numpy as np
import pandas as pd

from .data import check
from .model import accuracy
from .statistics import adjust, regression, zscore


def observed_scores(data, spec):
    raw = data.base_matrix(spec)
    before_filter = raw[data.diagnosis == "CN"]
    oriented = np.array([-1 if spec["measures"][key]["higher_is_worse"] else 1
                         for key in data.features])
    sd = np.nanstd(before_filter, axis=0, ddof=1)
    sd[sd == 0] = np.nan
    return (raw-np.nanmean(before_filter, axis=0))/sd*oriented


def sex_groups(people, keep):
    return {"All": keep, "Women": keep & (people["sex"] == 1), "Men": keep & (people["sex"] == 2)}


def performance(data, people, fit, reps=2000):
    groups = sex_groups(people, fit.analyzed & (data.diagnosis == "CN"))
    rows = []
    for i, (label, k) in enumerate(groups.items()):
        if k.sum() < 3:
            continue
        values = accuracy(data.age[k], fit.prediction[k], 202610050+i, reps)
        r2 = values["R2"]
        # This descriptive trend uses the reporting sample, unlike the calibration line.
        slope, intercept = np.polyfit(data.age[k], fit.prediction[k], 1)
        rows.append(dict(subset=label, reported_slope=slope, reported_intercept=intercept,
                         **values, f2=r2/(1-r2) if 0 < r2 < 1 else np.nan))
    return pd.DataFrame(rows)


def age_bands(age):
    for low in range(40, 81, 5):
        yield str(low) if low < 80 else "80+", (age >= low) & ((age < low+5) | (low == 80))


def linear_trend(values, age, keep):
    mask = keep & np.isfinite(values)
    n = int(mask.sum())
    if n < 3:
        return dict(n=n, beta=np.nan, lo=np.nan, hi=np.nan, p=np.nan, f2=np.nan)
    return regression(values[mask], age[mask]/10, np.ones((n, 1)))


def mean_ci(values):
    x = values[np.isfinite(values)]
    m = x.mean() if len(x) else np.nan
    se = np.std(x, ddof=1)/np.sqrt(len(x)) if len(x) > 1 else np.nan
    return dict(n=len(x), mean=m, lo=m-1.96*se, hi=m+1.96*se)


def domain_tables(data, people, fit, spec):
    features, domains = spec["predictors"], spec["domains"]
    check(sorted(sum(domains.values(), [])) == sorted(features), "Domains must partition B01")
    cn = fit.analyzed & (data.diagnosis == "CN")
    x = observed_scores(data, spec)
    scores = {d: x[:, data.indices(m)].mean(axis=1) for d, m in domains.items()}
    clock = np.full(len(cn), np.nan)
    clock[cn] = -zscore(fit.prediction[cn])
    shap = np.abs(fit.contributions)
    check(np.isfinite(shap[cn]).all(), "Missing CN contributions")
    totals = shap.sum(axis=1)
    tables = {key: [] for key in ("feature", "domain", "shap_age", "profile", "slopes")}
    for sex, group in sex_groups(people, cn).items():
        if not group.any():
            continue
        av = shap[group].mean(axis=0)
        for i, key in enumerate(features):
            tables["feature"].append(dict(sex=sex, feature=key, n=group.sum(),
                                          mean_absolute_shap_years=av[i], share_pct=100*av[i]/av.sum()))
        for name, members in domains.items():
            idx = [features.index(k) for k in members]
            value = av[idx].sum()
            tables["domain"].append(dict(sex=sex, domain=name, n=group.sum(),
                                         mean_absolute_shap_years=value, share_pct=100*value/av.sum()))
            for band, window in age_bands(data.age):
                k = group & window & (totals > 0)
                shares = 100*shap[k][:, idx].sum(axis=1)/totals[k]
                tables["shap_age"].append(dict(sex=sex, domain=name, age_band=band, n=k.sum(),
                                               share_pct=shares.mean() if k.any() else np.nan))
        for name, values in {**scores, "Cognitive Clock": clock}.items():
            tables["slopes"].append(dict(sex=sex, domain=name, **linear_trend(values, data.age, group)))
            for band, window in age_bands(data.age):
                tables["profile"].append(dict(sex=sex, domain=name, age_band=band,
                                              **mean_ci(values[group & window])))
    frames = {k: pd.DataFrame(rows) for k, rows in tables.items()}
    slopes = frames["slopes"]
    domain_rows = slopes.domain != "Cognitive Clock"
    slopes["q"] = adjust(slopes.loc[domain_rows].copy(), "sex")["q"]
    return frames
