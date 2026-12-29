"""Supplementary Table 13. Refit the biobehavioral age comparator."""

import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

from .associations import covariates
from .clinical import GROUPS
from .data import check, read_linked
from .model import accuracy
from .statistics import adjust, cliffs_delta, regression

COLUMNS = ["sex", "education", "reversed_FAQ", "MMSE", "diabetes", "hypertension",
           "heart", "vision", "hearing"]
DROP = {"original": [], "without_MMSE": [3], "without_FAQ": [2],
        "without_both": [2, 3], "without_both_or_education": [1, 2, 3]}
PARAMS = dict(learning_rate=0.018947730502523276, max_depth=3, max_features="log2",
              min_samples_leaf=12, min_samples_split=92, n_estimators=500,
              subsample=0.7402587830832261, random_state=42)


def predict(x, age, train, test):
    scaler = MinMaxScaler((.05, .95)).fit(x[train])
    estimator = GradientBoostingRegressor(**PARAMS).fit(scaler.transform(x[train]), age[train])
    return estimator.predict(scaler.transform(x[test]))


def refit(matrix, age, dx):
    cn = np.flatnonzero(dx == "CN")
    pat = np.flatnonzero(dx != "CN")
    pred = np.full(len(age), np.nan)
    for tr, test in KFold(5, shuffle=True, random_state=42).split(cn):
        pred[cn[test]] = predict(matrix, age, cn[tr], cn[test])
    pred[pat] = predict(matrix, age, cn, pat)
    slope, intercept, *_ = linregress(age[cn], pred[cn]-age[cn])
    gap = pred-age-(slope*age+intercept)
    info = accuracy(age[cn], pred[cn], reps=0)
    for group in ("AD", "FTD"):
        info["delta_"+group] = cliffs_delta(gap[dx == group], gap[cn])
    return gap, info


def variants(directory, data, people, fit, targets):
    raw = read_linked(directory, "bbag")
    x, age, dx, link = raw["raw"], raw["age"], raw["dx"], raw["link"]
    check(x.shape == (len(age), len(COLUMNS)) and np.isfinite(x).all(), "Invalid BBAG input")
    x[:, 2] = 35-x[:, 2]
    ok = (link >= 0) & (data.diagnosis[link] == dx) & np.isclose(data.age[link], age, rtol=0, atol=1e-8)
    check(len(np.unique(link[ok])) == ok.sum(), "Ambiguous BBAG linkage")
    records = []
    for name, drop in DROP.items():
        gap, metrics = refit(np.delete(x, drop, axis=1), age, dx)
        paired = np.full(len(data.age), np.nan)
        paired[link[ok]] = gap[ok]
        if not drop:
            original = paired.copy()
        for j, m in enumerate(targets.metadata):
            if m["block"] != "BBAG":
                continue
            values = targets.predictor[:, j]
            available = np.isfinite(values)
            check(np.allclose(original[available], values[available], atol=1e-6),
                  "BBAG baseline differs from paired values")
            use = available & fit.analyzed & np.isfinite(people["sex"])
            mean, sd = targets.scales[j]
            if drop:
                mean = paired[available].mean()
                sd *= paired[available].std(ddof=1)/original[available].std(ddof=1)
            model = regression(fit.gap[use], (paired[use]-mean)/sd, covariates(data, people, use))
            records.append(dict(version=name, dx=m["dx"], **model, R2=metrics["R2"],
                                MAE=metrics["MAE"], delta_AD=metrics["delta_AD"],
                                delta_FTD=metrics["delta_FTD"]))
    return adjust(pd.DataFrame(records), "version")
