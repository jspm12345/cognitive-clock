"""Fixed-specification age permutation. Development and reporting masks are explicit."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .model import model_params


def age_permutation(data, fit, matrices, spec, reps=1000, seed=20261012, workers=1):
    """Shuffle age among the original eligible CN, refit all five age models each time.

    The first statistic follows the archived test. The second uses the final
    reporting subset on those same predictions. Both hold the 17 predictors fixed.
    """
    train = (data.diagnosis == "CN") & fit.eligible
    report = train & fit.analyzed
    pool = np.flatnonzero(train)
    cols = data.indices(spec["predictors"])
    folds = []
    for i in range(spec["folds"]):
        a = np.flatnonzero(train & (data.fold != i))
        b = np.flatnonzero(train & (data.fold == i))
        x = matrices[i][:, cols]
        folds.append((a, b, x[a], x[b]))

    def score(y, pred, mask):
        yy = y[mask]
        return 1-((pred[mask]-yy)**2).sum()/((yy-yy.mean())**2).sum()

    def single(permuted):
        y = data.age.copy()
        y[pool] = data.age[permuted]
        pred = np.full(len(y), np.nan)
        for a, b, xtrain, xtest in folds:
            params = model_params(spec)
            model = XGBRegressor(**params).fit(xtrain, y[a])
            pred[b] = model.predict(xtest)
        return score(y, pred, train), score(y, pred, report)

    rng = np.random.default_rng(seed)
    permutations = (pool[rng.permutation(len(pool))] for _ in range(reps))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        null = np.array(list(executor.map(single, permutations)))
    summary = []
    for i, (name, mask) in enumerate([("original_eligible", train), ("analyzed", report)]):
        observed = score(data.age, fit.prediction, mask)
        exceed = int((null[:, i] >= observed).sum())
        summary.append(dict(population=name, n=int(mask.sum()), R2=observed, permutations=reps,
                            at_least_as_high=exceed, p=(1+exceed)/(1+reps)))
    return pd.DataFrame(summary), pd.DataFrame(null, columns=["original_eligible", "analyzed"])
