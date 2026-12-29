"""The fixed ReDLat Cognitive Clock and its age-bias correction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import DMatrix, XGBRegressor

from .data import check


@dataclass
class ClockFit:
    prediction: np.ndarray
    eligible: np.ndarray
    analyzed: np.ndarray
    gap: np.ndarray
    contributions: np.ndarray
    n_info: np.ndarray
    slope: float
    intercept: float


def model_params(spec):
    params = spec["xgboost"].copy()
    params["monotone_constraints"] = tuple(spec["monotone"])
    if spec["weights"] is not None:
        params["feature_weights"] = np.asarray(spec["weights"], dtype=float)
    return params


def fit_clock(data, spec, matrices, *, shap=True, train_pool=None, score_heldout=False):
    """OOF CN predictions and a separate full-CN fit for eligible patients.

    train_pool optionally removes controls from model fitting and calibration,
    while retaining predictions for all eligible patients. It does not refit
    the imputers. With score_heldout=True the final model predicts eligible
    held-out controls as well as patients. Calibration uses training CN only.
    """
    xcol = data.indices(spec["predictors"])
    check(len(matrices) == spec["folds"] + 1, "Need an imputation for each fold and one final fit")
    info = data.task_count(spec)
    eligible = info >= spec["min_tasks"]
    ref = eligible & (data.diagnosis == "CN")
    if train_pool is not None:
        ref &= train_pool
    apply = eligible & (~ref if score_heldout else data.diagnosis != "CN")
    n = len(info)
    pred = np.full(n, np.nan)
    contrib = np.full((n, len(xcol)), np.nan)
    assigned = np.zeros(n, int)
    for fold, matrix in enumerate(matrices):
        oof = fold < spec["folds"]
        train = ref & (data.fold != fold) if oof else ref
        test = ref & (data.fold == fold) if oof else apply
        check(not (train & test).any() and (data.diagnosis[train] == "CN").all(),
              "Training / application overlap")
        x = matrix[:, xcol]
        check(np.isfinite(x).all(), "Imputation is incomplete")
        model = XGBRegressor(**model_params(spec))
        model.fit(x[train], data.age[train])
        if not np.any(test):
            continue
        pred[test] = model.predict(x[test])
        assigned[test] += 1
        if oof and shap:
            parts = model.get_booster().predict(DMatrix(x[test]), pred_contribs=True)
            check(np.allclose(parts.sum(axis=1), pred[test], atol=3e-4), "SHAP additivity failed")
            contrib[test] = parts[:, :-1]
    expected = ref | apply
    check(np.array_equal(assigned, expected.astype(int)), "Missing or repeated predictions")
    err = pred - data.age
    slope, intercept = np.polyfit(data.age[ref], err[ref], 1)
    gap = err - (slope * data.age + intercept)
    return ClockFit(pred, eligible, expected & ~data.excluded, gap, contrib, info,
                    float(slope), float(intercept))


def accuracy(age, prediction, seed=202610050, reps=2000):
    """Percentile pairs bootstrap with fixed predictions."""
    n = len(age)
    check(n > 1 and np.ptp(age) > 0, "Need variation in CN age")
    err = prediction - age

    def metrics(a, e):
        denom = ((a - a.mean())**2).sum()
        score = 1 - (e**2).sum()/denom if denom > 0 else np.nan
        return [score, np.abs(e).mean(), e.mean()]

    rng = np.random.default_rng(seed)
    draws = np.empty((reps, 3))
    for i in range(reps):
        j = rng.integers(0, n, n)
        draws[i] = metrics(age[j], err[j])
    summary = {"n": n}
    for k, name in enumerate(["R2", "MAE", "mean_bias"]):
        summary[name] = float(metrics(age, err)[k])
        if reps:
            lo, hi = np.nanquantile(draws[:, k], [.025, .975])
            summary[name+"_low"], summary[name+"_high"] = float(lo), float(hi)
    return summary


def inspect_folds(data, fit, spec):
    """Check predictor–age associations in the fixed set of 17 measures."""
    ref = fit.eligible & (data.diagnosis == "CN")
    x = data.base_matrix(spec)
    records = []
    for key in spec["predictors"]:
        val = x[:, list(data.features).index(key)]
        direction = 1 if spec["measures"][key]["higher_is_worse"] else -1
        record = {"feature": key, "expected": direction}
        for fold in [-1, *range(spec["folds"])]:
            sel = ref & np.isfinite(val) & (data.fold != fold)
            rho, p = spearmanr(val[sel], data.age[sel])
            prefix = "all" if fold < 0 else f"train_{fold}"
            record[prefix+"_n"] = int(sel.sum())
            record[prefix+"_rho"] = rho
            record[prefix+"_p"] = p
            record[prefix+"_pass"] = bool(p < .05 and np.sign(rho) == direction)
        tests = [record[f"train_{k}_pass"] for k in range(spec["folds"])]
        record["all_training_folds_pass"] = all(tests)
        record["same_as_full"] = all(z == record["all_pass"] for z in tests)
        records.append(record)
    return pd.DataFrame(records)
