"""Fold-specific imputation over all cleaned measures, including auxiliary variables."""

from pathlib import Path

import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import IterativeImputer

from .data import check, digest, imputation_id


def impute(x, train, bounds, params, seed=42, jobs=8):
    """Fit standardization and iterative models on the imputer training rows only."""
    y = x[train]
    mu, sd = np.nanmean(y, axis=0), np.nanstd(y, axis=0)
    check(np.isfinite(mu).all(), "A cognitive measure has no observations in this imputer fit")
    sd[~(sd > 0)] = 1.0
    lo, hi = bounds.T
    tree_args = {k: v for k, v in params.items() if k != "max_iter"}
    estimator = ExtraTreesRegressor(**tree_args, random_state=seed, n_jobs=jobs)
    imputer = IterativeImputer(estimator=estimator, max_iter=params["max_iter"],
                               initial_strategy="median", min_value=(lo-mu)/sd,
                               max_value=(hi-mu)/sd, keep_empty_features=True, random_state=seed)
    imputer.fit((y-mu)/sd)
    complete = np.clip(imputer.transform((x-mu)/sd)*sd+mu, lo, hi)
    complete = np.where(np.isnan(x), complete, x)
    check(np.isfinite(complete).all(), "Incomplete imputation")
    return complete


def imputer_rows(data, fold, include_patients=True, development=None):
    cn = data.diagnosis == "CN"
    dev = np.ones(len(cn), bool) if development is None else development
    # The order of the training rows affects the seeded tree fit.
    base = np.flatnonzero(cn & dev if fold is None else cn & dev & (data.fold != fold))
    return np.r_[base, np.flatnonzero(~cn & dev)] if include_patients else base


def create_cache(data, spec, source, destination, jobs=8, assign_worst=True, include_patients=True,
                 development=None):
    """Compute all five fold matrices and the patient application matrix."""
    x = data.base_matrix(spec, assign_worst)
    limits = np.asarray([spec["measures"][key]["bounds"] for key in data.features], float)
    matrices = []
    for fold in [*range(spec["folds"]), None]:
        rows = imputer_rows(data, fold, include_patients, development)
        print(f"Imputer fit {len(matrices)+1}/{spec['folds']+1} ({len(rows)} rows)", flush=True)
        fit = impute(x, rows, limits, spec["imputation"], spec["seed"], jobs)
        matrices.append(fit)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(destination, folds=np.stack(matrices[:-1]), final=matrices[-1],
                        fold=data.fold, identity=np.array(digest(Path(source) / "cohort.npz")),
                        specification=np.array(imputation_id(spec)),
                        assign_worst=assign_worst, include_patients=include_patients,
                        development=development if development is not None else np.ones(len(data.age), bool))


def cache(data, spec, directory, path=None, assign_worst=True, include_patients=True,
          development=None):
    file = Path(path) if path else Path(directory) / "imputed.npz"
    base = data.base_matrix(spec, assign_worst)
    fixed = np.isfinite(base)
    with np.load(file, allow_pickle=False) as src:
        check(str(src["identity"]) == digest(Path(directory) / "cohort.npz"), "Cache/cohort mismatch")
        check(str(src["specification"]) == imputation_id(spec), "Cache/imputer mismatch")
        check(bool(src.get("assign_worst", True)) == assign_worst and
              bool(src.get("include_patients", True)) == include_patients, "Wrong imputation scenario")
        check(np.array_equal(src["fold"], data.fold), "Cache/fold mismatch")
        default = np.ones(len(data.age), bool)
        check(np.array_equal(src.get("development", default),
                             default if development is None else development), "Cache/training mismatch")
        folds, final = src["folds"], src["final"]
    mats = [*folds, final]
    check(len(folds) == spec["folds"], "Wrong number of imputations")
    for mat in mats:
        check(mat.shape == base.shape and np.isfinite(mat).all(), "Unusable imputation matrix")
        check(np.array_equal(base[fixed], mat[fixed]), "Imputation changed a fixed value")
    return mats
