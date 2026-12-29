"""Geographical and stratified split validation conditional on a fixed B01."""

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from .associations import individual
from .data import check, make_folds
from .discrimination import CONTRASTS, estimate
from .imputation import cache, create_cache, imputer_rows
from .model import accuracy, fit_clock
from .sensitivity import diagnostic_summary, retention, summarize

SPLIT_SEEDS = (0, 1, 2, 7, 42)
FRACTIONS = (.20, .30, .40)


def test_rows(data, fraction, seed):
    """Fixed-size draws within diagnosis by country, before applying eligibility."""
    rng = np.random.default_rng(seed)
    test = np.zeros(len(data.age), bool)
    strata = pd.DataFrame({"dx": data.diagnosis, "country": data.country})
    for _, ix in strata.groupby(["dx", "country"], sort=True).indices.items():
        test[rng.choice(ix, int(round(fraction*len(ix))), replace=False)] = True
    return test


def assign_training_folds(data, development, spec):
    labels = np.where(development, data.diagnosis, "held")
    folds = make_folds(labels, spec["seed"], spec["folds"])
    split = replace(data, fold=folds)
    check((folds[~development] == -1).all(), "A test participant entered the folds")
    for fold in [*range(spec["folds"]), None]:
        rows = imputer_rows(split, fold, development=development)
        check(development[rows].all(), "Imputer includes test participants")
    return split


class Validation:
    def __init__(self, data, spec, directory, output, jobs=8, recompute=False):
        self.data = data
        self.spec = spec
        self.directory = Path(directory)
        self.output = Path(output)
        self.jobs = jobs
        self.recompute = recompute

    def refit(self, label, dev, assign_worst=True):
        check(Path(label).name == label and not any(c in label for c in "\\/:"),
              "Unsafe split name")
        data = assign_training_folds(self.data, dev, self.spec)
        path = self.directory / "validation" / (label+".npz")
        if self.recompute or not path.exists():
            path = self.output / "caches" / (label+".npz")
            if self.recompute or not path.exists():
                create_cache(data, self.spec, self.directory, path, self.jobs,
                             assign_worst=assign_worst, development=dev)
        matrices = cache(data, self.spec, self.directory, path=path, assign_worst=assign_worst,
                         development=dev)
        return fit_clock(data, self.spec, matrices, shap=False, train_pool=dev, score_heldout=True)

    def inability_as_missing(self):
        return self.refit("imputed_inability", np.ones(len(self.data.age), bool), assign_worst=False)

    def country_validation(self, fit, reps=2000):
        data = self.data
        gap = np.full(len(data.age), np.nan)
        pred = np.full_like(gap, np.nan)
        rows, discrimination = [], []
        cn = fit.analyzed & (data.diagnosis == "CN")
        for j, country in enumerate(np.unique(data.country)):
            test = data.country == country
            other = self.refit("omit_"+country, ~test)
            pred[test], gap[test] = other.prediction[test], other.gap[test]
            tr, te = cn & ~test, cn & test
            train = accuracy(data.age[tr], other.prediction[tr], reps=0)
            metrics = accuracy(data.age[te], other.prediction[te], 202610040+j, reps)
            for contrast in CONTRASTS:
                # Each held-out country is evaluated separately on its own age support.
                try:
                    local, _ = estimate(data, other.gap, test & fit.analyzed, contrast, reps=0)
                    metrics["AAUC_"+contrast] = local["CAG_AAUC"]
                except ValueError as err:
                    if str(err) not in ("No common support between cases and reference",
                                        "Insufficient case or reference support"):
                        raise
                    metrics["AAUC_"+contrast] = np.nan
            rows.append(dict(country=country, train_n=train["n"], train_R2=train["R2"],
                             train_MAE=train["MAE"], **metrics))
        check(np.isfinite(gap[fit.analyzed]).all(), "Incomplete held-out predictions")
        pooled = accuracy(data.age[cn], pred[cn], reps=0)
        for j, contrast in enumerate(CONTRASTS):
            # The difference is held-out minus original on exactly the same observations.
            scores = np.column_stack([gap, fit.gap])
            values, _ = estimate(data, scores, fit.analyzed, contrast, seed=20261012+j, reps=reps)
            discrimination.append(dict(contrast=contrast, **values))
        return gap, pd.DataFrame(rows), pooled, pd.DataFrame(discrimination)

    def splits(self, fit, people, targets, main):
        data = self.data
        records, detail = [], []
        for fraction in FRACTIONS:
            for seed in SPLIT_SEEDS:
                held = test_rows(data, fraction, seed)
                label = f"test{round(fraction*100)}_seed{seed}"
                other = self.refit(label, ~held)
                test = held & fit.analyzed
                cn = test & (data.diagnosis == "CN")
                for version, model in (("refit", other), ("original", fit)):
                    meta = dict(test_pct=int(round(100*fraction)), split_seed=seed, version=version)
                    y = model.gap
                    rows = retention(main, individual(data, people, targets, y, test))
                    report = summarize(rows, data, test)
                    report.update(diagnostic_summary(data, people, y, test))
                    if version == "refit":
                        stats = accuracy(data.age[cn], model.prediction[cn], reps=0)
                        report.update(R2=stats["R2"], MAE=stats["MAE"])
                    records.append(dict(**meta, **report))
                    detail.append(rows.assign(**meta))
        return pd.DataFrame(records), pd.concat(detail, ignore_index=True)
