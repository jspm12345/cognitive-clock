"""Small deterministic simulated study. No project files or participant records required."""

import tempfile
import warnings
from sklearn.exceptions import ConvergenceWarning
from pathlib import Path

import numpy as np

from .associations import Targets, dx_mask, individual
from .clinical import describe, group_contrasts
from .comparators import cognition
from .data import Cohort, check, load_config, make_folds
from .discrimination import estimate
from .domains import domain_tables, performance
from .imputation import cache, create_cache
from .incremental import compare
from .model import fit_clock, inspect_folds


def example(n=360, seed=202612):
    """Generate scores within configured bounds, independent of any source data."""
    rng = np.random.default_rng(seed)
    spec = load_config()
    spec["xgboost"].update(n_jobs=1)
    spec["imputation"].update(max_iter=2, n_estimators=4)
    age = rng.uniform(40, 88, n)
    dx = np.resize(["CN", "AD", "CN", "FTD", "CN", "CN"], n)
    countries = rng.choice(["A", "B", "C"], n)
    bad = (age-65)/17 + (dx != "CN")*1.5+rng.normal(0, .75, n)
    columns = []
    for m in spec["measures"].values():
        lo, hi = m["bounds"]
        direction = 1 if m["higher_is_worse"] else -1
        value = np.clip(.5+.06*direction*bad+rng.normal(0, .15, n), 0, 1)
        columns.append(lo+(hi-lo)*value)
    scores = np.column_stack(columns)
    missing = rng.uniform(size=scores.shape) < .04
    missing[1, :] = True
    scores[missing] = np.nan
    unable = missing & (rng.uniform(size=scores.shape) < .10)
    unable[1, :] = False
    excluded = np.zeros(n, bool)
    excluded[0] = True
    data = Cohort(scores, unable, age, dx, countries, excluded, make_folds(dx),
                  np.array(list(spec["measures"])))
    data.validate(spec)
    people = dict(sex=rng.integers(1, 3, size=n).astype(float), site=countries,
                  education=rng.integers(3, 20, size=n).astype(float),
                  mmse=np.clip(27-bad+rng.normal(0, 2, n), 0, 30),
                  cdr_items=rng.integers(0, 3, (n, 6)).astype(float))
    meta = load_config("targets")
    values = np.column_stack([np.where(dx_mask(dx, m["dx"]), .3*bad+rng.normal(size=n), np.nan)
                              for m in meta])
    targets = Targets(meta, values, np.zeros_like(values, dtype=bool),
                      np.column_stack([np.nanmean(values, 0), np.nanstd(values, 0, ddof=1)]))
    outcomes = {m["key"]: rng.normal(size=n)+.15*bad for m in load_config("figure6")}
    return spec, data, people, targets, outcomes


def demo():
    spec, data, people, targets, outcomes = example()
    with tempfile.TemporaryDirectory(prefix="clock-demo-") as folder:
        directory = Path(folder)
        np.savez_compressed(directory/"cohort.npz", **vars(data))
        data = Cohort.read(directory, spec)
        cache_path = directory/"imputed.npz"
        print("Simulation with all 17 clock predictors and a shortened imputation step.")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning,
                                    message=".*Early stopping criterion not reached.*")
            create_cache(data, spec, directory, cache_path, jobs=1)
        matrices = cache(data, spec, directory)
        fit = fit_clock(data, spec, matrices)
        check(fit.eligible.sum() > 300 and not fit.eligible[1], "Eligibility check failed")
        check(not fit.analyzed[0] and np.isfinite(fit.prediction[0]), "Exclusion timing failed")
        check(len(performance(data, people, fit, 20)) == 3, "Missing performance data")
        group_contrasts(data, people, fit.gap, fit.analyzed)
        describe(data, people, fit, spec, reps=10)
        domains = domain_tables(data, people, fit, spec)
        check(len(domains["domain"]) == 21, "Missing domain")
        check(len(inspect_folds(data, fit, spec)) == 17, "Missing predictor")
        stats = individual(data, people, targets, fit.gap, fit.analyzed)
        check(len(stats) == 182 and stats.beta.notna().all(), "Incomplete outcome analysis")
        scores = cognition(data, people, fit, spec, matrices[-1])
        separate, joint = compare(data, people, fit, scores, outcomes)
        check(len(separate) == 56 and len(joint) == 108, "Wrong comparison counts")
        estimate(data, fit.gap, fit.analyzed, "AD_vs_CN", reps=20, with_curves=True)
        print("PASS | Simulated data only. Five folds, 17 predictors, 7 domains, "
              "182 associations and 108 paired comparisons.")
