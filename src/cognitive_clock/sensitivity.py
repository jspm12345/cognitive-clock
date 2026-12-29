"""Sensitivity to task availability, analytical adjustments, sample size and country composition."""

import numpy as np
import pandas as pd

from .associations import individual
from .clinical import GROUPS, group_contrasts, missingness
from .data import check, read_linked
from .discrimination import CONTRASTS, estimate
from .model import fit_clock

KEYS = ["variable", "dx"]


def main_findings(association_table):
    """Diagnosis-specific primary findings. Combined BAG and pooled analyses are ancillary."""
    source = association_table
    keep = (source.dx.isin(GROUPS) & (source.variable != "BAG_comb") & (source.q < .05))
    main = source.loc[keep, KEYS+["block", "beta"]].rename(columns={"beta": "main_beta"})
    return main.reset_index(drop=True)


def retention(main, repeated):
    selected = main.merge(repeated.drop(columns=["block"]), how="left", on=KEYS, validate="one_to_one")
    selected["beta_ratio"] = selected.beta/selected.main_beta
    selected["same_sign"] = selected.beta_ratio > 0
    selected["retained"] = selected.same_sign & (selected.q < .05)
    return selected


def summarize(rows, data, mask):
    return {**{"n_"+g: (mask & (data.diagnosis == g)).sum() for g in GROUPS},
            "retained": rows.retained.sum(), "available": rows.beta.notna().sum(),
            "same_sign": rows.same_sign.sum(), "median_beta_ratio": rows.beta_ratio.median()}


def diagnostic_summary(data, people, gap, mask):
    result = {}
    d = group_contrasts(data, people, gap, mask, all_models=False)
    for r in d.itertuples():
        result.update({k+"_"+r.contrast: getattr(r, k) for k in ("delta", "beta", "lo", "hi")})
    for contrast in CONTRASTS:
        stats, _ = estimate(data, gap, mask, contrast, reps=0)
        result["AAUC_"+contrast] = stats["CAG_AAUC"]
    return result


def classify(long):
    core = ["country", "education", "education_country", "imputed_inability"]
    omissions = [s for s in long.scenario.unique() if s.startswith("omit_")] + ["refit_without_Peru"]
    grid = long.pivot(index=KEYS, columns="scenario", values="retained")
    check(len(omissions) > 1 and "imputed_inability" in grid, "Incomplete sensitivity set")
    stable_full = grid[core].all(axis=1)
    stable_country = grid[omissions].all(axis=1)
    grid["classification"] = np.select(
        [~stable_full, ~stable_country], ["adjustment_sensitive", "country_dependent"], "robust")
    return grid.reset_index()


def scenarios(data, people, fit, spec, targets, matrices, inability_as_missing, main):
    """Recompute BH on all estimable models before restricting to main findings."""
    base = fit.analyzed
    rows, summary = [], []

    def run(name, subset, extra=(), gap=None, diagnostic=False):
        y = fit.gap if gap is None else gap
        table = individual(data, people, targets, y, subset, extra=extra)
        current = retention(main, table)
        rows.append(current.assign(scenario=name))
        record = dict(scenario=name, **summarize(current, data, subset))
        if diagnostic:
            record.update(diagnostic_summary(data, people, y, subset))
        summary.append(record)

    run("main", base, diagnostic=True)
    for name, subset in missingness(data, spec).items():
        run(name, base & subset, diagnostic=True)
    run("imputed_inability", base, gap=inability_as_missing.gap, diagnostic=True)
    run("exclude_low_mmse", base & ~((data.diagnosis == "CN") & (people["mmse"] <= 25)))
    run("women", base & (people["sex"] == 1))
    run("men", base & (people["sex"] == 2))
    run("country", base, ("country",))
    run("education_sample", base & np.isfinite(people["education"]))
    run("education", base, ("education",))
    run("education_country", base, ("education", "country"))
    for country in np.unique(data.country):
        run("omit_"+country, base & (data.country != country))
        run("within_"+country, base & (data.country == country))
    others = data.country != "Peru"
    if not others.all():
        reduced = fit_clock(data, spec, matrices, shap=False, train_pool=others)
        run("refit_without_Peru", base & others, gap=reduced.gap)
    long = pd.concat(rows, ignore_index=True)
    return long, pd.DataFrame(summary), classify(long)


def matched_subsets(data, people, fit, targets, main, spec, reps=500):
    """Draw the same numbers per diagnostic group as in each reduced sample."""
    rng = np.random.default_rng(42)
    source = {g: np.flatnonzero(fit.analyzed & (data.diagnosis == g)) for g in GROUPS}
    rows = []
    for label, mask in missingness(data, spec).items():
        if label == "no_worst":
            continue
        samples = np.empty((reps, len(main)))
        flags = np.empty_like(samples, bool)
        for i in range(reps):
            keep = np.zeros(len(mask), bool)
            for pool in source.values():
                keep[rng.choice(pool, mask[pool].sum(), replace=False)] = True
            refit = individual(data, people, targets, fit.gap, keep)
            subset = retention(main, refit)
            samples[i] = subset.beta_ratio
            flags[i] = subset.retained
        lo, hi = np.nanquantile(samples, [.025, .975], axis=0)
        rows.append(main.assign(scenario=label, ratio_low=lo, ratio_high=hi,
                                retention_pct=100*flags.mean(axis=0)))
    return pd.concat(rows, ignore_index=True)


def random_omissions(directory, data, people, targets, fit, main, reps=500):
    """Omit as many people as the country contributes to each available-case model.

    The historical RNG also sampled unused screening endpoints. An optional
    row-order file preserves these draws. Without it the same design runs on
    the final set of targets, with a distinct random stream.
    """
    from pathlib import Path
    rng = np.random.default_rng(20261029)
    n = len(data.age)
    rows = []
    replay = (Path(directory)/"resampling.npz").exists()
    if replay:
        plan = read_linked(directory, "resampling")
        check(sorted(j for j in plan["target"] if j >= 0) == list(range(len(targets.metadata))),
              "Invalid country resampling plan")
        order = [(j, k[k >= 0]) for j, k in zip(plan["target"], plan["layout"], strict=True)]
    else:
        order = [(j, np.flatnonzero(np.isfinite(x))) for j, x in enumerate(targets.predictor.T)]
    countries = ["Colombia", "Peru", "Mexico", "Brazil", "Chile", "Argentina"]
    for country in countries:
        if country not in data.country:
            continue
        pools = []
        for j, indices in order:
            pool = indices[fit.analyzed[indices]]
            count = int(np.sum(data.country[pool] == country))
            if count:
                pools.append((j, pool, count))
        for rep in range(reps):
            keep = np.ones((n, len(targets.metadata)), bool)
            for j, pool, count in pools:
                removed = rng.choice(pool, count, replace=False)
                if j >= 0:
                    keep[removed, j] = False
            table = individual(data, people, targets, fit.gap, fit.analyzed, subset=keep)
            sampled = retention(main, table)
            rows.append(sampled[KEYS+["beta", "q", "n", "same_sign", "retained"]].assign(
                omitted=country, iteration=rep, archive_order=replay))
    return pd.concat(rows, ignore_index=True)


def education_profile(data, people, fit):
    from .domains import mean_ci
    ed = people["education"]
    cn = fit.analyzed & (data.diagnosis == "CN")
    masks = {"All": cn, "0-6": cn & (ed >= 0) & (ed <= 6),
             "7-12": cn & (ed > 6) & (ed <= 12), "13+": cn & (ed > 12) & (ed <= 40)}
    rows = []
    for key, k in masks.items():
        if k.sum() < 3:
            continue
        age, pred = data.age[k], fit.prediction[k]
        rows.append(dict(education=key, **mean_ci(fit.gap[k]), mean_age=age.mean(),
                         MAE=np.mean(np.abs(pred-age)), r=np.corrcoef(age, pred)[0, 1]))
    return pd.DataFrame(rows)
