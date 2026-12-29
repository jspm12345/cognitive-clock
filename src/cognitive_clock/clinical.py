"""Cohort flow, clinical summaries and contrasts."""

import numpy as np
import pandas as pd

from .associations import covariates
from .statistics import adjust, cliffs_delta, delta_ci, regression

GROUPS = ("CN", "AD", "FTD")
PAIRS = (("AD", "CN"), ("FTD", "CN"), ("AD", "FTD"))


def missingness(data, spec):
    j = data.indices(spec["predictors"])
    raw = data.observed[:, j]
    base = data.base_matrix(spec)[:, j]
    assigned = (np.isnan(raw) & np.isfinite(base)).any(axis=1)
    imputed = np.isnan(base).any(axis=1)
    return {"fully_observed": np.isfinite(raw).all(axis=1),
            "no_imputation": ~imputed, "no_worst": ~assigned}


def group_contrasts(data, people, gap, keep, all_models=True):
    base = keep & np.isfinite(gap) & np.isfinite(people["sex"])
    with_education = base & np.isfinite(people["education"])
    models = [("age_sex", base, ()), ("education_sample", with_education, ()),
              ("education", with_education, ("education",)), ("country", base, ("country",)),
              ("education_country", with_education, ("education", "country"))]
    rows = []
    for label, subset, extra in models if all_models else models[:1]:
        for first, second in PAIRS:
            k = subset & np.isin(data.diagnosis, [first, second])
            group = data.diagnosis[k] == first
            if group.all() or not group.any():
                continue
            model = regression(gap[k], group.astype(float), covariates(data, people, k, extra))
            delta = cliffs_delta(gap[k][group], gap[k][~group])
            rows.append(dict(model=label, contrast=f"{first}_vs_{second}", delta=delta, **model))
    return adjust(pd.DataFrame(rows), "model")


def describe(data, people, fit, spec, reps=2000):
    composition, differences = [], []
    missing = missingness(data, spec)
    cdr = people["cdr_items"].sum(axis=1)
    for i, country in enumerate(["All"]+list(np.unique(data.country))):
        base = data.country == country if i else np.ones(len(fit.gap), bool)
        for dx in GROUPS:
            group = base & (data.diagnosis == dx)
            k = group & fit.analyzed
            if not k.any():
                continue
            q1, median, q3 = np.percentile(fit.gap[k], [25, 50, 75])
            composition.append(dict(country=country, diagnosis=dx, input=group.sum(),
                                    eligible=(group & fit.eligible).sum(), n=k.sum(),
                                    women=(people["sex"][k] == 1).sum(), men=(people["sex"][k] == 2).sum(),
                                    sex_unknown=np.isnan(people["sex"][k]).sum(),
                                    age=data.age[k].mean(), education=np.nanmean(people["education"][k]),
                                    mmse=np.nanmean(people["mmse"][k]), cdr_boxes=np.nanmean(cdr[k]),
                                    q1=q1, median=median, q3=q3,
                                    **{key: (k & mask).sum() for key, mask in missing.items()}))
        for j, (first, second) in enumerate(PAIRS):
            a, b = [fit.gap[fit.analyzed & base & (data.diagnosis == group)] for group in (first, second)]
            if not len(a) or not len(b):
                continue
            seed = 2026100300+i*3+j
            differences.append(dict(country=country, contrast=f"{first}_vs_{second}",
                                    **delta_ci(a, b, np.random.default_rng(seed), reps)))
    return pd.DataFrame(composition), pd.DataFrame(differences)


def cdr_audit(data, people, fit):
    """Evaluate the recorded CDR and the two zero/nonzero memory rules used for CN."""
    cn = fit.eligible & (data.diagnosis == "CN")
    boxes = people["cdr_items"]
    memory = boxes[:, 0]
    non_memory = (boxes[:, 1:] >= .5).sum(axis=1)
    observed_rule = ((memory >= .5) | ((memory == 0) & (non_memory >= 2)))
    valid = np.isfinite(boxes).all(axis=1)
    recorded = people["cdr_global"]
    review = cn & ((recorded > 0) | ((recorded == 0) & observed_rule & valid))
    low = cn & fit.analyzed & (people["mmse"] <= 25)
    return dict(cn_eligible=int(cn.sum()), recorded_positive=int((cn & (recorded > 0)).sum()),
                zero_with_indicator=int((review & (recorded == 0)).sum()),
                differs_from_exclusions=int((review != data.excluded).sum()),
                low_mmse=int(low.sum()), low_mmse_education_le6=int((low & (people["education"] <= 6)).sum()),
                mmse_missing=int((cn & fit.analyzed & ~np.isfinite(people["mmse"])).sum()))
