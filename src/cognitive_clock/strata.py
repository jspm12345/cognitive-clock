"""Subgroup summaries for the clinical, sex and country analyses."""

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .associations import country_indicators
from .clinical import GROUPS, group_contrasts, missingness
from .discrimination import CONTRASTS, estimate
from .sensitivity import KEYS
from .statistics import adjust


def difference_by_sex(long):
    """Independent-sample contrast evaluated over the primary list."""
    def part(name):
        take = long.scenario == name
        return long.loc[take, KEYS+["beta", "se"]]

    table = part("women").merge(part("men"), on=KEYS, suffixes=("_W", "_M"),
                                validate="one_to_one")
    table["difference"] = table.beta_W-table.beta_M
    table["z"] = table.difference/np.hypot(table.se_W, table.se_M)
    table["p"] = 2*norm.sf(np.abs(table.z))
    return adjust(table.assign(family="sex"), "family")


def sex_analyses(data, people, fit, national, reps):
    roc, models, groups = [], [], []
    for level, label, start in ((1, "Women", 20260956), (2, "Men", 20260960)):
        use = fit.analyzed & (people["sex"] == level)
        for j, contrast in enumerate(CONTRASTS):
            row, _ = estimate(data, fit.gap, use, contrast, seed=start+j, reps=reps)
            roc.append(dict(subset=label, contrast=contrast, **row))
        groups.append(group_contrasts(data, people, fit.gap, use, all_models=False).assign(subset=label))
        models.append(country_indicators(data, people, fit, national, level).assign(subset=label))
    return pd.DataFrame(roc), pd.concat(groups, ignore_index=True), pd.concat(models, ignore_index=True)


def profiles(data, people, fit, spec):
    """Characteristics of the three observed-data subsets and the analyzed cohort."""
    sets = {"main": fit.analyzed, **missingness(data, spec)}
    result = []
    for name, subgroup in sets.items():
        for dx in GROUPS:
            row = fit.analyzed & subgroup & (data.diagnosis == dx)
            rec = dict(scenario=name, diagnosis=dx, n=row.sum())
            for key, x in {"age": data.age, "education": people["education"], "mmse": people["mmse"],
                           "cdr_boxes": people["cdr_items"].sum(axis=1)}.items():
                selected = x[row & np.isfinite(x)]
                rec[key+"_n"] = len(selected)
                rec[key] = selected.mean() if len(selected) else np.nan
                rec[key+"_sd"] = selected.std(ddof=1) if len(selected) > 1 else np.nan
            n = np.sum(row & np.isfinite(people["sex"]))
            rec["sex_n"] = n
            rec["women"] = np.sum(row & (people["sex"] == 1))
            rec["women_pct"] = 100.*rec["women"]/rec["n"] if rec["n"] else np.nan
            result.append(rec)
    return pd.DataFrame(result)


def difference_by_country(long):
    """Inverse-variance Q and I-squared among estimable country-specific slopes."""
    country = long.loc[long.scenario.str.startswith("within_")]
    rows = []
    for (key, dx), part in country.groupby(KEYS, sort=False):
        values = part[np.isfinite(part.se) & (part.se > 0) & np.isfinite(part.beta)]
        k = len(values)
        beta = q_stat = p = i_squared = np.nan
        if k >= 2:
            w = 1./values.se**2
            beta = np.average(values.beta, weights=w)
            q_stat = np.sum(w*(values.beta-beta)**2)
            p = chi2.sf(q_stat, k-1)
            i_squared = max(0., 1.-(k-1)/q_stat) if q_stat > 0 else 0.
        rows.append(dict(variable=key, dx=dx, k_countries=k, beta_fixed=beta,
                         Q=q_stat, df=k-1, p_Q=p, I2=i_squared, family="countries"))
    return adjust(pd.DataFrame(rows), "family", p="p_Q", q="q_Q")
