"""Availability of cognitive information at diagnosis and p-tau217 sensitivity."""

import numpy as np
import pandas as pd

from .clinical import GROUPS
from .comparators import spline
from .data import check, read_linked


def ref_auc(score, age, positive):
    """Refit on the age intersection of the two groups in this sample."""
    a, b = age[positive], age[~positive]
    k = (age >= max(a.min(), b.min())) & (age <= min(a.max(), b.max()))
    ref, y, z = ~positive[k], score[k], spline(age[k])
    error = y-z @ np.linalg.lstsq(z[ref], y[ref], rcond=None)[0]
    reference, case = np.sort(error[ref]), error[~ref]
    ranks = np.searchsorted(reference, case, side="left")+np.searchsorted(reference, case, side="right")
    return (ranks/(2.*len(reference))).mean(), len(case), len(reference)


def reference_analysis(data, score, cases, controls, rng, reps, tau=False):
    ca, cn = (np.flatnonzero(group & np.isfinite(score)) for group in (cases, controls))
    check(len(ca) > 0 and len(cn) > 0, "Empty diagnostic group")
    idx = np.sort(np.r_[ca, cn])
    obs, n_ca, n_cn = ref_auc(score[idx], data.age[idx], cases[idx])
    result = dict(AAUC=obs, n_cases=len(ca) if tau else n_ca, n_CN=len(cn) if tau else n_cn,
                  support_cases=n_ca, support_CN=n_cn)
    if reps:
        draws = np.empty(reps)
        for i in range(reps):
            j = np.concatenate([rng.choice(ca, len(ca)), rng.choice(cn, len(cn))])
            if not tau:
                j.sort()
            draws[i] = ref_auc(score[j], data.age[j], cases[j])[0]
        result["lo"], result["hi"] = np.quantile(draws, [.025, .975])
    return result


def diagnostic_overlap(directory, data, fit, cognition, outcomes, reps=2000):
    access = read_linked(directory, "diagnosis")["access"]
    check(access.shape == (len(fit.analyzed), 5), "Invalid diagnostic-access fields")
    names = ["MMSE", "UDS", "STMB", "mini-SEA", "complete_assessment"]
    none = (access[:, 1:4] == 0).all(axis=1)
    any_test = (access[:, 1:4] == 1).any(axis=1)
    values = np.column_stack([access, np.where(none | any_test, any_test.astype(float), np.nan)])
    availability, estimates = [], []
    for j, name in enumerate(names+["any_of_three"]):
        for group in GROUPS:
            k = fit.analyzed & (data.diagnosis == group)
            n = np.isfinite(values[k, j]).sum()
            count = (values[k, j] == 1).sum()
            availability.append(dict(measure=name, diagnosis=group, total=k.sum(), recorded=n,
                                     available=count, available_pct=100*count/n if n else np.nan))
    for label, score, absent, present in (("CAG", fit.gap, none, any_test),
                                          ("MMSE", cognition["MMSE"], access[:, 0] == 0, access[:, 0] == 1)):
        for which, subset in (("all", fit.analyzed), ("unavailable", absent), ("available", present)):
            keep = subset & fit.analyzed
            for dx in ("AD", "FTD"):
                report = reference_analysis(data, score, keep & (data.diagnosis == dx),
                                            keep & (data.diagnosis == "CN"), np.random.default_rng(42), reps)
                estimates.append(dict(measure=label, status=which, diagnosis=dx, **report))
    ptau = outcomes["p-tau217"]
    included = fit.analyzed & np.isfinite(ptau)
    cn, ad = included & (data.diagnosis == "CN"), included & (data.diagnosis == "AD")
    cutoff = np.percentile(ptau[cn], 95)
    rng = np.random.default_rng(42)
    for subset, pos, neg in [("available_ptau", ad, cn),
                             ("high_vs_normal_ptau", ad & (ptau > cutoff), cn & (ptau <= cutoff))]:
        result = reference_analysis(data, fit.gap, pos, neg, rng, reps, tau=True)
        estimates.append(dict(measure="CAG", status=subset, diagnosis="AD", log_cutoff=cutoff, **result))
    return pd.DataFrame(availability), pd.DataFrame(estimates)
