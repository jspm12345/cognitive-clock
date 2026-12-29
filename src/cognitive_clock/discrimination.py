"""Age-adjusted ROC estimation on common age support and paired comparisons."""

import numpy as np
import pandas as pd

from .comparators import spline
from .data import check, load_config
from .statistics import adjust


CONTRASTS = {
    "AD_vs_CN": (["AD"], ["CN"]),
    "FTD_vs_CN": (["FTD"], ["CN"]),
    "DEM_vs_CN": (["AD", "FTD"], ["CN"]),
    "AD_vs_FTD": (["AD"], ["FTD"]),
}


def placements(x, y, case, source, joint=True):
    """Case percentiles in the age-residualized reference, by source."""
    rows = []
    for site in np.unique(source):
        ref, pos = (source == site) & ~case, (source == site) & case
        if not pos.any() or ref.sum() <= x.shape[1] or np.linalg.matrix_rank(x[ref]) < x.shape[1]:
            raise ValueError("Insufficient case or reference support")
        if joint:
            coef = np.linalg.lstsq(x[ref], y[ref], rcond=None)[0]
        else:
            coef = np.column_stack([np.linalg.lstsq(x[ref], y[ref, j], rcond=None)[0]
                                    for j in range(y.shape[1])])
        a, b = y[ref]-x[ref]@coef, y[pos]-x[pos]@coef
        percentiles = []
        for j in range(y.shape[1]):
            values = np.sort(a[:, j])
            lower = np.searchsorted(values, b[:, j], side="left")
            upper = np.searchsorted(values, b[:, j], side="right")
            percentiles.append((lower+upper)/(2*ref.sum()))
        rows.append(np.column_stack(percentiles))
    if not rows:
        raise ValueError("No eligible observations for this comparison")
    # Contiguous columns preserve the historical averaging order for bootstrap ties.
    return np.asfortranarray(np.vstack(rows))


def common_support(age, dx, scores, keep, contrast, source):
    cases, controls = CONTRASTS[contrast]
    eligible = (keep & np.isin(dx, cases+controls) & np.isfinite(scores).all(axis=1)
                & np.isfinite(age) & (source != ""))
    case = np.isin(dx, cases)
    parts = []
    for s in np.unique(source[eligible]):
        part = eligible & (source == s)
        a, b = age[part & case], age[part & ~case]
        if len(a) and len(b):
            parts.append(np.flatnonzero(part & (age >= max(a.min(), b.min()))
                                         & (age <= min(a.max(), b.max()))))
    check(len(parts) > 0, "No common support between cases and reference")
    return np.concatenate(parts)


def roc_points(fractions):
    values, counts = np.unique(1.-fractions, return_counts=True)
    fpr = np.r_[0., np.repeat(values, 2), 1.]
    sensitivity = np.repeat(np.r_[0., np.cumsum(counts)/len(fractions)], 2)
    check(abs(np.trapezoid(sensitivity, fpr)-fractions.mean()) < 1e-10, "Incorrect ROC area")
    return pd.DataFrame({"fpr": fpr, "sensitivity": sensitivity})


def two_sided(draws):
    """Two bootstrap tails, retaining the historical 1 / valid-draw floor."""
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return np.nan
    p = 2*min(np.mean(draws <= 0), np.mean(draws >= 0))
    return max(min(1., p), 1./len(draws))


def estimate(data, scores, keep, contrast, *, source=None, order="diagnosis", seed=42,
             reps=2000, with_curves=False):
    """Bootstrap the reference spline on paired observations, holding the clock fixed."""
    scores = np.asarray(scores, float)
    if scores.ndim == 1:
        scores = scores[:, None]
    check(scores.shape in ((len(keep), 1), (len(keep), 2)), "Expected one or two scores")
    if source is None:
        source = np.full(len(keep), "all")
    j = common_support(data.age, data.diagnosis, scores, keep, contrast, source)
    x, y, dx, src = spline(data.age[j]), scores[j], data.diagnosis[j], source[j]
    _, src = np.unique(src, return_inverse=True)
    positive = np.isin(dx, CONTRASTS[contrast][0])
    joint = order == "diagnosis_source"
    frac = placements(x, y, positive, src, joint)
    point = frac.mean(axis=0)
    keys = ["CAG", "comparator"][:len(point)]
    curves = {key: roc_points(frac[:, i]) for i, key in enumerate(keys)} if with_curves else {}
    result = dict(n_cases=positive.sum(), n_reference=(~positive).sum(), seed=seed)
    for key, value in zip(keys, point):
        result[key+"_AAUC"] = value
    if len(point) == 2:
        result["delta"] = point[0]-point[1]
    if not reps:
        return result, curves
    if order == "reference_then_case":
        strata = [np.flatnonzero(~positive), np.flatnonzero(positive)]
    elif joint:
        strata = [np.flatnonzero((dx == g) & (src == k)) for g in np.unique(dx)
                  for k in np.unique(src) if np.any((dx == g) & (src == k))]
    else:
        strata = [np.flatnonzero(dx == g) for g in np.unique(dx)]
    rng = np.random.default_rng(seed)
    boot = np.full((reps, y.shape[1]), np.nan)
    for i in range(reps):
        idx = np.concatenate([rng.choice(s, len(s)) for s in strata])
        try:
            boot[i] = placements(x[idx], y[idx], positive[idx], src[idx], joint).mean(axis=0)
        except ValueError:
            # A resampled stratum may not support a four-column reference spline.
            continue
    boot = boot[np.isfinite(boot).all(axis=1)]
    check(len(boot) >= .95*reps, "Fewer than 95% valid bootstrap samples")
    result["valid"] = len(boot)
    for k, key in enumerate(keys):
        result[key+"_CI_low"], result[key+"_CI_high"] = np.quantile(boot[:, k], [.025, .975])
    if len(keys) == 2:
        delta = boot[:, 0]-boot[:, 1]
        result["delta_CI_low"], result["delta_CI_high"] = np.quantile(delta, [.025, .975])
        result["p"] = two_sided(delta)
    return result, curves


def panel(data, fit, outcomes, sources, reps=2000, curves=True):
    rows, paths = [], []
    plan = [dict(family="alone", comparator="none", contrast=c, seed=20260908+i)
            for i, c in enumerate(CONTRASTS)] + load_config("paired_seeds")
    for item in plan:
        name, contrast = item["comparator"], item["contrast"]
        values = fit.gap if name == "none" else np.column_stack([fit.gap, outcomes[name]])
        order = "diagnosis_source"
        if item["family"] == "alone":
            order = "diagnosis"
        elif item["family"] == "plasma":
            order = "reference_then_case" if contrast == "AD_vs_FTD" else "diagnosis"
        stats, trace = estimate(data, values, fit.analyzed, contrast, source=sources.get(name),
                                order=order, seed=item["seed"], reps=reps, with_curves=curves)
        rows.append({**item, **stats})
        paths.extend(df.assign(**item, score=key) for key, df in trace.items())
    summary = pd.DataFrame(rows)
    if reps:
        adjust(summary, ["family", "contrast"])
    return summary, pd.concat(paths, ignore_index=True) if paths else None


def paired_age_auc(age, matrix, case):
    """Intersect ages and refit the reference age adjustment in every bootstrap sample."""
    a, b = age[case], age[~case]
    use = (age >= max(a.min(), b.min())) & (age <= min(a.max(), b.max()))
    ref = ~case[use]
    values = placements(spline(age[use]), matrix[use], ~ref, np.zeros(len(ref), int))
    return values.mean(axis=0), (~ref).sum(), ref.sum()


def paired_draws(data, matrix, active, dx, reference, reps):
    """Diagnostic resampling of multiple scores before re-estimating common support."""
    active = active & np.isfinite(matrix).all(axis=1)
    case = data.diagnosis == dx
    ca, cn = (np.flatnonzero(active & (data.diagnosis == name)) for name in (dx, reference))
    check(len(ca) and len(cn), "Missing cases or controls")
    idx = np.sort(np.r_[ca, cn])
    point, n_case, n_ref = paired_age_auc(data.age[idx], matrix[idx], case[idx])
    rng = np.random.default_rng(42)
    draws = np.empty((reps, matrix.shape[1]))
    for i in range(reps):
        idx = np.concatenate((rng.choice(ca, len(ca)), rng.choice(cn, len(cn))))
        draws[i] = paired_age_auc(data.age[idx], matrix[idx], case[idx])[0]
    n = dict(n_cases=len(ca), n_reference=len(cn), support_cases=n_case, support_reference=n_ref)
    return point, draws, n


def conventional(data, scores, keep, reps=2000):
    """Compare four cognitive scores on the same people, in the three original contrasts."""
    check(reps > 0, "At least one bootstrap draw is required")
    labels = ["CAG", "MMSE", "battery", "selected"]
    matrix = np.column_stack([scores[key] for key in labels])
    rows = []
    for dx, reference in (("AD", "CN"), ("FTD", "CN"), ("AD", "FTD")):
        point, draws, n = paired_draws(data, matrix, keep, dx, reference, reps)
        signs = np.ones(len(point))
        if reference == "FTD":
            # Direction for the two dementia groups is set once on the original observations.
            signs = np.where(point >= .5, 1, -1)
            point = .5+signs*(point-.5)
            draws = .5+signs*(draws-.5)
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        for j in range(1, len(labels)):
            d = draws[:, 0]-draws[:, j]
            p = min(1., 2*(min((d <= 0).sum(), (d >= 0).sum())+1)/(reps+1))
            low, high = np.quantile(d, [.025, .975])
            rows.append(dict(contrast=dx+"_vs_"+reference, comparator=labels[j], **n,
                             CAG_AAUC=point[0], comparator_AAUC=point[j], CAG_CI_low=lo[0],
                             CAG_CI_high=hi[0], comparator_CI_low=lo[j], comparator_CI_high=hi[j],
                             delta=point[0]-point[j], delta_CI_low=low, delta_CI_high=high, p=p,
                             orientation_CAG=signs[0], orientation_comparator=signs[j]))
    return adjust(pd.DataFrame(rows), "contrast")
