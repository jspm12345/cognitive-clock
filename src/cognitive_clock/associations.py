"""Analysis of available individual and contextual measures."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .data import check, load_config, read_linked
from .statistics import adjust, dummies, regression, zscore


@dataclass
class Targets:
    metadata: list
    predictor: np.ndarray
    source: np.ndarray
    scales: np.ndarray

    @classmethod
    def read(cls, directory, cohort):
        arrays = read_linked(directory, "targets")
        meta = load_config("targets")
        for name in ("variable", "dx"):
            check([m[name] for m in meta] == list(arrays.pop(name)), "Target ordering mismatch")
        obj = cls(meta, **arrays)
        check(obj.predictor.shape == obj.source.shape == (len(cohort.age), len(meta)),
              "Invalid predictor matrix")
        check(obj.scales.shape == (len(meta), 2) and np.isfinite(obj.scales).all() and
              (obj.scales[:, 1] > 0).all(), "Invalid reference scales")
        for j, m in enumerate(meta):
            eligible = dx_mask(cohort.diagnosis, m["dx"])
            check(not np.isfinite(obj.predictor[~eligible, j]).any(), "Wrong diagnostic strata")
        return obj

    def values(self, variable, dx):
        matches = [j for j, m in enumerate(self.metadata)
                   if m["variable"] == variable and m["dx"] == dx]
        check(len(matches) == 1, f"Missing or ambiguous predictor {variable} {dx}")
        return self.predictor[:, matches[0]]


def dx_mask(dx, level):
    if level == "ALL":
        return np.ones(len(dx), dtype=bool)
    if level == "DEM":
        return dx != "CN"
    return dx == level


def covariates(data, people, keep, adjust_for=(), source=None):
    age, sex = data.age[keep], people["sex"][keep]
    cols = [np.ones(len(age))]
    if np.ptp(age):
        cols.append(zscore(age))
    if np.ptp(sex):
        cols.append(sex == 2)
    if source is not None and np.unique(source[keep]).size > 1:
        cols.append(source[keep])
    for key in adjust_for:
        if key in ("diagnosis", "country", "site"):
            array = people[key] if key == "site" else getattr(data, key)
            cols.extend(dummies(array[keep]))
        elif np.ptp(people[key][keep]):
            cols.append(zscore(people[key][keep]))
    return np.column_stack(cols).astype(float)


def individual(data, people, targets, gap, keep, *, extra=(), subset=None):
    """CAG ~ 1 + age + sex + variable (+ source for brain gaps).

    External canonical scales are held fixed under exclusions. The clinical
    family in CN contains only MMSE. BAG and BBAG use pooled BH families.
    """
    rows = []
    base = keep & np.isfinite(gap) & np.isfinite(people["sex"])
    for j, m in enumerate(targets.metadata):
        x = targets.predictor[:, j]
        k = base & np.isfinite(x)
        if subset is not None:
            k &= subset if subset.ndim == 1 else subset[:, j]
        use = [key for key in extra if not (key == "education" and m["variable"] == "edu_propia_anios")]
        for key in use:
            if key not in ("country", "site", "diagnosis"):
                k &= np.isfinite(people[key])
        mean, sd = targets.scales[j]
        # Small country-specific cells can be estimable. Regression checks rank and residual df.
        if k.sum() >= 3:
            z = covariates(data, people, k, use, targets.source[:, j])
            model = regression(gap[k], (x[k]-mean)/sd, z)
        else:
            model = dict(n=int(k.sum()), p=np.nan)
        family = m["family"] if m["block"] in ("BAG", "BBAG") else m["family"]+"_"+m["dx"]
        rows.append(dict(**m, **model, bh_family=family))
    return adjust(pd.DataFrame(rows), ["block", "bh_family"])


def country_indicators(data, people, fit, national, sex=None):
    """All diagnoses, individual outcome, six country clusters, CR1, t(G−1)."""
    source = np.isfinite(people["sex"])
    if sex is not None:
        source &= people["sex"] == sex
    keep = fit.analyzed & source
    countries = data.country[keep]
    z = covariates(data, people, keep, ("diagnosis",))
    rows = []
    for name, frame in national.groupby("indicator", sort=False):
        lookup = frame.set_index("country")
        check(lookup.index.is_unique, "Duplicate country estimates")
        field = {None: "standardized_value", 1: "women_value", 2: "men_value"}[sex]
        check(field in lookup, "Supply canonical sex-specific national scales")
        x = lookup.loc[countries, field].to_numpy()
        model = regression(fit.gap[keep], x, z, cluster=countries)
        check(frame["family"].nunique() == 1, "Wrong indicator family")
        rows.append(dict(indicator=name, family=frame["family"].iloc[0], clusters=len(set(countries)), **model))
    out = pd.DataFrame(rows)
    return adjust(out, "family")
