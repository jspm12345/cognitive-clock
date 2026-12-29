"""Prepare the same cognitive and biological comparators used in the manuscript."""

import numpy as np

from .data import check, read_linked

BRAIN = ["BAG_structural", "BAG_funct"]
PLASMA = ["p-tau217", "p-tau181", "NfL", "GFAP"]
RATIO = "Aβ42/40"


def spline(age):
    """Restricted cubic age spline with knots at 40, 55, 70 and 85 years."""
    x = (age-65.)/10.
    a, b, c, d = (np.array([40., 55., 70., 85.])-65.)/10.
    cols = [np.ones(len(age)), x]
    for knot in (a, b):
        cols.append(np.maximum(x-knot, 0)**3 - (d-knot)/(d-c)*np.maximum(x-c, 0)**3
                    + (c-knot)/(d-c)*np.maximum(x-d, 0)**3)
    return np.column_stack(cols)


def age_residual(v, age, controls):
    ref = controls & np.isfinite(v)
    basis = spline(age)
    coef = np.linalg.lstsq(basis[ref], v[ref], rcond=None)[0]
    err = v-basis@coef
    return err/err[ref].std(ddof=1)


def cognition(data, people, fit, spec, final):
    cn = fit.eligible & (data.diagnosis == "CN")
    sign = np.array([1 if spec["measures"][key]["higher_is_worse"] else -1 for key in data.features])
    z = (final-final[cn].mean(axis=0))/final[cn].std(axis=0, ddof=1)*sign
    values = {"MMSE": 30-people["mmse"], "battery": z.mean(axis=1),
              "selected": z[:, data.indices(spec["predictors"])].mean(axis=1)}
    return {"CAG": fit.gap / fit.gap[cn].std(ddof=1),
            **{name: np.where(fit.eligible, age_residual(v, data.age, cn), np.nan)
               for name, v in values.items()}}


def biological(data, directory):
    """Build the paired-comparison panel before clock eligibility filtering."""
    panels = read_linked(directory, "panel")
    n = len(data.age)
    for key, count in (("epi", 23), ("brain", 2), ("brain_source", 2), ("plasma", 4)):
        check(panels[key].shape == (n, count), "Incorrect dimensions for "+key)
    names = panels["epi_names"].tolist()
    check(len(set(names)) == 23 and len(names) == 23, "Expected 23 epigenetic measures")
    y, source = {}, {}
    for j, name in enumerate(names):
        value = panels["epi"][:, j]
        sel = np.isfinite(value)
        slope, intercept = np.polyfit(data.age[sel], value[sel], 1)
        sign = -1 if name == "IntrinsicCapacity" else 1
        y[name] = sign*(value-slope*data.age-intercept)
    y["BBAG"] = panels["bbag"]
    for j, name in enumerate(BRAIN):
        y[name] = panels["brain"][:, j]
        source[name] = panels["brain_source"][:, j]
    for j, name in enumerate(PLASMA):
        marker = panels["plasma"][:, j]
        y[name] = np.log(np.where(marker > 0, marker, np.nan))
    # Supplied on the same oriented scale as the S2 predictor, without a log.
    y[RATIO] = panels["ratio"]
    return y, source
