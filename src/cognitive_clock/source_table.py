"""Table 1. Full source cohort except the analyzed CAG row. Use observed units."""

import numpy as np
import pandas as pd

from .clinical import GROUPS
from .comparators import BRAIN, PLASMA
from .data import check, read_linked

NPI = ["del", "hall", "agit", "depd", "anx", "elat", "apa", "disn", "irr", "mot", "nite", "app"]
CLINICAL = ["T_ADLQ_advanced", "T_ADLQ_instrumental", "T_ADLQ_basic", "GAD7"]
OTHER = ["BBAG_source", "AB40", "AB42", "AB42_40"]
GDS = [f"gds_{j}" for j in range(1, 16)]
PRESENCE = ["npi_"+k for k in NPI]
SEVERITY = ["npi_"+k+"sev" for k in NPI]
SOURCE_FIELDS = CLINICAL + OTHER + GDS + PRESENCE + SEVERITY


def npi_severity(presence, severity):
    """Require a valid response across all 12 domains. Unknown presence is missing."""
    check(presence.shape == severity.shape and presence.shape[1] == 12, "Expected 12 NPI domains")
    valid = (presence == 1) & np.isin(severity, [1, 2, 3])
    items = np.where(presence == 0, 0., np.where(valid, severity, np.nan))
    return items.sum(axis=1)


def table1(directory, data, people, fit):
    source = read_linked(directory, "source")
    panel = read_linked(directory, "panel")
    n = len(data.age)
    check(all(source[k].shape == (n,) for k in SOURCE_FIELDS), "Invalid descriptive file")

    def columns(keys):
        return np.column_stack([source[k] for k in keys])

    gds = columns(GDS)
    values = {"age": data.age, "education": people["education"], "MMSE": people["mmse"],
              "CDR_global": people["cdr_global"], **{k: source[k] for k in CLINICAL},
              "GDS15": np.where(np.isin(gds, [0, 1]), gds, np.nan).sum(axis=1),
              "NPI_Q": npi_severity(columns(PRESENCE), columns(SEVERITY)),
              "CAG": np.where(fit.analyzed, fit.gap, np.nan), "BBAG": source["BBAG_source"]}
    for j, key in enumerate(BRAIN):
        for label in ("IN", "OOS"):
            values[key+"_"+label] = np.where(panel["brain_source"][:, j] == label,
                                             panel["brain"][:, j], np.nan)
    for j, key in enumerate(PLASMA):
        values[key] = panel["plasma"][:, j]
    values.update({k: source[k] for k in OTHER[1:]})
    complete = np.isfinite(panel["epi"]).all(axis=1)
    for j, key in enumerate(panel["epi_names"]):
        values[key] = np.where(complete, panel["epi"][:, j], np.nan)

    events = {"women": np.where(np.isfinite(people["sex"]), people["sex"] == 1, np.nan)}
    events.update({country: data.country == country for country in np.unique(data.country)})
    records = []
    for group in ("Overall", *GROUPS):
        subset = np.ones(n, bool) if group == "Overall" else data.diagnosis == group
        for key, x in values.items():
            v = x[subset & np.isfinite(x)]
            if len(v):
                q1, med, q3 = np.quantile(v, [.25, .5, .75])
                records.append(dict(diagnosis=group, variable=key, total=subset.sum(), n=len(v),
                                    mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                                    minimum=v.min(), maximum=v.max(), q1=q1, median=med, q3=q3))
        for key, x in events.items():
            v = x[subset & np.isfinite(x)]
            if len(v):
                records.append(dict(diagnosis=group, variable=key, total=subset.sum(), n=len(v),
                                    count=int(v.sum()), percent=100*v.mean()))
    return pd.DataFrame(records)
