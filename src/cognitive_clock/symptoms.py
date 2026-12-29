"""Construction and audit of the three original NPI-Q factor scores."""

from inspect import signature
from unittest.mock import patch

import numpy as np
import pandas as pd

from .associations import Targets
from .clinical import GROUPS
from .data import check, read_linked
from .source_table import PRESENCE

ANCHORS = {"inhib": "npi_disn", "mood": "npi_depd", "psic": "npi_del"}


def orient(loadings, scores):
    """Rotate factor signs and label columns using the original symptom anchors."""
    strongest = np.argmax(np.abs(loadings), axis=0)
    sign = np.sign(loadings[strongest, np.arange(3)])
    row = [PRESENCE.index(anchor) for anchor in ANCHORS.values()]
    order = np.argmax(np.abs(loadings[row]), axis=1)
    check(len(set(order)) == 3 and np.all(sign != 0), "The factor anchors do not separate")
    return (loadings*sign)[:, order], (scores*sign)[:, order]


def derive(presence, dx):
    import factor_analyzer.factor_analyzer as efa
    from sklearn.utils import check_array

    check(presence.shape == (len(dx), 12) and np.isin(dx, GROUPS).all(), "Invalid factor input")
    complete = np.isin(presence, [0, 1]).all(axis=1)
    patient = complete & np.isin(dx, ["AD", "FTD"])
    check(patient.sum() > 12, "Insufficient complete patient records")

    # factor_analyzer 0.5.1 uses the former scikit-learn validation argument.
    # Adapt its local reference for this fit only. Keep finite-value validation.
    def compatible(*args, **kw):
        if "force_all_finite" in kw and "force_all_finite" not in signature(check_array).parameters:
            kw["ensure_all_finite"] = kw.pop("force_all_finite")
        return check_array(*args, **kw)

    with patch.object(efa, "check_array", compatible):
        model = efa.FactorAnalyzer(n_factors=3, rotation="promax", method="minres")
        model.fit(presence[patient])
        predicted = model.transform(presence[complete])
    loadings, estimated = orient(model.loadings_, predicted)
    scores = np.full((len(dx), 3), np.nan)
    scores[complete] = estimated
    return loadings, scores, int(patient.sum()), int(complete.sum())


def audit_factors(directory, data):
    """Cross-check against the canonical S2 exports without writing individual scores."""
    fields = read_linked(directory, "factors")
    loadings, scores, fitted, scored = derive(fields["presence"], fields["dx"])
    idx = fields["link"]
    ok = idx >= 0
    check(len(set(idx[ok])) == ok.sum() and (idx[ok] < len(data.age)).all(), "NPI linkage failed")
    aligned = np.full((len(data.age), 3), np.nan)
    aligned[idx[ok]] = scores[ok]
    targets = Targets.read(directory, data)
    checks = []
    for j, label in enumerate(ANCHORS):
        for group in GROUPS:
            target = targets.values(label, group)
            keep = np.isfinite(target)
            check(keep.any() and np.isfinite(aligned[keep, j]).all(), "Missing linked factor score")
            err = np.abs(target[keep]-aligned[keep, j])
            checks.append(dict(factor=label, diagnosis=group, fitted=fitted, scored=scored,
                               compared=keep.sum(), max_abs_difference=err.max()))
    table = pd.DataFrame(loadings, columns=list(ANCHORS))
    table.insert(0, "domain", PRESENCE)
    return table, pd.DataFrame(checks)
