"""Synthetic tests of clinical scoring and group contrasts."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cognitive_clock.demo import example
from cognitive_clock.discrimination import conventional, paired_age_auc
from cognitive_clock.source_table import npi_severity
from cognitive_clock.strata import difference_by_sex, difference_by_country
from cognitive_clock.symptoms import orient


class ClinicalTests(unittest.TestCase):
    def test_presence_is_separate_from_severity(self):
        present = np.zeros((4, 12))
        present[1:, 0] = [1, 9, 1]
        raw = np.full(present.shape, np.nan)
        raw[1, 0] = 2
        raw[2, 0] = 3
        raw[3, 0] = 9
        np.testing.assert_equal(npi_severity(present, raw), [0., 2., np.nan, np.nan])

    def test_factor_orientation(self):
        weights = np.zeros((12, 3))
        weights[7, 1], weights[3, 2], weights[0, 0] = [-.9, .6, -.5]
        x, y = orient(weights, np.array([[2., 3., 4.]]))
        np.testing.assert_allclose(x[[7, 3, 0]], np.diag([.9, .6, .5]))
        np.testing.assert_allclose(y, [[-3., 4., -2.]])
        weights[3, 1] = 1.0
        with self.assertRaisesRegex(ValueError, "anchors"):
            orient(weights, y)

    def test_country_heterogeneity(self):
        rows = pd.DataFrame({"scenario": ["within_X", "within_Y", "omit_X"],
                             "variable": ["example"]*3, "dx": ["CN"]*3,
                             "beta": [1., 2., -100.], "se": [.5, .5, .2]})
        result = difference_by_country(rows).iloc[0]
        self.assertEqual(result.k_countries, 2)
        self.assertAlmostEqual(result.beta_fixed, 1.5)
        self.assertAlmostEqual(result.Q, 2.)
        self.assertAlmostEqual(result.I2, .5)

    def test_sex_contrast(self):
        t = pd.DataFrame(dict(scenario=["women", "men"], variable=["example"]*2,
                              dx=["AD"]*2, beta=[-2., 1.], se=[.3, .4]))
        r = difference_by_sex(t).iloc[0]
        self.assertAlmostEqual(r.z, -6.)
        self.assertEqual(r.p, r.q)

    def test_joint_age_support(self):
        age = np.tile(np.arange(40., 86.), 2)
        age[0] = 21.
        case = np.arange(len(age)) >= len(age)//2
        scores = np.column_stack([1.*case, 2.*case])
        p, n, ref = paired_age_auc(age, scores, case)
        # The 21-year-old reference lies outside the case range. All cases remain eligible.
        self.assertEqual((n, ref), (46, 45))
        np.testing.assert_allclose(p, 1.)

    def test_conventional_pairing(self):
        _, d, *_ = example(360)
        z = np.random.default_rng(2).normal(size=len(d.age))
        values = {label: z.copy() for label in ("CAG", "battery", "selected", "MMSE")}
        values["MMSE"][1] = np.nan
        table = conventional(d, values, np.ones(len(z), bool), 12)
        self.assertEqual(len(table), 9)
        np.testing.assert_allclose(table.delta, 0., atol=1e-12)
        np.testing.assert_allclose(table.q, 1.)
        self.assertEqual(table.loc[table.contrast == "AD_vs_CN", "n_cases"].nunique(), 1)

    def test_out_of_range_values_are_rejected(self):
        spec, cohort, *_ = example(120)
        cohort.observed[1, 0] = spec["measures"][cohort.features[0]]["bounds"][1] + 1
        with self.assertRaisesRegex(ValueError, "bounds"):
            cohort.validate(spec)
