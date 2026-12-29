"""Fast tests with simulated observations only."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cognitive_clock.data import Cohort, ensure_outside, imputation_id
from cognitive_clock.demo import example
from cognitive_clock.imputation import cache, imputer_rows
from cognitive_clock.model import fit_clock, inspect_folds
from cognitive_clock.validation import assign_training_folds, test_rows


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.data, self.people, *_ = example(n=240)
        x = self.data.base_matrix(self.spec)
        self.complete = np.where(np.isnan(x), np.nanmedian(x, axis=0), x)
        self.matrices = [self.complete]*6

    def test_task_bundling_excludes_mini_sea(self):
        data = self.data
        data.observed[2] = np.nan
        data.unable[2] = False
        tasks = {}
        for k in self.spec["predictors"]:
            task = self.spec["measures"][k]["task"]
            tasks.setdefault(task, []).append(k)
        self.assertEqual(len(tasks), 13)
        data.observed[2, data.indices(tasks["mini_sea"])] = 1
        self.assertEqual(data.task_count(self.spec)[2], 0)
        for task in list(tasks)[:8]:
            data.observed[2, data.indices(tasks[task])] = 1
        self.assertEqual(data.task_count(self.spec)[2], 8)
        data.unable[2, data.indices(tasks[list(tasks)[8]])] = True
        self.assertEqual(data.task_count(self.spec)[2], 9)

    def test_worst_is_not_applied_to_ordinary_missingness(self):
        key = next(x for x, m in self.spec["measures"].items() if m["worst"] is not None)
        j = list(self.data.features).index(key)
        self.data.observed[:2, j] = np.nan
        self.data.unable[:2, j] = [True, False]
        filled = self.data.base_matrix(self.spec)
        self.assertEqual(filled[0, j], self.spec["measures"][key]["worst"])
        self.assertTrue(np.isnan(filled[1, j]))
        self.assertTrue(np.isnan(self.data.base_matrix(self.spec, False)[0, j]))

    def test_imputer_training_roles(self):
        d = self.data
        for f in range(5):
            tr = imputer_rows(d, f)
            self.assertFalse(np.any(d.fold[tr] == f))
            self.assertTrue(np.isin(np.flatnonzero(d.diagnosis != "CN"), tr).all())
            self.assertTrue(np.all(d.diagnosis[imputer_rows(d, f, False)] == "CN"))

    def test_stratification_and_no_test_leakage(self):
        d = self.data
        held = test_rows(d, .3, 7)
        self.assertTrue(np.array_equal(held, test_rows(d, .3, 7)))
        for dx in np.unique(d.diagnosis):
            for country in np.unique(d.country):
                k = (d.diagnosis == dx) & (d.country == country)
                self.assertEqual(int((k & held).sum()), round(.30*k.sum()))
        split = assign_training_folds(d, ~held, self.spec)
        for f in [0, 1, 2, 3, 4, None]:
            idx = imputer_rows(split, f, development=~held)
            self.assertFalse(held[idx].any())
        fit = fit_clock(split, self.spec, self.matrices, train_pool=~held, score_heldout=True)
        self.assertTrue(np.isfinite(fit.prediction[held & fit.eligible]).all())

    def test_post_fit_exclusions_and_calibration(self):
        d = self.data
        fit = fit_clock(d, self.spec, self.matrices)
        cn = fit.eligible & (d.diagnosis == "CN")
        self.assertLess(abs(fit.gap[cn].mean()), 1e-10)
        self.assertLess(abs(fit.gap[cn] @ d.age[cn]), 1e-8)
        self.assertTrue(np.isnan(fit.prediction[~fit.eligible]).all())
        self.assertTrue(np.isfinite(fit.contributions[cn]).all())
        self.assertTrue(np.isnan(fit.contributions[~cn]).all())
        self.assertFalse(fit.analyzed[0])
        self.assertTrue(fit.eligible[0])
        self.assertEqual(len(inspect_folds(d, fit, self.spec)), 17)
        d.excluded[:] = False
        other = fit_clock(d, self.spec, self.matrices, shap=False)
        np.testing.assert_array_equal(fit.gap, other.gap)
        self.assertTrue(other.analyzed[0])

    def test_synthetic_cache_contract(self):
        d = self.data
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            np.savez_compressed(p/"cohort.npz", **vars(d))
            reloaded = Cohort.read(p, self.spec)
            np.testing.assert_array_equal(reloaded.fold, d.fold)
            identity = hashlib.sha256((p/"cohort.npz").read_bytes()).hexdigest()
            np.savez_compressed(p/"imputed.npz", identity=identity, specification=imputation_id(self.spec),
                                folds=np.stack(self.matrices[:5]), final=self.complete, fold=d.fold)
            self.assertEqual(len(cache(d, self.spec, p)), 6)
            with self.assertRaisesRegex(ValueError, "scenario"):
                cache(d, self.spec, p, assign_worst=False)
            self.spec["imputation"]["max_iter"] += 1
            with self.assertRaisesRegex(ValueError, "imputer mismatch"):
                cache(d, self.spec, p)
            with (p/"cohort.npz").open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "cohort mismatch"):
                cache(d, self.spec, p)

    def test_input_validation(self):
        self.data.fold[0] = 17
        with self.assertRaisesRegex(ValueError, "folds differ"):
            self.data.validate(self.spec)
        with self.assertRaisesRegex(ValueError, "external"):
            ensure_outside(ROOT/"data")
