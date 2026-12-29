"""The clock and article use one set of age predictions and the same calibration."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cognitive_clock.cli import clock
from cognitive_clock.data import digest, imputation_id, load_config
from cognitive_clock.demo import example
from cognitive_clock.model import fit_clock


class StandaloneClockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.box = Path(tmp.name)
        self.source = self.box/"inputs"
        self.source.mkdir()
        self.cfg = load_config()
        _, self.data, *_ = example(210)
        # Use a fully observed synthetic matrix for eligible rows. A single
        # unavailable row illustrates missing predictions below eligibility.
        x = self.data.observed.copy()
        complete = np.where(np.isnan(x), np.nanmedian(x, axis=0), x)
        self.data.observed = complete.copy()
        self.data.unable[:] = False
        self.data.observed[1] = np.nan
        self.matrices = [complete] * 6
        np.savez_compressed(self.source/"cohort.npz", **vars(self.data))
        np.savez_compressed(self.source/"imputed.npz", identity=digest(self.source/"cohort.npz"),
                            specification=imputation_id(self.cfg), fold=self.data.fold,
                            folds=np.stack(self.matrices[:5]), final=complete)
        self.args = Namespace(input=self.source, output=self.box/"result", jobs=1,
                              keep_predictions=False, from_scratch=False)

    def run_clock(self):
        with contextlib.redirect_stdout(io.StringIO()):
            clock(self.args)

    def test_clock_does_not_write_individual_outputs_by_default(self):
        self.run_clock()
        self.assertEqual({p.name for p in self.args.output.iterdir()},
                         {"run.json", "flow.json", "clock_metrics.json"})
        info = json.loads((self.args.output/"run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["status"], "complete")
        self.assertTrue(info["cached_main"])
        self.assertEqual(info["model"], self.cfg["name"])
        with self.assertRaisesRegex(ValueError, "empty"):
            self.run_clock()

    def test_clock_scores_match_article_estimator(self):
        self.args.keep_predictions = True
        self.run_clock()
        direct = fit_clock(self.data, self.cfg, self.matrices)
        with np.load(self.args.output/"predictions.npz", allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), {"pred", "gap", "eligible", "analyzed"})
            np.testing.assert_array_equal(saved["pred"], direct.prediction)
            for field in ["gap", "eligible", "analyzed"]:
                np.testing.assert_array_equal(saved[field], getattr(direct, field))
            self.assertTrue(np.isnan(saved["pred"][1]))
            self.assertTrue(saved["eligible"][0])
            self.assertFalse(saved["analyzed"][0])
            flow = json.loads((self.args.output/"flow.json").read_text(encoding="utf-8"))
            trend = flow["intercept"] + flow["age_bias_slope"]*self.data.age
            np.testing.assert_allclose(saved["gap"], saved["pred"]-self.data.age-trend)

    def test_rejects_overlapping_paths(self):
        self.args.output = self.source/"results"
        with self.assertRaisesRegex(ValueError, "separate"):
            self.run_clock()
        self.assertFalse(self.args.output.exists())

    def test_rejects_empty_reference_fold_before_imputation(self):
        self.data.observed[self.data.fold == 0] = np.nan
        np.savez_compressed(self.source/"cohort.npz", **vars(self.data))
        with self.assertRaisesRegex(ValueError, "eligible CN"):
            self.run_clock()
