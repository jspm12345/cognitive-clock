"""Synthetic packing and linkage tests. All files are temporary."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cognitive_clock.associations import Targets
from cognitive_clock.comparators import BRAIN, PLASMA, biological
from cognitive_clock.data import Cohort, participants, read_linked
from cognitive_clock.demo import example
from cognitive_clock.prepare import pack


class PackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source, self.output = [Path(temp.name)/s for s in ("exports", "input")]
        self.source.mkdir()
        self.spec, self.data, self.people, self.targets, _ = example(n=90)
        d, people = self.data, self.people
        self.key = np.array([f"{i:06d}" for i in range(len(d.age))])
        base = pd.DataFrame(d.observed, columns=d.features).assign(
            study_key=self.key, diagnosis=d.diagnosis, country=d.country, age=d.age,
            excluded=d.excluded.astype(int), sex=people["sex"], site=people["site"],
            education=people["education"], mmse=people["mmse"], cdr_global=0)
        for j, label in enumerate(("memory", "orientation", "judgment", "community", "home", "personal_care")):
            base[label] = people["cdr_items"][:, j]
        base.to_csv(self.source/"cohort.csv", index=False)
        self.unable = pd.DataFrame(d.unable.astype(int), columns=d.features).assign(study_key=self.key)
        self.unable.iloc[::-1].to_csv(self.source/"unable.csv", index=False)

    def test_round_trip_with_shuffled_keys(self):
        self.assertEqual(pack(self.source, self.output), len(self.key))
        d = Cohort.read(self.output, self.spec)
        p = participants(self.output, d)
        for key in vars(d):
            np.testing.assert_array_equal(getattr(d, key), getattr(self.data, key))
        for field in self.people:
            np.testing.assert_array_equal(p[field], self.people[field])
        for file in self.output.glob("*.npz"):
            with np.load(file, allow_pickle=False) as z:
                self.assertNotIn("study_key", z.files)
                for col in z.files:
                    self.assertFalse(z[col].dtype.hasobject)
        with self.assertRaisesRegex(ValueError, "empty"):
            pack(self.source, self.output)

    def test_bad_key(self):
        self.unable.loc[0, "study_key"] = "unmatched"
        self.unable.to_csv(self.source/"unable.csv", index=False)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            pack(self.source, self.output)

    def test_duplicate_key(self):
        self.unable.loc[0, "study_key"] = self.key[1]
        self.unable.to_csv(self.source/"unable.csv", index=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pack(self.source, self.output)

    def test_bad_inability(self):
        self.unable.iloc[0, 0] = 2
        self.unable.to_csv(self.source/"unable.csv", index=False)
        with self.assertRaisesRegex(ValueError, "binary"):
            pack(self.source, self.output)

    def test_linked_targets_and_panel(self):
        t = self.targets
        parts = []
        for j, m in enumerate(t.metadata):
            k = np.isfinite(t.predictor[:, j])
            parts.append(pd.DataFrame(dict(study_key=self.key[k], variable=m["variable"], dx=m["dx"],
                                           x=t.predictor[k, j], oos=0, reference_mean=t.scales[j, 0],
                                           reference_sd=t.scales[j, 1])))
        pd.concat(parts).iloc[::-1].to_csv(self.source/"targets.csv", index=False)
        pd.DataFrame(dict(country=["A"], family=["social"], indicator=["test"],
                          standardized_value=[0.0])).to_csv(self.source/"national.csv", index=False)
        panel = pd.DataFrame({"study_key": self.key, "BBAG": self.data.age-65, "oriented_ratio": -1.})
        for key in {m["variable"] for m in t.metadata if m["block"] == "epigenetic"}:
            panel[key] = self.data.age
        for key in BRAIN:
            panel[key], panel["source_"+key] = 1., "IN"
        for key in PLASMA:
            panel[key] = np.exp(2.)
        panel.iloc[::-1].to_csv(self.source/"panel.csv", index=False)
        pack(self.source, self.output)
        data = Cohort.read(self.output, self.spec)
        targets = Targets.read(self.output, data)
        np.testing.assert_array_equal(targets.predictor, t.predictor)
        y, origin = biological(data, self.output)
        np.testing.assert_array_equal(y["BBAG"], self.data.age-65)
        np.testing.assert_allclose(y[PLASMA[0]], 2.)
        self.assertTrue(np.all(origin[BRAIN[0]] == "IN"))
        with (self.output/"cohort.npz").open("ab") as handle:
            handle.write(b"invalidated")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            read_linked(self.output, "panel")

    def test_clock_only_pack_needs_no_outcomes(self):
        file = self.source/"cohort.csv"
        bare = pd.read_csv(file, dtype={"study_key": str}, float_precision="round_trip")
        bare[["study_key", "age", "country", "diagnosis", "excluded",
              *self.data.features]].to_csv(file, index=False)
        # Unrelated study files must stay unread and outside the packed clock input.
        (self.source/"panel.csv").write_text("unexpected\n", encoding="utf-8")
        n = pack(self.source, self.output, clock_only=True)
        self.assertEqual(n, len(self.key))
        self.assertEqual([f.name for f in self.output.iterdir()], ["cohort.npz"])
        result = Cohort.read(self.output, self.spec)
        for key in vars(self.data):
            np.testing.assert_array_equal(getattr(self.data, key), getattr(result, key))
