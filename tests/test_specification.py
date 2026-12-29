"""Check the clock and outcome definitions without any study data."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT/"config"/(name+".json")).read_text(encoding="utf-8"))


class SpecificationTests(unittest.TestCase):
    def test_domains_and_task_counts(self):
        spec = config("clock")
        self.assertEqual(len(spec["domains"]), 7)
        self.assertEqual(sorted(sum(spec["domains"].values(), [])), sorted(spec["predictors"]))
        tasks = {spec["measures"][k]["task"] for k in spec["predictors"]}
        self.assertEqual(len(tasks-set(spec["excluded_from_eligibility"])), 12)
        self.assertEqual(spec["min_tasks"], 9)

    def test_target_families(self):
        plan = config("targets")
        self.assertEqual(len({(m["dx"], m["variable"]) for m in plan}), 182)
        self.assertEqual(set(config("labels")), {m["variable"] for m in plan})
        self.assertEqual(sum(m["block"] == "epigenetic" for m in plan), 69)
        self.assertEqual(sum(m["block"] == "plasma" for m in plan), 21)
        plan = config("figure6")
        self.assertEqual(len(plan), 28)
        self.assertEqual(len({m["family"] for m in plan if m["key"] != "BBAG"}), 6)
        self.assertEqual(len(config("paired_seeds")), 116)

    def test_clock_dictionary_follows_model_input_order(self):
        spec = config("clock")
        rows = []
        for line in (ROOT/"docs"/"clock.md").read_text(encoding="utf-8").splitlines():
            cells = [s.strip() for s in line.strip("|").split("|")]
            if cells[0].isdigit():
                rows.append(cells)
        self.assertEqual(len(rows), 17)
        self.assertEqual(len(spec["measures"]), 79)
        self.assertEqual(spec["seed"], spec["xgboost"]["random_state"])
        self.assertEqual(sum(d != 0 for d in spec["monotone"]), 7)
        direction = {-1: "Nonincreasing", 0: "Unconstrained", 1: "Nondecreasing"}
        for i, (order, key, domain, constraint, weight) in enumerate(rows):
            self.assertEqual(int(order), i + 1)
            self.assertEqual(key.strip(chr(96)), spec["predictors"][i])
            self.assertIn(spec["predictors"][i], spec["domains"][domain])
            self.assertEqual(constraint, direction[spec["monotone"][i]])
            self.assertEqual(float(weight), spec["weights"][i])
