"""Contracts for the numeric, study-internal input files."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]


def load_config(name="clock"):
    return json.loads((ROOT / "config" / (name + ".json")).read_text(encoding="utf-8"))


def imputation_id(spec):
    definition = {
        "version": 1, "measures": spec["measures"], "folds": spec["folds"],
        "seed": spec["seed"], "imputation": spec["imputation"],
    }
    encoded = json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(test, message):
    if not test:
        raise ValueError(message)


def save_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def ensure_outside(directory):
    """Participant-level inputs and all derived files stay outside the working tree."""
    directory = Path(directory).resolve()
    check(not directory.is_relative_to(ROOT.resolve()), "Use an external protected directory")
    return directory


def read_linked(directory, name):
    directory = Path(directory)
    with np.load(directory / (name+".npz"), allow_pickle=False) as src:
        check(str(src["identity"]) == digest(directory / "cohort.npz"), "File/cohort mismatch")
        return {k: src[k] for k in src.files if k != "identity"}


def participants(directory, data):
    people = read_linked(directory, "participants")
    n = len(data.age)
    for name in ("sex", "site", "education", "mmse", "cdr_global"):
        check(people[name].shape == (n,), f"Invalid participant field {name}")
    check(people["cdr_items"].shape == (n, 6), "Expected six CDR boxes")
    sex = people["sex"]
    check(np.all(np.isin(sex, [1., 2.]) | np.isnan(sex)), "Unexpected sex coding")
    return people


def make_folds(diagnosis, seed=42, n_splits=5):
    """Assign folds before imposing task availability. Patients get -1."""
    cn = np.flatnonzero(diagnosis == "CN")
    assignment = np.full(len(diagnosis), -1, dtype=int)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(cn)):
        assignment[cn[test]] = i
    return assignment


@dataclass
class Cohort:
    observed: np.ndarray
    unable: np.ndarray
    age: np.ndarray
    diagnosis: np.ndarray
    country: np.ndarray
    excluded: np.ndarray
    fold: np.ndarray
    features: np.ndarray

    @classmethod
    def read(cls, directory, spec):
        with np.load(Path(directory) / "cohort.npz", allow_pickle=False) as src:
            data = cls(**{k: src[k] for k in cls.__annotations__})
        data.validate(spec)
        return data

    def validate(self, spec):
        n = len(self.age)
        check(len(spec["predictors"]) == len(spec["weights"]) == len(spec["monotone"]) == 17
              and len(set(spec["predictors"])) == 17, "Invalid B01 specification")
        check(len(self.features) == 79, "Expected 79 measures")
        check(list(self.features) == list(spec["measures"]), "Invalid measure order")
        check(self.observed.shape == (n, len(self.features)), "Invalid matrix shape")
        check(self.unable.shape == self.observed.shape and self.unable.dtype == bool,
              "Invalid inability mask")
        check(all(v.shape == (n,) for v in (self.fold, self.age, self.country,
              self.diagnosis, self.excluded)), "Unaligned metadata")
        check(np.all(np.isin(self.diagnosis, ["CN", "AD", "FTD"])), "Unknown diagnosis")
        check(self.excluded.dtype == bool and np.all(self.diagnosis[self.excluded] == "CN"),
              "Post-fit exclusions must identify controls")
        check(np.all(self.country != "") and self.country.dtype.kind == "U", "Invalid country")
        check(np.isfinite(self.age).all() and not np.isinf(self.observed).any(),
              "Invalid numeric values")
        lower, upper = np.asarray([spec["measures"][k]["bounds"] for k in self.features]).T
        check(not ((self.observed < lower) | (self.observed > upper)).any(),
              "A cognitive score exceeds the configured bounds")
        check(np.isnan(self.observed[self.unable]).all(), "An observed score cannot be unavailable")
        check(np.array_equal(self.fold, make_folds(self.diagnosis, spec["seed"], spec["folds"])),
              "The recorded and reconstructed CN folds differ")

    def indices(self, subset):
        return np.asarray([self.features.tolist().index(k) for k in subset], dtype=int)

    def base_matrix(self, spec, assign_worst=True):
        x = self.observed.astype(float, copy=True)
        if assign_worst:
            for j, key in enumerate(self.features):
                worst = spec["measures"][key]["worst"]
                if worst is not None:
                    x[self.unable[:, j], j] = worst
        return x

    def task_count(self, spec):
        """Multiple endpoints from the same task count once. Mini-SEA is supplemental."""
        tasks = {}
        for k in spec["predictors"]:
            t = spec["measures"][k]["task"]
            if t not in spec["excluded_from_eligibility"]:
                tasks.setdefault(t, []).append(self.features.tolist().index(k))
        check(len(tasks) == 12, "Unexpected number of core tasks")
        available = np.isfinite(self.observed) | self.unable
        return np.column_stack([available[:, cols].any(axis=1) for cols in tasks.values()]).sum(axis=1)
