"""Check the statistical conventions independently of the study data."""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cognitive_clock.associations import individual
from cognitive_clock.demo import example
from cognitive_clock.discrimination import common_support, placements, roc_points, two_sided
from cognitive_clock.imaging import area_table, imaging, map_stats, voxelwise
from cognitive_clock.incremental import classify, variance_models
from cognitive_clock.statistics import adjust, cliffs_delta, regression


class Statistics(unittest.TestCase):
    def test_cliff_ties_direction_and_swap(self):
        a, b = np.array([1., 1., 2.]), np.array([0., 1.])
        self.assertAlmostEqual(cliffs_delta(a, b), 4/6)
        self.assertAlmostEqual(cliffs_delta(a, b), -cliffs_delta(b, a))
        self.assertAlmostEqual(cliffs_delta(b, b), 0)

    def test_adjust_by_family_with_unavailable_tests(self):
        df = pd.DataFrame({"set": ["x", "x", "y", "y", "x"], "p": [.01, .03, .02, .05, np.nan]})
        q = adjust(df, "set").q
        np.testing.assert_allclose(q, [.02, .03, .04, .05, np.nan])

    def test_regression_matches_full_normal_equations(self):
        x, a, e = np.random.default_rng(14).normal(size=(3, 90))
        y = -.7*x+.3*a+e
        z = np.column_stack([np.ones(len(y)), a])
        model = regression(y, x, z)
        design = np.column_stack([z, x])
        inverse = np.linalg.inv(design.T@design)
        beta = inverse@design.T@y
        rss = np.sum((y-design@beta)**2)
        self.assertAlmostEqual(model["beta"], beta[-1])
        self.assertAlmostEqual(model["se"], np.sqrt(inverse[-1, -1]*rss/87))
        self.assertAlmostEqual(model["f2"], (model["beta"]/model["se"])**2/87)
        self.assertAlmostEqual(regression(y, x, np.column_stack([z, a]))["beta"], beta[-1])
        self.assertTrue(np.isnan(regression(y, a, z)["beta"]))

    def test_country_clustering_changes_precision(self):
        rng = np.random.default_rng(11)
        groups = np.repeat(np.arange(6), 24)
        x = rng.normal(size=6)[groups]
        y = 2*x+rng.normal(size=6)[groups]+rng.normal(size=len(x))
        z = np.ones((len(y), 1))
        ols, clustered = regression(y, x, z), regression(y, x, z, groups)
        self.assertAlmostEqual(ols["beta"], clustered["beta"])
        self.assertEqual(clustered["df"], 5)
        self.assertGreater(clustered["se"], ols["se"])
        with self.assertRaises(ValueError):
            regression(y, x, z, groups*0)

    def test_common_age_and_source_support(self):
        ages = np.array([20, 50, 48, 80, 45, 60, 45, 60])
        dx = np.array(["CN", "CN", "AD", "AD"]*2)
        scores = np.ones((len(dx), 1))
        k = common_support(ages, dx, scores, np.ones(len(dx), bool),
                           "AD_vs_CN", np.repeat(["x", "y"], 4))
        np.testing.assert_array_equal(k, [1, 2, 4, 5, 6, 7])

    def test_reference_placement_and_area(self):
        pos = np.array([False]*8+[True]*3)
        x = np.ones((len(pos), 1))
        y = np.r_[np.ones(8), 0., 1., 2.][:, None]
        placed = placements(x, y, pos, np.zeros(len(y)))[:, 0]
        np.testing.assert_allclose(placed, [0., .5, 1.])
        curve = roc_points(placed)
        self.assertAlmostEqual(np.trapezoid(curve.sensitivity, curve.fpr), .5)
        self.assertEqual(two_sided(np.ones(2000)), .0005)

    def test_biological_increment_vs_direct_regression(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(100, 3))
        z = np.column_stack([np.ones(100), rng.normal(size=100)])
        y = .7*x[:, 0]+.15*x[:, 1]+.4*z[:, 1]+rng.normal(size=100)
        separate, pairs = variance_models(y, x, z)
        pair = pairs[0]
        self.assertAlmostEqual(pair["inc_CAG"]+separate["R2_MMSE"], pair["R2_joint"])
        direct = regression(y, x[:, 0], np.column_stack([z, x[:, 1]]))
        self.assertAlmostEqual(direct["p"], pair["p_CAG"])
        self.assertAlmostEqual(direct["beta"]*x[:, 0].std()/y.std(), pair["b_CAG"])

    def test_comparison_thresholds_and_direction(self):
        df = pd.DataFrame(dict(diagnosis="AD", comparator="MMSE", family="test",
                               p_CAG=[.001, .03, .7, .8, .9, .9], p_other=[.6]*6,
                               b_CAG=[.1]*6, b_other=[.1]*6))
        self.assertEqual(classify(df).code.tolist(), [2, 1, 0, 0, 0, 0])
        df.loc[0, "b_CAG"] = -.1
        self.assertEqual(classify(df).code.iloc[0], 0)
        df.loc[1, "p_other"] = .01
        self.assertEqual(classify(df).code.iloc[1], 0)

    def test_estimable_families(self):
        spec, data, people, targets, _ = example()
        y = np.random.default_rng(9).normal(size=len(data.age))
        res = individual(data, people, targets, y, ~data.excluded)
        self.assertEqual(len(res), 182)
        group = res[res.block == "BAG"]
        np.testing.assert_allclose(group.q, stats.false_discovery_control(group.p))
        self.assertEqual(len(group), 15)
        self.assertEqual(res.query("block=='clinical' and dx=='CN'").variable.tolist(), ["mmse_deficit"])

    def test_image_blocks_and_partial_eta(self):
        rng = np.random.default_rng(100)
        x = rng.normal(size=(60, 7))
        z = np.column_stack([np.ones(len(x)), rng.normal(size=len(x))])
        y = -2*x[:, 0]+rng.normal(size=len(x))
        info = voxelwise(x, y, z, block=3)
        for j in range(x.shape[1]):
            direct = regression(y, x[:, j], z)
            self.assertAlmostEqual(direct["beta"], info["beta"][j])
            self.assertAlmostEqual(direct["beta"]/direct["se"], info["t"][j])
        q, atrophy, eta = map_stats(info["t"], info["df"])
        self.assertTrue(atrophy[0])
        self.assertLess(q[0], .05)
        self.assertTrue(((eta >= 0) & (eta <= 1)).all())

    def test_empty_region_table_retains_csv_header(self):
        table = area_table([])
        self.assertEqual(table.to_csv(index=False).splitlines(),
                         ["region,label,AD,AD_L,AD_R,FTD,FTD_L,FTD_R"])

    def test_regions_with_atrophy_in_one_group(self):
        for dx, other in [("AD", "FTD"), ("FTD", "AD")]:
            with self.subTest(dx=dx):
                table = area_table([dict(region="Temporal", area="Test area", side="L",
                                         dx=dx, count_voxels=60)])
                self.assertEqual(table.loc[0, [dx, dx+"_L", dx+"_R"]].tolist(), [60, 60, 0])
                self.assertEqual(table.loc[0, [other, other+"_L", other+"_R"]].tolist(), [0, 0, 0])

    @unittest.skipUnless(find_spec("nibabel"), "Requires the optional MRI dependencies")
    def test_maps_without_negative_significant_voxels(self):
        import nibabel as nib
        rng = np.random.default_rng(123)
        n = 20
        data = SimpleNamespace(age=rng.normal(size=2*n), country=np.repeat("A", 2*n),
                               diagnosis=np.repeat(["AD", "FTD"], n))
        fit = SimpleNamespace(analyzed=np.ones(2*n, bool))
        people = dict(sex=np.tile([1, 2], n), site=np.repeat("A", 2*n),
                      education=rng.normal(size=2*n))
        mask = np.ones((2, 2, 2), bool)
        inputs = {"gm": dict(mask=mask, affine=np.eye(4))}
        for dx, t in [("AD", 0.), ("FTD", 10.)]:
            inputs["scans_"+dx] = dict(rows=np.flatnonzero(data.diagnosis == dx),
                                       tiv=rng.normal(size=n), quality=rng.normal(size=(n, 3)))
            inputs["maps_"+dx] = dict(t=np.full(mask.size, t), df=n-7)
        with (TemporaryDirectory() as out, warnings.catch_warnings(),
              patch("cognitive_clock.imaging.read_linked", side_effect=lambda _, key: inputs[key]),
              patch("cognitive_clock.imaging.atlas_grid", return_value=(np.zeros(mask.size, int), {}))):
            warnings.simplefilter("error", RuntimeWarning)
            overview, regions, _ = imaging(None, data, people, fit, out)
            self.assertEqual(overview.significant.tolist(), [0, mask.size])
            self.assertEqual(overview.atrophy.tolist(), [0, 0])
            self.assertTrue(overview.median_eta2.isna().all())
            self.assertTrue(regions.empty)
            for dx in ("AD", "FTD"):
                image = nib.load(Path(out)/f"t_atrophy_{dx}.nii.gz").get_fdata()
                np.testing.assert_array_equal(image, np.zeros(mask.shape))
                q = nib.load(Path(out)/f"q_{dx}.nii.gz").get_fdata()
                self.assertTrue(np.all(q == 1) if dx == "AD" else np.all(q < .05))
