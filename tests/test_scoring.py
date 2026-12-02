"""Analytical and invariance checks; requires no CFD files or GPU."""
import unittest

import numpy as np

from aeropartbench import aggregate, score_case
from aeropartbench.api import dataset_config


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([[1., 0., .01, 0.]] * 4)
        self.pred = self.truth.copy()
        self.pred[:, 0] += [.2, -.08, .12, -.2]
        self.coords = np.array([[0., -.5, .2], [1., .5, .2], [.4, 0., .7], [.8, 0., .9]])
        self.normals = np.array([[1., 0., 0.]] * 4)
        self.area = np.ones(4)
        self.labels = np.array([1, 2, 3, 3])

    def score(self, **kwargs):
        args = dict(pred=self.pred, truth=self.truth, coords=self.coords,
                    normals=self.normals, area=self.area, part_id=self.labels, a_ref=2.)
        args.update(kwargs)
        return score_case(**args)

    def test_hand_computed_cancellation(self):
        r = self.score()
        for key, expected in (("G", 20.), ("B", 100.), ("W", 300.)):
            self.assertAlmostEqual(r[f"force.{key}_counts"], expected)
        self.assertAlmostEqual(r["glob.rmse_cp"], np.sqrt(.0252))
        self.assertAlmostEqual(r["force.absolute_drag_error_N"], 40.)
        self.assertAlmostEqual(r["roi.wheel.absolute_drag_error_N"], 120.)

    def test_perfect_prediction(self):
        r = self.score(pred=self.truth)
        for k in ("glob.E_cp", "glob.E_cf", "force.G_counts", "force.B_counts", "force.W_counts"):
            self.assertEqual(r[k], 0.)

    def test_units_and_area_ref_scaling(self):
        coef = self.score()
        pa = self.score(pred=self.pred * 1000, truth=self.truth * 1000, units="Pa")
        for key in ("glob.E_cp", "glob.E_cf", "force.G_counts", "force.B_counts", "force.W_counts"):
            self.assertAlmostEqual(coef[key], pa[key])
        scaled = self.score(a_ref=4.)
        self.assertAlmostEqual(scaled["force.B_counts"], coef["force.B_counts"] / 2)
        self.assertAlmostEqual(scaled["force.absolute_drag_error_N"], coef["force.absolute_drag_error_N"])

    def test_masked_nan_cannot_change_scores(self):
        r = self.score(mask=[True, True, True, False])
        self.pred[-1] = np.nan
        self.truth[-1] = np.nan
        r2 = self.score(mask=[True, True, True, False])
        for key in ("glob.E_cp", "glob.E_cf", "force.G_counts", "force.B_counts", "force.W_counts"):
            self.assertAlmostEqual(r[key], r2[key])

    def test_valid_nan_fails(self):
        self.pred[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite field"):
            self.score()

    def test_legacy_masked_matches_physical_removal(self):
        keep = np.array([True, True, True, False])
        # A finite excluded outlier must not affect any masked legacy channel.
        self.pred[-1] = [1e5, 2e4, -3e4, 4e4]
        masked = self.score(mask=keep)
        dropped = self.score(pred=self.pred[keep], truth=self.truth[keep],
                             coords=self.coords[keep], normals=self.normals[keep],
                             area=self.area[keep], part_id=self.labels[keep])
        for channel in ("flat", "p", "wss"):
            key = f"legacy.rel_l2_{channel}_masked"
            self.assertAlmostEqual(masked[key], dropped[key])
        self.assertGreater(masked["legacy.rel_l2_p"], 1000.)
        # Exclusion by caller is not a zero-area cell.
        self.assertEqual(masked["legacy.zero_area_share"], 0.)

    def test_legacy_masked_uses_geometry_validity(self):
        expected = self.score(mask=[True, True, True, False])
        self.pred[-1] = [1e5, 2e4, -3e4, 4e4]
        for field in ("coords", "normals", "area"):
            bad = getattr(self, field).copy()
            bad[-1] = np.nan
            actual = self.score(**{field: bad})
            for channel in ("flat", "p", "wss"):
                key = f"legacy.rel_l2_{channel}_masked"
                self.assertAlmostEqual(actual[key], expected[key])
        area = self.area.copy(); area[-1] = 0.
        self.assertEqual(self.score(area=area)["legacy.zero_area_share"], .25)

    def test_invalid_partition_and_normals_fail(self):
        for label in (0, 999, 1.5):
            labels = self.labels.copy().astype(float)
            labels[0] = label
            with self.assertRaises(ValueError):
                self.score(part_id=labels)
        with self.assertRaisesRegex(ValueError, "unit vectors"):
            self.score(normals=2 * self.normals)

    def test_zero_reference_is_undefined(self):
        r = self.score(truth=np.zeros_like(self.truth))
        self.assertTrue(np.isnan(r["glob.E_cp"]))
        a = aggregate([r])
        self.assertEqual(a["metrics"]["glob.E_cp"]["n_finite"], 0)
        self.assertTrue(np.isnan(a["metrics"]["glob.E_cp"]["mean"]))
        self.assertTrue(np.isnan(a["metrics"]["glob.E_cp"]["median"]))

    def test_partition_and_field_closure_both_datasets(self):
        rng = np.random.default_rng(77)
        for dataset in ("star", "ml"):
            cfg = dataset_config(dataset)
            labels = np.array([v for v in cfg["part_labels"]["ids"].values() if v])
            n = len(labels)
            coords = rng.random((n, 3))
            normals = rng.normal(size=(n, 3)); normals /= np.linalg.norm(normals, axis=1)[:, None]
            truth = rng.normal(size=(n, 4)); pred = truth + rng.normal(size=(n, 4)) * .1
            r = score_case(pred, truth, coords, normals, rng.random(n) + .1, labels, 2., dataset=dataset)
            self.assertAlmostEqual(sum(r[f"roi.{reg}.area_frac"] for reg in cfg["rois"]), 1.)
            self.assertAlmostEqual(sum(r[f"roi.{reg}.dCd_counts"] for reg in cfg["rois"]), r["force.dCd_counts"])
            for channel in ("cp", "cf"):
                terms = [r[f"roi.{reg}.area_frac"] * r[f"roi.{reg}.rmse_{channel}"]**2
                         for reg in cfg["rois"] if r[f"roi.{reg}.area_frac"] > 0]
                self.assertAlmostEqual(sum(terms), r[f"glob.rmse_{channel}"]**2)
            self.assertLessEqual(r["force.G_counts"], r["force.B_counts"] + 1e-9)
            self.assertLessEqual(r["force.B_counts"], r["force.W_counts"] + 1e-9)

    def test_cohort_is_not_silently_reduced(self):
        with self.assertRaises(ValueError):
            aggregate([])
        with self.assertRaises(ValueError):
            aggregate([self.score(), {"bad": 1}])
        r = self.score()
        a = aggregate([r, r])
        self.assertEqual(a["n_cases"], 2)
        self.assertAlmostEqual(a["metrics"]["force.B_counts"]["mean"], 100.)

    def test_mean_and_median_are_explicit(self):
        records = [self.score() for _ in range(3)]
        for record, value in zip(records, (1., 2., 9.)):
            record["roi.wheel.pressure_rmse_ratio"] = value
        metric = aggregate(records)["metrics"]["roi.wheel.pressure_rmse_ratio"]
        self.assertEqual(metric["mean"], 4.)
        self.assertEqual(metric["median"], 2.)


if __name__ == "__main__":
    unittest.main()
