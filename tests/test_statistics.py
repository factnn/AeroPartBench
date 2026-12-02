"""Analytical checks for pairing and the two reported interval definitions."""
import unittest

import numpy as np

from aeropartbench.statistics import contrast, paired_group_bootstrap


class StatisticsTests(unittest.TestCase):
    def test_paired_constant_difference(self):
        right = np.array([3., 7., 20., 50.])
        values = np.stack([right - 2, right], axis=1)[:, :, None]
        boot = paired_group_bootstrap(values, ["E", "E", "F", "F"], reps=600, seed=17)
        result = contrast(values, boot, 0, 1, 0)
        self.assertAlmostEqual(result["ci_low"], -2.)
        self.assertAlmostEqual(result["ci_high"], -2.)
        self.assertEqual(result["fraction_cases_lower"], 1.)
        # Resampling arms independently would destroy this exact interval.
        self.assertGreater(np.std(boot[:, 0, 0]), 0.)

    def test_ratio_interval_has_analytical_answer(self):
        right = np.array([3., 7., 20., 50.])
        values = np.stack([right * .8, right], axis=1)[:, :, None]
        boot = paired_group_bootstrap(values, ["E", "E", "F", "F"], reps=600, seed=17)
        result = contrast(values, boot, 0, 1, 0, ratio_interval=True)
        for key in ("change_percent", "ci_low_percent", "ci_high_percent"):
            self.assertAlmostEqual(result[key], -20.)
        absolute = contrast(values, boot, 0, 1, 0)
        self.assertLess(absolute["ci_low"], absolute["ci_high"])

    def test_nonfinite_or_unpaired_inputs_fail(self):
        with self.assertRaises(ValueError):
            paired_group_bootstrap(np.ones((3, 2, 1)), ["E", "F"], reps=10)
        with self.assertRaises(ValueError):
            paired_group_bootstrap(np.full((3, 2, 1), np.nan), ["E"] * 3, reps=10)


if __name__ == "__main__":
    unittest.main()
