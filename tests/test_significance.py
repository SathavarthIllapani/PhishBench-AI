import unittest

import numpy as np

from significance import (balanced_accuracy, cluster_randomization, compare,
                          holm_adjust, paired_intervals)


class SignificanceTests(unittest.TestCase):
    def test_balanced_accuracy(self):
        self.assertAlmostEqual(float(balanced_accuracy([90, 10, 5, 5])), .7)
        self.assertTrue(np.isnan(balanced_accuracy([4, 0, 0, 0])))

    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm_adjust([.03, .001, .04, 1.]), [.09, .004, .09, 1.])
        with self.assertRaises(ValueError):
            holm_adjust([float("nan")])

    def test_all_equal_and_swapped_symmetry(self):
        a = np.tile([1, 0, 1, 0], (12, 1))
        b = np.tile([1, 0, 0, 1], (12, 1))
        self.assertEqual(cluster_randomization(a, a, 1000, 1), 1.)
        self.assertEqual(cluster_randomization(a, b, 1000, 1),
                         cluster_randomization(b, a, 1000, 1))
        self.assertLess(cluster_randomization(a, b, 1000, 1), .01)

    def test_host_swaps_not_row_swaps(self):
        # One host contains 100 disagreements: only two possible signs.
        a = np.array([[100, 0, 100, 0], [1, 0, 0, 1]])
        b = np.array([[100, 0, 0, 100], [1, 0, 0, 1]])
        self.assertEqual(cluster_randomization(a, b, 1000, 1), 1.)
        with self.assertRaises(ValueError):
            cluster_randomization(a, b+1, 100, 1)

    def test_joint_bootstrap_preserves_equal_predictions(self):
        c = np.array([[1,0,0,1]*2, [0,1,1,0]*2, [1,0,1,0]*2])
        ba, fs, skipped = paired_intervals(c, 100, 7)
        np.testing.assert_array_equal(ba[:,0],ba[:,1])
        np.testing.assert_array_equal(fs[:,0],fs[:,1])
        self.assertEqual(skipped,0)

    def test_compare_fully_paired(self):
        y = [0,1,0,1,0,1]
        h = ["a","a","b","b","c","c"]
        pred = {"same1":y, "same2":y, "other":[0,0,0,0,0,0]}
        r = compare(y,h,pred,100,100,4)
        self.assertEqual(r,compare(y,h,pred,100,100,4))
        self.assertEqual(r["hosts"],3)
        self.assertEqual(len(r["pairs"]),3)
        same = r["pairs"][0]
        self.assertEqual(same["p_raw"],1.)
        self.assertEqual(same["balanced_accuracy_ci95"],[0.,0.])
        self.assertAlmostEqual(r["pairs"][1]["balanced_accuracy_delta"],-.5)

    def test_invalid_alignment(self):
        with self.assertRaises(ValueError):
            compare([0,1],["a","b"],{"a":[0,1],"b":[1]},100,100)
        with self.assertRaises(ValueError):
            compare([0,1],["a","b"],{"a":[0,1],"b":[0,2]},100,100)


if __name__ == "__main__":
    unittest.main()
