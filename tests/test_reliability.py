import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reliability import experiment, f1, host_counts, paired_bootstrap, summarize


class ReliabilityTests(unittest.TestCase):
    def test_f1_and_zero_denominator(self):
        np.testing.assert_allclose(f1([[7, 1, 3, 2], [4, 0, 0, 0]]), [.5, 0])

    def test_host_rows_stay_together(self):
        counts = host_counts([0, 1, 0, 1], ["a", "a", "b", "b"],
                             {"m": [1, 1, 0, 0]})
        np.testing.assert_array_equal(counts, [[0, 1, 0, 1], [1, 0, 1, 0]])
        draws = paired_bootstrap(counts, 500, 7)
        np.testing.assert_allclose(np.unique(draws), [0, .5, 2/3])

    def test_paired_sampling_is_reproducible(self):
        counts = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0]])
        joint = np.hstack([counts, counts])
        a = paired_bootstrap(joint, 123, 5)
        np.testing.assert_array_equal(a, paired_bootstrap(joint, 123, 5))
        np.testing.assert_array_equal(a[:, 0], a[:, 1])
        self.assertGreater(a.std(), 0)

    def test_reference_and_seed_variation_are_separate(self):
        target = pd.DataFrame(dict(label=[0, 1, 1], domain=["a", "b", "c"]))
        runs = [(s, {"M · baseline": [0, 0, 0], "M · weighted": pred}, {})
                for s, pred in [(42, [0, 1, 1]), (43, [0, 0, 0])]]
        result = summarize(target, runs, 200, 10)
        self.assertEqual(result["weighted_minus_baseline"]["M"]["reference_delta"], 1)
        self.assertEqual(result["f1"]["M · weighted"]["mean"], .5)
        self.assertEqual(result["f1"]["M · weighted"]["max_changed"], 2)
        self.assertAlmostEqual(result["f1"]["M · weighted"]["sd"], .5 ** .5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            experiment(None, None, [42, 42], 200)
        with self.assertRaises(ValueError):
            host_counts([1, 0], ["a", "a"], {"m": [0, 1]})

    def test_offline_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.csv", Path(tmp)/"b.csv"
            for path, column, prefix in [(a, "URL", "a"), (b, "url", "long-example")]:
                pd.DataFrame({column: [f"https://{prefix}{i}.invalid" for i in range(8)],
                              "label": [0, 1]*4}).to_csv(path, index=False)
            out = experiment(a, b, [42, 43], 100)
            self.assertEqual(len(out["evaluations"]), 4)
            self.assertNotIn(".invalid", json.dumps(out, allow_nan=False))
            for item in out["evaluations"]:
                self.assertEqual(len(item["runs"]), 2)
                self.assertEqual(len(item["f1"]), 4)
                self.assertEqual(item["split"]["remaining_exact_host_overlap"], 0)
