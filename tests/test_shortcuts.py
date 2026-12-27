import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from prepare_phiusiil import EXCLUDED_SCORES
from shortcuts import GROUPS, OTHER, URL, by_match, experiment, score, shuffle_group, variants

COLUMNS = URL + GROUPS["combined"] + OTHER


class ShortcutTests(unittest.TestCase):
    def test_groups(self):
        choices = variants(COLUMNS)
        self.assertEqual(len(choices), 7)
        self.assertEqual(len(choices["url_only"]), 19)
        self.assertEqual(len(choices["without_combined"]), 39)
        for key, group in GROUPS.items():
            self.assertEqual(set(COLUMNS) - set(choices["without_" + key]), set(group))

    def test_unknown_numeric_column(self):
        with self.assertRaises(ValueError):
            variants(COLUMNS[:-1] + ["row_id"])

    def test_joint_shuffle_preserves_pairs_and_index(self):
        x = pd.DataFrame({"a": [1, 2], "b": [10, 20], "c": [5, 6]}, index=[4, 8])
        out = shuffle_group(x, ["a", "b"], [1, 0])
        self.assertEqual(out.loc[4].tolist(), [2, 20, 5])
        self.assertEqual(x.loc[4].tolist(), [1, 10, 5])
        self.assertEqual(out.index.tolist(), [4, 8])

    def test_match_subsets_use_row_positions(self):
        y = pd.Series([0, 1, 1, 0], index=[19, 6, 2, 13])
        prob = np.array([.1, .5, .4, .6])
        out = by_match(y, prob >= .5, prob, np.array([True, True, False, False]))
        self.assertEqual(out["matched"]["f1"], 1.)
        self.assertEqual(out["unmatched"]["f1"], 0.)

    def test_f1(self):
        self.assertEqual(score([0, 0], np.array([False, False])), 0)
        self.assertEqual(score([1, 0, 1], np.array([True, True, False])), .5)

    def test_reject_zero_permutations(self):
        with self.assertRaises(ValueError):
            experiment(None, repeats=0)

    def test_same_split_after_features_removed(self):
        seen = []

        class Recorder(LogisticRegression):
            def fit(self, x, y):
                seen.append(tuple(x.index))
                return super().fit(x, y)

        df = pd.DataFrame(0, index=range(100), columns=COLUMNS + EXCLUDED_SCORES)
        df["Domain"] = [f"example{i}.invalid" for i in df.index]
        df["URL"] = "https://" + df.Domain
        df["NoOfImage"] = df.index
        df["label"] = df.index % 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            df.to_csv(path, index=False)
            with patch("shortcuts.models", lambda seed: [("test", Recorder())]), redirect_stdout(io.StringIO()):
                result = experiment(path, repeats=2)
        profile = result["training_profile"]
        self.assertEqual(sum(x["NoOfImage"]["observed"] for x in profile.values()), 75)
        self.assertEqual(len(seen), 7)
        self.assertEqual(len(set(seen)), 1)
        cases = result["experiments"]
        self.assertEqual(cases["full"]["test_rows_matching_training_features"], 0)
        self.assertEqual(cases["url_only"]["test_rows_matching_training_features"], 25)
        self.assertEqual(len(cases["full"]["models"]["test"]["permutation"]["links"]["drops_pp"]), 2)
