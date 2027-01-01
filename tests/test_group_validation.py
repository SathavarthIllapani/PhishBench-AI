import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from group_validation import evaluate, split_plan, summarize
from shortcuts import URL, GROUPS, OTHER


class GroupValidationTests(unittest.TestCase):
    def example(self):
        cols = URL + GROUPS["combined"] + OTHER
        X = pd.DataFrame(0., index=range(60), columns=cols)
        X[URL[0]] = np.arange(60) // 2
        X[OTHER[0]] = np.arange(60)
        domains = pd.Series(["d"+str(i//3) for i in range(60)])
        y = pd.Series(np.tile([0, 1], 30))
        return X, y, domains

    def test_folds_are_disjoint_and_cover_each_row_once(self):
        X, y, domains = self.example()
        for protocol in ["full", "address"]:
            groups, plan = split_plan(X, domains, 5, protocol)
            seen = []
            for tr, te in plan:
                self.assertFalse(set(groups.iloc[tr]) & set(groups.iloc[te]))
                self.assertFalse(set(domains.iloc[tr]) & set(domains.iloc[te]))
                if protocol == "address":
                    self.assertFalse(set(X[URL[0]].iloc[tr]) & set(X[URL[0]].iloc[te]))
                seen.extend(te)
            self.assertEqual(sorted(seen), list(range(len(X))))

    def test_empty_subset_has_no_rate(self):
        r = summarize(np.array([0, 1]), np.array([1, 1]), np.array([.7, .8]), np.array([False, False]))
        self.assertIsNone(r["familiar"]["false_alarm_rate"])
        self.assertEqual(r["unfamiliar"]["false_alarm_rate"], 1)
        self.assertEqual(r["all"]["legitimate"], 1)

    def test_no_legitimate_rows_has_no_rate(self):
        r = summarize(np.array([0, 1]), np.array([0, 1]), np.array([.1,.9]), np.array([False,True]))
        self.assertIsNone(r["familiar"]["false_alarm_rate"])

    def test_invalid_protocol(self):
        X, y, domains = self.example()
        with self.assertRaises(ValueError):
            split_plan(X, domains, 5, "unknown")

    def test_pooled_counts_and_strict_overlap(self):
        X, y, domains = self.example()
        r = evaluate(X, y, domains, folds=5,
                     model_factory=lambda seed: [("LR baseline", LogisticRegression())])
        for key, p in r.items():
            self.assertEqual(sum(f["test_rows"] for f in p["folds"]),60)
            pooled = p["pooled"]["LR baseline"]
            self.assertEqual(pooled["all"]["rows"], 60)
            self.assertEqual(pooled["familiar"]["rows"]+pooled["unfamiliar"]["rows"],60)
            if key=="address":
                self.assertEqual(pooled["familiar"]["rows"],0)
                self.assertTrue(all(f["address_overlap_rows"]==0 for f in p["folds"]))
