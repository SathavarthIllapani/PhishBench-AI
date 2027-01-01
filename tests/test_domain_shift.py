import unittest
import numpy as np
import pandas as pd
from cross_dataset import FEATURE_NAMES
from domain_shift import compare, describe, ks_distance, profile, scheme_profile


class DomainShiftTests(unittest.TestCase):
    def test_cdf_ties_and_symmetry(self):
        self.assertAlmostEqual(ks_distance([0,0,1,2], [0,1,1,2]), .25)
        self.assertAlmostEqual(ks_distance([0,1,1,2], [0,0,1,2]), .25)
        self.assertEqual(ks_distance([2,2],[2,2,2]),0)
        self.assertEqual(ks_distance([0,0],[1,1]),1)

    def test_reject_bad_sample(self):
        for a in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                ks_distance(a,[1])

    def test_descriptive_stats(self):
        d=describe([0,0,2,4])
        self.assertEqual(d["rows"],4)
        self.assertEqual(d["median"],1)
        self.assertEqual(d["zero_share"],.5)

    def test_label_direction_reversal(self):
        y=pd.Series([0,0,1,1])
        a=pd.DataFrame({k:[0,0,2,2] for k in FEATURE_NAMES})
        b=pd.DataFrame({k:[2,2,0,0] for k in FEATURE_NAMES})
        da, db=profile(a,y), profile(b,y)
        rows=compare(a,y,b,y,da,db)
        self.assertEqual(len(rows),10)
        for r in rows:
            self.assertEqual(r["ks_overall"],0)
            self.assertEqual(r["ks_legitimate"],1)
            self.assertEqual(r["ks_phishing"],1)
            self.assertEqual(r["auc_a"],1)
            self.assertEqual(r["auc_b"],0)
            self.assertTrue(r["direction_reversal"])
            self.assertTrue(r["reversal_both_at_least_005_from_chance"])

    def test_prior_changes_without_class_conditional_shift(self):
        a=pd.DataFrame({k:[0,0,0,2] for k in FEATURE_NAMES})
        b=pd.DataFrame({k:[0,2,2,2] for k in FEATURE_NAMES})
        ya=pd.Series([0,0,0,1])
        yb=pd.Series([0,1,1,1])
        for r in compare(a,ya,b,yb,profile(a,ya),profile(b,yb)):
            self.assertEqual(r["ks_overall"],.5)
            self.assertEqual(r["ks_legitimate"],0)
            self.assertEqual(r["ks_phishing"],0)

    def test_scheme_missing_is_distinguished_from_http(self):
        d=pd.DataFrame({"url":["example.invalid","http://example.invalid","HTTPS://example.invalid","ftp://example.invalid"],"label":[0,0,1,1]})
        p=scheme_profile(d)
        self.assertEqual(p["legitimate"]["no_scheme_delimiter"],1)
        self.assertEqual(p["legitimate"]["http"],1)
        self.assertEqual(p["phishing"]["https"],1)
        self.assertEqual(p["phishing"]["other_explicit"],1)

    def test_constant_feature_neutral(self):
        y=pd.Series([0,1])
        a=pd.DataFrame({k:[1,1] for k in FEATURE_NAMES})
        p=profile(a,y)
        self.assertEqual(p["features"][FEATURE_NAMES[0]]["raw_auc"],.5)
        self.assertFalse(compare(a,y,a,y,p,p)[0]["direction_reversal"])
        with self.assertRaises(ValueError):
            profile(a,[1,1])
