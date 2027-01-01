import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from calibration import (calibration_split, evaluate, fit_sigmoid,
                         probability_audit, score_input)
from cross_dataset import FEATURE_NAMES


class CalibrationTests(unittest.TestCase):
    def fixture(self):
        x=pd.DataFrame(np.arange(40*10,dtype=float).reshape(40,10),columns=FEATURE_NAMES)
        y=pd.Series(np.tile([0,1],20),index=x.index)
        hosts=pd.Series(np.repeat([f"host{i}" for i in range(20)],2),index=x.index)
        # Join two hosts transitively with identical numeric rows.
        x.iloc[2]=x.iloc[0]
        return x,y,hosts

    def test_calibration_component_split(self):
        x,y,h=self.fixture()
        tr,ca,audit=calibration_split(x,y,h)
        self.assertEqual(len(tr)+len(ca),len(x))
        self.assertEqual(audit["shared_host_rows"],0)
        self.assertEqual(audit["shared_feature_rows"],0)
        self.assertFalse(set(h.iloc[tr])&set(h.iloc[ca]))
        self.assertEqual(set(y.iloc[ca]),{0,1})
        self.assertEqual(0 in tr,2 in tr)
        np.testing.assert_array_equal(tr,calibration_split(x,y,h)[0])

    def test_reject_unaligned(self):
        x,y,h=self.fixture()
        with self.assertRaises(ValueError):
            calibration_split(x,y.iloc[::-1],h)

    def test_perfect_probability_audit(self):
        r=probability_audit([0,1],[0.,1.])
        self.assertEqual(r["brier"],0.)
        self.assertEqual(r["ece"],0.)
        self.assertEqual(r["high_confidence"]["errors"],0)
        self.assertEqual(r["reliability_bins"][-1]["rows"],1)
        self.assertIsNone(r["reliability_bins"][3]["mean_probability"])

    def test_bad_calibration_and_no_high_confidence(self):
        r=probability_audit([0,1],[.8,.2])
        self.assertAlmostEqual(r["brier"],.64)
        self.assertAlmostEqual(r["ece"],.8)
        self.assertIsNone(r["high_confidence"]["error_rate"])
        self.assertEqual(r["high_confidence"]["rows"],0)

    def test_invalid_probabilities(self):
        for p in ([0.,1.1],[np.nan,.2],[0.]):
            with self.assertRaises(ValueError):
                probability_audit([0,1],p)

    def test_score_transform_and_margin_sigmoid(self):
        self.assertTrue(np.isfinite(score_input([0.,1.],"probability")).all())
        np.testing.assert_array_equal(score_input([-3.,2.],"margin").ravel(),[-3.,2.])
        cal=fit_sigmoid([-3.,-2.,2.,3.],[0,0,1,1],"margin")
        self.assertGreater(cal.predict_proba([[3.]])[0,1],.5)
        with self.assertRaises(ValueError):
            fit_sigmoid([0.,1.],[0,0],"probability")

    def test_source_only_fit_and_margin_not_probability(self):
        x,y,h=self.fixture()
        test=x.iloc[:4].copy()
        test.index=np.arange(100,104)
        truth=pd.Series([0,1,0,1],index=test.index)
        class Stub:
            def fit(self,X,Y,**kw):
                self.rows=set(X.index)
            def decision_function(self,X):
                return np.linspace(-2,2,len(X))
        model=Stub()
        recorded=[]
        def spy(scores,labels,kind):
            recorded.extend(labels.index)
            return fit_sigmoid(scores,labels,kind)
        with patch("calibration.fit_sigmoid",side_effect=spy):
            r=evaluate(x,y,h,test,truth,factory=lambda *a:[("margin",model,"margin",False)])
        self.assertFalse(set(recorded)&model.rows)
        self.assertFalse(set(recorded)&set(test.index))
        self.assertFalse(model.rows&set(test.index))
        self.assertIsNone(r["models"][0]["raw"])
        self.assertIn("raw_margin_classification",r["models"][0])


if __name__=="__main__":
    unittest.main()
