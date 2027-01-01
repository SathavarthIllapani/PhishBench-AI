import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mitigation import SCHEMES, sample_weights, weight_audit, evaluate, fit_model
from cross_dataset import FEATURE_NAMES


class MitigationTests(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,0,0,0,1,1])
        self.g=np.array(["a","a","a","b","a","c"])

    def test_uniform_and_class_weights(self):
        np.testing.assert_array_equal(sample_weights(self.y,self.g,"uniform"),np.ones(6))
        w=sample_weights(self.y,self.g,"class-balanced")
        np.testing.assert_allclose(w,[.75,.75,.75,.75,1.5,1.5])

    def test_component_class_mass(self):
        w=sample_weights(self.y,self.g,"component-balanced")
        self.assertAlmostEqual(w[:3].sum(),w[3])
        self.assertAlmostEqual(w[4],w[5])
        self.assertAlmostEqual(w[self.y==0].sum(),4)
        self.assertAlmostEqual(w[self.y==1].sum(),2)
        b=sample_weights(self.y,self.g,"component+class-balanced")
        self.assertAlmostEqual(b[self.y==0].sum(),3)
        self.assertAlmostEqual(b[self.y==1].sum(),3)
        self.assertAlmostEqual(b[:3].sum(),b[3])
        self.assertAlmostEqual(b.mean(),1)

    def test_weight_audit(self):
        w=sample_weights(self.y,self.g,"uniform")
        r=weight_audit(self.y,self.g,w)
        self.assertAlmostEqual(r["effective_sample_size"],6)
        self.assertAlmostEqual(r["largest_component_weight_share"],4/6)
        self.assertEqual(r["components_with_phishing"],2)
        b=sample_weights(self.y,self.g,"component+class-balanced")
        self.assertLess(weight_audit(self.y,self.g,b)["effective_sample_size"],6)

    def test_invalid(self):
        for args in [(self.y,self.g,"bad"),(self.y,self.g[:2],"uniform"),
                     ([0,0],["a","b"],"uniform"),([0,1],["a",None],"uniform")]:
            with self.assertRaises(ValueError):sample_weights(*args)

    def test_weights_pass_only_to_final_estimator(self):
        x=np.arange(6).reshape(-1,1)
        model=make_pipeline(StandardScaler(),LogisticRegression())
        fit_model(model,x,self.y,sample_weights(self.y,self.g,"component-balanced"))
        self.assertAlmostEqual(model.named_steps["standardscaler"].mean_[0],2.5)

    def test_matched_offline_evaluation(self):
        x=pd.DataFrame(np.arange(60,dtype=float).reshape(6,10),columns=FEATURE_NAMES)
        y=pd.Series(self.y)
        hosts=pd.Series(self.g)
        t=x.copy();t.index=range(10,16)
        truth=pd.Series(self.y,index=t.index)
        th=pd.Series(["x","x","y","y","z","z"],index=t.index)
        def factory(*args):
            yield "LR",make_pipeline(StandardScaler(),LogisticRegression())
        r=evaluate(x,y,hosts,t,truth,th,bootstraps=100,factory=factory)
        self.assertEqual(len(r["models"]),4)
        self.assertEqual(len(r["paired_component_effects"]),2)
        self.assertEqual(set(r["weighting"]),set(SCHEMES))
        for m in r["models"]:
            self.assertEqual(sum(m["confusion"].values()),len(t))

    def test_alignment(self):
        x=pd.DataFrame(np.zeros((6,10)),columns=FEATURE_NAMES)
        y=pd.Series(self.y)
        with self.assertRaises(ValueError):
            evaluate(x,y,pd.Series(self.g,index=range(1,7)),x,y,pd.Series(self.g),bootstraps=100)


if __name__=="__main__":
    unittest.main()
