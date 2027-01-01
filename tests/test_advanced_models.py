import importlib.util
import unittest
import numpy as np
import pandas as pd
from advanced_models import advanced_models, evaluate
from cross_dataset import FEATURE_NAMES


class AdvancedModelTests(unittest.TestCase):
    def data(self):
        X=pd.DataFrame(np.tile(np.arange(12)[:,None],(1,10)),columns=FEATURE_NAMES,dtype=float)
        y=pd.Series([0,0,0,0,0,0,0,0,1,1,1,1])
        return X,y

    def test_margin_threshold_and_auc(self):
        class Margin:
            def fit(self,X,y): return self
            def decision_function(self,X): return np.array([-2.,0.,1.,3.])
        X,y=self.data()
        out=evaluate(X,y,X.iloc[:4],pd.Series([0,0,1,1]),42,
                     factory=lambda *a:[("margin",Margin(),"margin",False)])[0]
        self.assertEqual(out["threshold"],0.)
        self.assertEqual(out["score_type"],"margin")
        self.assertEqual(out["confusion"],{"tn":1,"fp":1,"fn":0,"tp":2})
        self.assertEqual(out["roc_auc"],1.)

    def test_training_only_sample_weights(self):
        class Prob:
            def fit(self,X,y,sample_weight):
                self.weights=np.asarray(sample_weight)
                return self
            def predict_proba(self,X):
                return np.array([[.8,.2],[.2,.8]])
        X,y=self.data()
        model=Prob()
        out=evaluate(X,y,X.iloc[:2],pd.Series([0,1]),42,
                     factory=lambda *a:[("weighted",model,"probability",True)])[0]
        self.assertAlmostEqual(model.weights[:8].sum(),model.weights[8:].sum())
        self.assertEqual(out["threshold"],.5)
        self.assertEqual(out["f1"],1.)

    def test_invalid_score_type(self):
        class Stub:
            def fit(self,X,y):return self
        X,y=self.data()
        with self.assertRaises(ValueError):
            evaluate(X,y,X,y,42,factory=lambda *a:[("bad",Stub(),"bad",False)])

    @unittest.skipUnless(importlib.util.find_spec("xgboost"),"optional advanced dependency")
    def test_real_advanced_models(self):
        X,y=self.data()
        out=evaluate(X,y,X,y,42,components=4)
        self.assertEqual(len(out),4)
        for item in out:
            self.assertEqual(sum(item["confusion"].values()),len(X))
            self.assertTrue(0<=item["roc_auc"]<=1)

    @unittest.skipUnless(importlib.util.find_spec("xgboost"),"optional advanced dependency")
    def test_components_capped_and_invalid_rejected(self):
        model_list=list(advanced_models(42,12,128))
        self.assertEqual(model_list[1][1].named_steps["nystroem"].n_components,12)
        with self.assertRaises(ValueError):list(advanced_models(42,12,0))
