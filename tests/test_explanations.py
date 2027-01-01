import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from cross_dataset import FEATURE_NAMES
from explanations import coalition_plan, compare_rank, exact_values, explain_panel, panels


class ExplanationTests(unittest.TestCase):
    def test_linear_exact_values(self):
        x=np.array([[4.,5.],[0.,1.]])
        bg=np.array([[0.,0.],[2.,2.]])
        w=np.array([2.,-3.])
        v,base,end=exact_values(lambda a: a@w+1,x,bg,batch=1)
        np.testing.assert_allclose(v,(x-bg.mean(axis=0))*w)
        np.testing.assert_allclose(base,0)
        np.testing.assert_allclose(base+v.sum(axis=1),end)

    def test_interaction_is_divided_equally(self):
        v,base,end=exact_values(lambda a:a[:,0]*a[:,1],[[2,3]],[[0,0]])
        np.testing.assert_allclose(v,[[3,3]])
        np.testing.assert_allclose(end,[6])
        np.testing.assert_allclose(base,[0])

    def test_dummy_feature(self):
        v,_,_=exact_values(lambda a:a[:,0],[[4,8,9]],[[0,1,2],[2,3,4]])
        np.testing.assert_allclose(v,[[3,0,0]],atol=1e-12)

    def test_invalid_inputs(self):
        for x,bg in [([[0,1]],[[0]]),([[np.nan]],[[0]]),([[0]],[])]:
            with self.assertRaises(ValueError):
                exact_values(lambda a:a[:,0],x,bg)
        with self.assertRaises(ValueError):
            coalition_plan(11)

    def test_common_panel_draws_are_reproducible_and_disjoint(self):
        a=pd.DataFrame(np.tile(np.arange(20)[:,None],(1,10)),columns=FEATURE_NAMES)
        data={"a":a,"b":a+100}
        p=panels(data,4,3)
        q=panels(data,4,3)
        for (s,x,bg),(t,xx,bb) in zip(p,q):
            self.assertEqual(s,t)
            np.testing.assert_array_equal(x,xx)
            np.testing.assert_array_equal(bg,bb)
            self.assertFalse(set(x[:,0])&set(bg[:,0]))
            self.assertEqual(x.shape,(8,10))
            self.assertEqual(bg.shape,(6,10))

    def test_actual_classifier_probability_additivity(self):
        rng=np.random.default_rng(5)
        X=rng.normal(size=(20,10))
        y=np.arange(20)%2
        m=LogisticRegression().fit(pd.DataFrame(X,columns=FEATURE_NAMES),y)
        r=explain_panel(m,X[:2],X[2:4])
        self.assertLess(r["max_additivity_error"],1e-10)
        self.assertLess(r["max_direct_prediction_error"],1e-10)
        self.assertEqual(len(r["features"]),10)

    def test_rank_comparison(self):
        a={"features":{k:{"mean_abs":i} for i,k in enumerate(FEATURE_NAMES)}}
        b={"features":{k:{"mean_abs":9-i} for i,k in enumerate(FEATURE_NAMES)}}
        r=compare_rank(a,b)
        self.assertAlmostEqual(r["spearman_descriptive"],-1)
        self.assertEqual(r["top3_shared"],0)
