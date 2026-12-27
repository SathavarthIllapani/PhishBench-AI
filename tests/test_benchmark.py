import unittest
import json
import numpy as np
import pandas as pd
from phishbench.benchmark import demo_data,prepare,split_data,metrics,run

class BenchmarkTests(unittest.TestCase):
    def test_deterministic_demo(self):
        pd.testing.assert_frame_equal(demo_data(500),demo_data(500))
    def test_source_holdout(self):
        X,y,m,_=prepare(demo_data(1200))
        tr,te,mode,_=split_data(X,y,m,"source","Collection C")
        self.assertEqual(set(m.iloc[te].source),{"Collection C"})
        self.assertFalse(set(m.iloc[tr].source)&set(m.iloc[te].source))
        self.assertFalse(set(m.iloc[tr].group)&set(m.iloc[te].group))
    def test_group_holdout(self):
        X,y,m,_=prepare(demo_data(1200))
        tr,te,*_=split_data(X,y,m,"group")
        self.assertFalse(set(m.iloc[tr].group)&set(m.iloc[te].group))
    def test_label_mapping_and_metadata_exclusion(self):
        df=demo_data(200).rename(columns={"label":"class"})
        df["class"]=1-df["class"]
        df["id"]=range(len(df))
        X,y,_,_=prepare(df,"class","0")
        self.assertNotIn("id",X.columns)
        self.assertNotIn("class",X.columns)
        self.assertEqual(y.tolist(),(1-df["class"]).tolist())
    def test_reject_wrong_labels(self):
        with self.assertRaises(ValueError): prepare(demo_data(100),"label","phishing")
    def test_reject_empty_features(self):
        with self.assertRaises(ValueError): prepare(pd.DataFrame({"label":[0,1]*20,"x":[np.nan]*40}))
    def test_metrics(self):
        m=metrics([0,0,1,1],[0,1,1,0],[.1,.6,.7,.2])
        self.assertEqual(m["confusion"],{"tn":1,"fp":1,"fn":1,"tp":1})
        self.assertEqual(m["f1"],.5)
        self.assertEqual(m["false_positive_rate"],.5)
    def test_full_report(self):
        report=run(demo_data(1000),mode="source",synthetic=True)
        self.assertTrue(report["synthetic"])
        self.assertEqual(len(report["models"]),4)
        self.assertEqual(report["audit"]["rows"],report["train"]["rows"]+report["test"]["rows"]+report["discarded_rows"])
        for m in report["models"]:
            self.assertEqual(sum(m["confusion"].values()),report["test"]["rows"])
        json.dumps(report,allow_nan=False)

if __name__=="__main__": unittest.main()
