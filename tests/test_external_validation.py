import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from cross_dataset import clean,FEATURE_NAMES
from domain_overlap import SuffixList
from external_validation import (normalize_target,pool_sources,target_masks,score,
    cluster_intervals,fit_sources,evaluate,verify,file_hash,SUBSETS)


def frame(urls,labels):
    return clean(pd.DataFrame({"url":urls,"label":labels}),"url",1)[0]


class ExternalValidationTests(unittest.TestCase):
    def setUp(self):
        self.psl=SuffixList(["com","org","net"])
        self.A=frame(["https://a.example.com","https://b.example.com/abcdefgh012345678901234567890123456789",
                      "https://different.org/a"],[0,1,1])
        self.B=frame(["https://a.example.com","https://second.net/s","https://other.org/short"],[0,1,0])
        self.T=frame(["https://c.example.com","https://target.org/abcdefgh012345678901234567890123456789",
                      "https://heldout.net/xyz","https://new.org/other-long/path","https://longername.com/ab"],[0,1,0,1,0])

    def test_semantic_mapping(self):
        raw=pd.DataFrame({"URL":["https://example.com","https://example.org/a"],"Label":["legitimate","phish"]})
        data,audit=normalize_target(raw,expected={0:1,1:1})
        self.assertEqual(data.label.tolist(),[0,1])
        self.assertIn("semantic",audit["mapping_method"])

    def test_count_mapping_and_wrong_totals(self):
        raw=pd.DataFrame({"url":["https://a.com","https://b.com","https://c.com"],"type":[1,1,0]})
        data,audit=normalize_target(raw,expected={0:2,1:1})
        self.assertEqual(data.label.tolist(),[0,0,1])
        self.assertIn("published",audit["mapping_method"])
        with self.assertRaises(ValueError): normalize_target(raw,expected={0:5,1:4})

    def test_missing_or_ambiguous_labels(self):
        raw=pd.DataFrame({"url":["https://a.com","https://b.com"],"label":["foo","bar"]})
        with self.assertRaises(ValueError): normalize_target(raw,expected={0:1,1:1})
        raw["class"]=raw.label
        with self.assertRaises(ValueError): normalize_target(raw,expected={0:1,1:1})

    def test_pool_dedup_and_conflict(self):
        distinct,audit=pool_sources(self.A,self.B)
        self.assertEqual(audit["equivalent_url_rows_removed"],1)
        self.assertEqual(len(distinct),5)
        B=self.B.copy();B.loc[0,"label"]=1
        distinct,audit=pool_sources(self.A,B)
        self.assertEqual(audit["conflicting_url_rows_removed"],2)
        self.assertNotIn("https://a.example.com",distinct.url.tolist())

    def test_masks_nested_and_label_independent(self):
        masks,keys,diag,_=target_masks(self.A,self.B,self.T,self.psl)
        self.assertTrue(masks["full"].all())
        self.assertFalse(masks["registrable"][0])
        self.assertFalse(masks["registrable-near"][1])
        self.assertEqual(diag["registrable-near"]["detected_links_crossing_source_subset"],0)
        self.assertEqual(diag["registrable-near-feature"]["feature_overlapping_rows"],0)
        flipped=self.T.copy();flipped.label=1-flipped.label
        masks2,*_=target_masks(self.A,self.B,flipped,self.psl)
        for name in SUBSETS:np.testing.assert_array_equal(masks[name],masks2[name])
        for a,b in zip(SUBSETS,SUBSETS[1:]): self.assertFalse(np.any(masks[b]&~masks[a]))

    def test_score_empty_one_class_and_brier(self):
        self.assertIsNone(score(np.array([]),np.array([]),np.array([]))["metrics"])
        self.assertIsNone(score(np.array([1]),np.array([.7]),np.array(["k"]))["metrics"])
        report=score(np.array([0,1]),np.array([.2,.8]),np.array(["a","b"]),20)
        self.assertAlmostEqual(report["metrics"]["brier_score"],.04)
        self.assertEqual(report["metrics"]["f1"],1)

    def test_bootstrap_reproducible(self):
        y=np.array([0,0,1,1]); pred=np.array([0,1,0,1],dtype=bool); keys=np.array(["a","a","b","c"])
        a=cluster_intervals(y,pred,keys,100)
        self.assertEqual(a,cluster_intervals(y,pred,keys,100))
        self.assertEqual(a["clusters"],3)
        self.assertLessEqual(a["metrics"]["balanced_accuracy"]["valid_draws"],100)

    def test_complete_pipeline_uses_source_only(self):
        calls=[]
        class RecordingDummy(DummyClassifier):
            def fit(self,X,y,sample_weight=None):
                calls.append((len(X),list(X.columns)))
                return super().fit(X,y,sample_weight=sample_weight)
        data={"PhiUSIIL":self.A,"URL-Phish":self.B}
        fitted,_=fit_sources(data,lambda seed:[("dummy",RecordingDummy(strategy="prior"))])
        self.assertEqual([c[0] for c in calls],[3,3,5])
        for _,cols in calls:self.assertEqual(cols,list(FEATURE_NAMES))
        result=evaluate(data,self.T,fitted,self.psl,20)
        self.assertEqual(len(calls),3)
        self.assertEqual(result["subsets"]["full"]["rows"],len(self.T))
        self.assertEqual(set(result["models"]),{"PhiUSIIL","URL-Phish","Pooled"})
        json.dumps(result,allow_nan=False)

    def test_digest_rejects_modified_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.csv";p.write_bytes(b"example")
            digest=file_hash(p);self.assertEqual(verify(p,digest),digest)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):verify(p,digest)


if __name__=="__main__":
    unittest.main()
