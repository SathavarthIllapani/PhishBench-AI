import unittest
import pandas as pd
from cross_dataset import measure, clean, split_external, FEATURE_NAMES

class CrossDatasetTests(unittest.TestCase):
    def test_measurement_schema(self):
        host,v=measure("https://Example.invalid/path")
        self.assertEqual(host,"example.invalid")
        self.assertEqual(len(v),len(FEATURE_NAMES))
    def test_label_encoding_and_duplicates(self):
        a=pd.DataFrame({"URL":["https://a.invalid","https://a.invalid","https://b.invalid"],"label":[0,0,1]})
        b=pd.DataFrame({"url":["https://a.invalid","https://b.invalid"],"label":[1,0]})
        x,audit=clean(a,"URL",0);y,_=clean(b,"url",1)
        self.assertEqual(x.label.tolist(),y.label.tolist())
        self.assertEqual(audit["exact_url_duplicates_removed"],1)
    def test_overlap_purge(self):
        a=pd.DataFrame({"URL":["https://example.invalid/a","https://x.invalid/example","https://different-length-site.invalid/b","http://a-long-different-host.invalid/foo"],"label":[0,1,0,1]})
        b=pd.DataFrame({"url":["https://example.invalid/b","http://very-long-target-domain.invalid/different-path"],"label":[1,0]})
        A,_=clean(a,"URL",0);B,_=clean(b,"url",1)
        _,_,_,_,stats=split_external(A,B)
        self.assertGreaterEqual(stats["source_exact_host_overlapping_rows"],1)
        self.assertEqual(stats["remaining_exact_host_overlap"],0)
        self.assertEqual(stats["remaining_feature_fingerprint_overlap"],0)
        self.assertEqual(stats["remaining_exact_url_overlap"],0)
    def test_host_only_retains_equal_measurements(self):
        A,_=clean(pd.DataFrame({"URL":["https://abc.invalid/a","http://much-longer-site.invalid/a","https://other-source.invalid/path"],"label":[0,1,0]}),"URL",0)
        B,_=clean(pd.DataFrame({"url":["https://xyz.invalid/b","http://long-target-address.invalid/another"],"label":[1,0]}),"url",1)
        _,_,_,_,info=split_external(A,B,"host-only")
        self.assertGreater(info["remaining_feature_fingerprint_overlap"],0)
        self.assertEqual(info["remaining_exact_host_overlap"],0)

if __name__=="__main__":unittest.main()
