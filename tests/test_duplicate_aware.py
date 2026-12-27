import unittest
import numpy as np
import pandas as pd
from duplicate_aware import connected_components,hash_features,prepare_components

class DuplicateAwareTests(unittest.TestCase):
    def test_transitive_components(self):
        groups=pd.Series(["a","a","b","b","c","d"])
        hashes=pd.Series([10,11,11,12,12,99])
        c=connected_components(groups,hashes)
        self.assertEqual(c.iloc[:5].nunique(),1)
        self.assertNotEqual(c.iloc[0],c.iloc[5])
    def test_signed_zero(self):
        h=hash_features(pd.DataFrame({"value":[0.,-0.]}))
        self.assertEqual(h.iloc[0],h.iloc[1])
    def test_split_disjoint(self):
        n=120
        data=pd.DataFrame({"measurement":np.tile(np.arange(60),2),
            "aux":np.tile(np.arange(60)%7,2),
            "label":np.tile(np.arange(60)%2,2),
            "group":[f"g{i}" for i in range(n)]})
        out,audit=prepare_components(data)
        self.assertEqual(audit["exact_domain_overlap"],0)
        self.assertEqual(audit["test_feature_hashes_matching_train_rows"],0)
        self.assertEqual(audit["component_count"],60)
        self.assertEqual(len(out),n)

if __name__=="__main__":unittest.main()
