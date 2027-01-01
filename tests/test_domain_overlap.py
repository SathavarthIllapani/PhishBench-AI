import unittest
import numpy as np
import pandas as pd

from cross_dataset import FEATURE_NAMES, measure
from domain_overlap import (SuffixList, load_psl, near_edges, one_edit, payload,
                            grouping, run_audit, PROTOCOLS, UnionFind)


def frame(urls, labels):
    return pd.DataFrame(
        [(u, measure(u)[0], y, *measure(u)[1]) for u,y in zip(urls,labels)],
        columns=["url","domain","label",*FEATURE_NAMES])


class DomainOverlapTests(unittest.TestCase):
    def setUp(self):
        self.psl = SuffixList(["com","org","uk","co.uk","*.ck","!www.ck",
                               "io","github.io"])

    def test_normalized_registrable_and_private(self):
        self.assertEqual(self.psl.key("a.Example.CO.UK."),("domain:example.co.uk","registrable"))
        self.assertEqual(self.psl.key("x.a.github.io")[0],"domain:a.github.io")
        self.assertNotEqual(self.psl.key("a.github.io")[0],self.psl.key("b.github.io")[0])

    def test_wildcard_and_exception(self):
        self.assertEqual(self.psl.key("a.b.ck")[0],"domain:a.b.ck")
        self.assertEqual(self.psl.key("a.www.ck")[0],"domain:www.ck")
        self.assertEqual(self.psl.key("b.ck")[1],"suffix-only")

    def test_ip_unknown_suffix(self):
        self.assertEqual(self.psl.key("192.0.2.1"),("ip:192.0.2.1","ip"))
        self.assertEqual(self.psl.key("2001:db8::1"),("ip:2001:db8::1","ip"))
        self.assertEqual(self.psl.key("a.test"),("host:a.test","unknown"))
        self.assertNotEqual(self.psl.key("a.test"),self.psl.key("b.test"))

    def test_snapshot_load(self):
        psl,info=load_psl()
        self.assertGreater(info["exact_rules"],5000)
        self.assertEqual(len(info["compressed_sha256"]),64)
        self.assertEqual(psl.key("x.y.github.io")[0],"domain:y.github.io")

    def test_one_edit(self):
        for a,b in [("abc","abc"),("abc","adc"),("abc","abxc"),("abc","ab"),("abc","xabc"),("abc","abcx")]:
            self.assertTrue(one_edit(a,b))
            self.assertTrue(one_edit(b,a))
        self.assertFalse(one_edit("abc","xyz"))
        self.assertFalse(one_edit("abc","abcxx"))
        self.assertFalse(one_edit("abc","axbd"))

    def test_payload(self):
        p="/aaaaaaaaaaaaaaaaabcdefghijklmnopq"
        self.assertEqual(payload("https://example.com"+p+"#fragment"),p)
        self.assertIsNone(payload("https://example.com/login"))
        self.assertIsNone(payload("https://example.com/"+("a"*257)))

    def test_near_exact_and_edit(self):
        p="/abcdefghijklmnopqrstuvwxyz0123456789"
        urls=["https://a.com"+p,"https://b.com"+p,
              "https://c.com"+p[:18]+"X"+p[19:],
              "https://d.com"+p[:17]+"X"+p[17:],
              "https://e.com/not-long", "https://f.com"+p[:-2]+"zz"]
        edges,audit=near_edges(urls)
        self.assertIn((1,0),edges)
        self.assertIn((0,2),edges)
        self.assertIn((0,3),edges)
        self.assertNotIn((0,5),edges)
        self.assertEqual(audit["eligible_rows"],5)

    def test_oversized_bucket_is_disclosed(self):
        common="/abcdefghijklmnop"
        urls=["https://a.com"+common+str(i)+"abcdefghijklmnop" for i in range(3)]
        urls.append(urls[0].replace("a.com","b.com"))
        edges,audit=near_edges(urls,max_bucket=2)
        self.assertEqual(audit["skipped_oversized_buckets"],2)
        self.assertEqual(audit["rows_touching_skipped_bucket"],4)
        self.assertIn((3,0),edges)
        self.assertEqual(audit["one_edit_links"],0)

    def test_transitive_and_label_independent(self):
        p="/abcdefghijklmnopqrstuvwxyz0123456789"
        data=frame(["https://a.example.com","https://b.example.com"+p,
                    "https://other.org"+p,"https://unrelated.org/"],[0,1,0,1])
        a,*_=grouping(data,self.psl)
        data.label=1-data.label
        b,*_=grouping(data,self.psl)
        for protocol in PROTOCOLS:
            np.testing.assert_array_equal(a[protocol],b[protocol])
        self.assertEqual(a["registrable"][0],a["registrable"][1])
        self.assertNotEqual(a["registrable"][1],a["registrable"][2])
        self.assertEqual(a["registrable-near"][0],a["registrable-near"][2])

    def test_external_fixed_target_and_infeasible(self):
        p="/abcdefghijklmnopqrstuvwxyz0123456789"
        A=frame(["https://a.example.com","https://b.example.com"+p,"https://other.org/"],[0,1,0])
        B=frame(["https://c.example.com","https://target.org"+p,"https://unseen.org/"],[0,1,0])
        out=run_audit(A,B,self.psl)
        for name in PROTOCOLS:
            result=out["protocols"][name]["directions"][0]
            self.assertEqual(result["test_rows"],len(B))
            self.assertEqual(result["shared_components"],0)
            self.assertEqual(result["shared_exact_hosts"],0)
            if name!="exact-host": self.assertEqual(result["shared_registrable_keys"],0)
            if name in PROTOCOLS[2:]: self.assertEqual(result["cross_partition_detected_near_links"],0)
        self.assertIn("infeasible",out["protocols"]["registrable-near"]["directions"][0]["fit_status"])

    def test_union_find(self):
        u=UnionFind(4)
        u.union(0,1);u.union(2,1)
        c=u.codes()
        self.assertEqual(c[0],c[2])
        self.assertNotEqual(c[0],c[3])


if __name__=="__main__":
    unittest.main()
