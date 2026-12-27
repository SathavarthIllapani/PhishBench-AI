import json
import unittest
from build_demo import ROOT, extract


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT/"results/shortcuts.json").read_text())

    def test_demo_counts(self):
        data = extract(self.report)
        html = (ROOT/"demo/PhishBench-Lab.html").read_text()
        self.assertIn(json.dumps(data), html)
        self.assertNotIn("__SEED__", html)

    def test_reject_bad_total(self):
        first = next(iter(self.report["experiments"]["url_only"]["models"].values()))
        first["by_feature_match"]["matched"]["rows"] += 1
        with self.assertRaises(ValueError):
            extract(self.report)
