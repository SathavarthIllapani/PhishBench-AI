import tempfile
import unittest
from pathlib import Path
import pandas as pd
from prepare_phiusiil import prepare_phiusiil
from phishbench.benchmark import prepare,split_data

class PhiusiilTests(unittest.TestCase):
    def test_preparation(self):
        table=pd.DataFrame({
          "URL":["record-a","record-a","record-b","record-c"],
          "Domain":["G1.invalid","G1.invalid","g1.invalid","g2.invalid"],
          "label":[0,0,1,1],"FILENAME":["a","b","c","d"],
          "URLSimilarityIndex":[1.,1.,2.,3.],
          "TLDLegitimateProb":[.1,.1,.2,.3],"URLCharProb":[.4,.4,.5,.6],
          "measurement":[2,2,3,4]
        })
        with tempfile.TemporaryDirectory() as d:
          p=Path(d)/"fixture.csv"
          table.to_csv(p,index=False)
          prepared,audit=prepare_phiusiil(p)
        self.assertEqual(len(prepared),3)
        self.assertEqual(audit["removed_exact_url_duplicates"],1)
        self.assertEqual(set(prepared.columns),{"measurement","label","group"})
        self.assertEqual(prepared.group.iloc[0],prepared.group.iloc[1])
        self.assertNotEqual(prepared.group.iloc[0],prepared.group.iloc[2])

if __name__=="__main__": unittest.main()
