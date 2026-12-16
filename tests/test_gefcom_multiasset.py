import unittest,io,zipfile,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from gefcom_multiasset import prepare,common_days,weights,COLS,task15_tables
class MultiAssetTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame([(zone,t.strftime("%Y%m%d %H:%M"),.5,1.,2.,3.,4.) for zone in range(1,11) for t in pd.date_range("2012-01-01",periods=270*24,freq="h")],columns=COLS)
    def test_common_chronological_days(self):
        d=prepare(self.data())
        days=common_days(d)
        self.assertEqual(len(days),270)
        self.assertLess(days[-91],days[-90])
        self.assertEqual(len(days[:-150]),120)
    def test_conflicting_duplicate_rejected(self):
        raw=self.data().iloc[::100].copy()
        row=raw.iloc[[0]].copy();row["TARGETVAR"]=.7
        with self.assertRaises(ValueError):prepare(pd.concat([raw,row]))
    def test_normalized_range_enforced(self):
        raw=self.data().iloc[::100].copy();raw.iloc[0,2]=1.1
        with self.assertRaises(ValueError):prepare(raw)
    def test_regime_weight_floor(self):
        h=np.arange(28.)[:,None]
        w=weights(h,np.array([0.]),np.array([1.]))
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue(np.all(w>=.5/28))
        self.assertGreater(w[0],w[-1])
    def test_nested_task_archive(self):
        def bundle(items):
            out=io.BytesIO()
            with zipfile.ZipFile(out,"w") as z:
                for name,content in items.items():z.writestr(name,content)
            return out.getvalue()
        csv=",".join(COLS)+"\n1,20120101 01:00,0.5,1,2,3,4\n"
        for nested in (False,True):
            task={"Train_W_Zone1.csv":csv,"TestPred_W_Zone1.csv":"ZONEID,TIMESTAMP,U10,V10,U100,V100\n1,20120101 01:00,1,2,3,4\n"}
            wind={"Task 15.zip":bundle(task)} if nested else {"Task 15/"+k:v for k,v in task.items()}
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/"official.zip";p.write_bytes(bundle({"GEFCom2014-W_V2.zip":bundle(wind)}))
                data,names=task15_tables(p)
                self.assertEqual(len(data),1)
                self.assertEqual(len(names),1)
                self.assertEqual(data.iloc[0].TARGETVAR,.5)
if __name__=="__main__":unittest.main()

