import unittest
import numpy as np
from predictive_risk import fit,predict,evaluate,financial_paths,HOUR

def sample():
    start=1730419200000
    rows=[]
    for i in range(24*22):
        t=start+i*HOUR
        f=12000+3000*np.sin(i/9)
        a=max(0.,.9*f+1000+400*np.cos(i/8))
        rows.append((t,float(f),float(a)))
    return rows[:240],rows[240:432],rows[432:]
class PredictiveTests(unittest.TestCase):
    def test_chronological_calibration(self):
        train,cal,test=sample()
        m=fit(train,cal)
        r=evaluate(m,test)
        self.assertEqual(r["test_n"],len(test))
        self.assertLess(r["calibrated_ridge"]["mae_mwh"],r["raw_point_mae_mwh"])
        t,f,a=test[0]
        q=predict(m,t,f)
        self.assertEqual(q,sorted(q))
        self.assertGreaterEqual(q[0],0)
        with self.assertRaises(ValueError): predict(m,cal[-1][0],f)
        with self.assertRaises(ValueError): fit(cal,train)
        with self.assertRaises(ValueError): evaluate(m,cal)
    def test_block_financial_paths(self):
        train,cal,test=sample()
        m=fit(train,cal)
        rows=[(t,f) for t,f,a in test[:24]]
        r=financial_paths(m,rows,.001,25,80,80,180,250)
        self.assertEqual(r["scenario_count"],8)
        self.assertEqual(r["cash_flow_p10_p50_p90_eur"],sorted(r["cash_flow_p10_p50_p90_eur"]))
        with self.assertRaises(ValueError): financial_paths(m,rows[:-1],.001,25,80,80,180,250)
    def test_reject_missing_and_invalid_data(self):
        train,cal,test=sample()
        with self.assertRaises(ValueError): fit(train[:20],cal)
        with self.assertRaises(ValueError): fit(train+[train[-1]],cal)
        m=fit(train,cal)
        with self.assertRaises(ValueError): predict(m,test[0][0],float("nan"))
if __name__=="__main__": unittest.main()
