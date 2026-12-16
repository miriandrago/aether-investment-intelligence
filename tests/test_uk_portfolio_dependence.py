import unittest
import numpy as np
import pandas as pd
from uk_portfolio_dependence import scenario_totals,crps,portfolio_cohort

class PortfolioDependenceTests(unittest.TestCase):
    def test_same_marginals_and_dependence(self):
        r=np.array([[-1.,-1.],[1.,1.]])
        a,b=scenario_totals(r,[2,2],[1,1],repeats=1000)
        self.assertAlmostEqual(a.mean(),b.mean())
        self.assertGreater(a.std(),b.std())
        np.testing.assert_allclose(np.unique(a),[2,6])
    def test_crps(self):
        self.assertAlmostEqual(crps([0,2],1),.5)
        self.assertAlmostEqual(crps([2,2],1),1.)
    def test_cohort_no_test_selection(self):
        train=pd.DataFrame({"date":["a","a","b","b"],"period":[1]*4,"unit":["u","v","u","v"],"capacity":[2,1,2,1]})
        cal=pd.DataFrame({"date":["c","d"],"period":[1,1],"unit":["v","v"],"capacity":[1,1]})
        self.assertEqual(portfolio_cohort(train,cal,1),["v"])
        with self.assertRaises(ValueError):portfolio_cohort(train,cal,2)
if __name__=="__main__":unittest.main()
