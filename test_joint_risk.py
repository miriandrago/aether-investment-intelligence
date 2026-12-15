import unittest
import numpy as np
from joint_risk import rank_uniform,inverse_three,joint_paths,financial_scores
from financial_policy import SHARE
class JointRiskTests(unittest.TestCase):
    def test_ties(self):
        a=np.ones((20,2));np.testing.assert_allclose(rank_uniform(a),.5)
    def test_quantile_inverse(self):
        q=np.array([[0.,10.,20.]])
        np.testing.assert_allclose(inverse_three(q,np.array([[.1],[.5],[.9]])),[[0],[10],[20]])
    def test_preserves_marginals_and_energy(self):
        history=[{"error":np.full(24,i),"prices":np.full((96,3),i),"fractions":np.full((24,4),.25)} for i in range(20)]
        gq=np.tile([1000.,1500.,2000.,3000.],(24,1));pq=np.tile([-50.,50.,150.],(96,3,1))
        a=joint_paths(gq,pq,history);b=joint_paths(gq,pq,history,True)
        np.testing.assert_allclose(a[0],b[0])
        np.testing.assert_allclose(np.sort(a[1],axis=0),np.sort(b[1],axis=0))
        self.assertGreater(np.corrcoef(a[0][:,0],a[1][:,0])[0,1],.99)
        self.assertLess(abs(np.corrcoef(b[0][:,0],b[1][:,0])[0,1]),.8)
        self.assertTrue(np.all(a[0].reshape(20,24,4).sum(axis=2)>=1000*SHARE))
    def test_no_crossed_quantile(self):
        with self.assertRaises(ValueError):inverse_three(np.array([[10.,0.,20.]]),np.array([[.5]]))
if __name__=="__main__":unittest.main()
