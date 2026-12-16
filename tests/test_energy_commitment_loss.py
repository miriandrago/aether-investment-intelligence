import unittest
import numpy as np
from energy_commitment_loss import commitment_loss

class CommitmentLossTests(unittest.TestCase):
    def test_asymmetry_and_duration(self):
        loss,shortfall,surplus=commitment_loss([10,10,0],[8,12,-2])
        np.testing.assert_allclose(loss,[9,1,9])
        np.testing.assert_allclose(shortfall,[1,0,1])
        np.testing.assert_allclose(surplus,[0,1,0])
    def test_invalid(self):
        for a,b in [([],[]),([1],[1,2]),([-1],[0]),([0],[float("nan")])]:
            with self.assertRaises(ValueError):commitment_loss(a,b)
        with self.assertRaises(ValueError):commitment_loss([1],[1],hours=0)

if __name__=="__main__":unittest.main()
