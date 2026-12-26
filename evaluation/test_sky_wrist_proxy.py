import unittest
import numpy as np
from sky_wrist_proxy import bem_delta, features, huber_fit, evaluate

class WristTests(unittest.TestCase):
    def test_geometry(self):
        self.assertAlmostEqual(bem_delta(60,72,1,1,False),-165.06)
        self.assertAlmostEqual(bem_delta(64,55,1,5,True),23.58)
    def test_reverse(self):
        for left in (True,False):
            self.assertEqual(bem_delta(60,65,1,3,left),-bem_delta(65,60,3,1,left))
    def test_features(self):
        self.assertEqual(features(60,64,1,3,True,.5),(4,-2,2,-1))
    def test_fit(self):
        x=np.eye(4); y=np.arange(4.)
        np.testing.assert_allclose(huber_fit(x,y),y)
        with self.assertRaises(ValueError): huber_fit(x,y,0)
    def test_holdout(self):
        x=np.tile(np.eye(4),(2,1)); y=x@np.arange(4.)
        result=evaluate(x,y,y,np.repeat([0,1],4))
        self.assertAlmostEqual(result['huber']['mae'],0.)
        self.assertAlmostEqual(result['bem_scale']['mae'],0.)

if __name__=='__main__': unittest.main()
