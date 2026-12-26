import unittest
try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise unittest.SkipTest(str(exc))
from sky_wrist_proxy import bem_delta, features, huber_fit, evaluate, load_trials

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

    def test_invalid_holdout(self):
        x=np.ones((2,4)); y=np.ones(2)
        for bad in (np.array([np.nan,1]), y[:,None]):
            with self.assertRaises(ValueError): evaluate(x,bad,y,[0,1])
        x[0,0]=np.inf
        with self.assertRaises(ValueError): evaluate(x,y,y,[0,1])

    def test_loader(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as root:
            d=Path(root)/'person_T2_trial'; d.mkdir()
            pd.DataFrame({'time_sec':np.arange(21)/10}).to_csv(d/'kinematics.csv',index=False)
            pd.DataFrame({'LWrist_x':np.arange(21), 'RWrist_x':np.arange(21)}).to_csv(d/'motion_hand_imputed.csv',index=False)
            rows=[(.1,60,'L',1,'LTF'),(.2,62,'L',2,'LIF'),(.3,63,None,None,None),(.4,64,'L',3,'LMF'),(.5,65,'L',4,'LRF'),(.5,67,'L',5,'LLF'),(.6,69,'L',1,'LTF'),(.7,71,'L',2,'LIF'),(3.,72,'L',3,'LMF')]
            pd.DataFrame(rows,columns=['onset','pitch','hand','finger','finger_name']).to_csv(d/'fingering_events.csv',index=False)
            x,y,b,g=load_trials(root)
            np.testing.assert_array_equal(y,[1,1]); self.assertEqual(g.tolist(),['person','person'])
            pd.DataFrame({'time_sec':[0,0]}).to_csv(d/'kinematics.csv',index=False)
            with self.assertRaises(ValueError): load_trials(root)

if __name__=='__main__': unittest.main()
