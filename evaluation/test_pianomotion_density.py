import unittest
from pianomotion_density import summarize,STRATA

class DensityTests(unittest.TestCase):
    def test_common(self):
        bins=[dict(low=k,high=STRATA[k],count=20,left=2,right=1,paired=.5) for k in (0,1,2,4)]
        r=dict(record=["a","b"],status="ok",bins=bins)
        a=summarize({"results":[r,dict(r,record=["a","c"],bins=bins[:1])]})
        self.assertEqual(a["common_four_recordings"],1)
        self.assertEqual(a["all"][0]["recordings"],2)
        self.assertIsNone(a["all"][4]["median"]["paired"])
        self.assertEqual(a["common_four"][0]["median"]["paired"],.5)
        with self.assertRaises(ValueError):summarize({"results":[r,r]})
        with self.assertRaises(ValueError):summarize({"results":[dict(r,bins=[dict(bins[0],count=19)])]})
