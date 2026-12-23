import unittest
from pianomotion_density import summarize,STRATA,contrasts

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

        for bad in (dict(bins[0],high=True),dict(bins[0],left=float("inf")),dict(bins[0],paired=float("nan"))):
            with self.assertRaises(ValueError):summarize({"results":[dict(r,bins=[bad])]})
        with self.assertRaises(ValueError):summarize({"results":[dict(r,bins=[bins[0],bins[0]])]})
        with self.assertRaises(ValueError):summarize({"results":[dict(r,status="unknown")]})
        with self.assertRaises(ValueError):summarize({"results":[{k:v for k,v in r.items() if k!="bins"}]})
        a=contrasts({"results":[r]})
        self.assertEqual(len(a["contrasts"]),9)
        self.assertTrue(all(v["ci95"]==[0,0] and v["ties"]==1 for v in a["contrasts"]))
