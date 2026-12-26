import copy
import unittest
from pianomotion_prediction import summarize


class PredictionTests(unittest.TestCase):
    def test_matched(self):
        a=dict(record=["g","a"],status="ok",count=40,mse_intercept=4.,mse_density=2.,mse_extended=1.)
        b=dict(a,record=["g","b"],mse_extended=3.)
        c=dict(record=["g","c"],status="short")
        src={"results":[a,b,c]}
        out=summarize(src,40)
        self.assertEqual(out["complete"],2)
        self.assertEqual(out["comparisons"][1]["mean"],0.)
        self.assertEqual(out["comparisons"][1]["wins"],1)
        self.assertEqual(out,summarize({"results":[c,b,a]},40))
        for k,v in (("count",39),("mse_density",float("nan")),("mse_extended",-1),("record",["g","b"])):
            bad=copy.deepcopy(src)
            bad["results"][0][k]=v
            with self.assertRaises(ValueError):
                summarize(bad,40)

    def test_extreme_finite(self):
        import sys
        m=sys.float_info.max
        a=dict(record=["g","a"],status="ok",count=40,mse_intercept=m,mse_density=0.,mse_extended=0.)
        b=dict(a,record=["g","b"])
        result=summarize({"results":[a,b]},40)
        self.assertEqual(result["metrics"]["mse_intercept"]["median"],m)
        self.assertEqual(result["comparisons"][0]["median"],m)
        self.assertEqual(result["comparisons"][0]["ci95"],[m,m])

    def test_invalid_status_and_type(self):
        a=dict(record=["g","a"],status="ok",count=40,mse_intercept=4.,mse_density=2.,mse_extended=1.)
        for k,v in (("status","unknown"),("count",True),("mse_density",True),("status","short")):
            with self.assertRaises(ValueError):
                summarize({"results":[dict(a,**{k:v})]},40)
