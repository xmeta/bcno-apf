import unittest
from pianomotion_ablation import compare


class AblationTests(unittest.TestCase):
    def test_reconcile(self):
        a = dict(record=["g","a"],status="ok",count=40,mse_intercept=4.,mse_density=3.,mse_extended=1.)
        b = dict(a,mse_span=2.,mse_shift=2.5)
        del b["mse_intercept"]
        out = compare({"results":[a]}, {"results":[b]},40)
        self.assertEqual(out["comparisons"][0]["mean"],1.)
        for k,v in (("count",41),("mse_density",4.),("record",["g","b"])):
            with self.assertRaises(ValueError):
                compare({"results":[a]}, {"results":[dict(b,**{k:v})]},40)
