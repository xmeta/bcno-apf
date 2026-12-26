import unittest
from pianomotion_density_sensitivity import compare
from pianomotion_density import STRATA


class SensitivityTests(unittest.TestCase):
    def test_matched(self):
        def source(scale, levels):
            return {"condition": ("estimated","zero","fixed_minus_half")[scale-1], "protocol":"density-v1", "results": [{"record": ["a", "b"], "status":"ok", "bins": [
                dict(low=k, high=STRATA[k], count=20, left=k*scale, right=k*scale, paired=k*scale)
                for k in levels]}]}
        a, b, c = [source(s, (0, 1, 2, 4)) for s in (1, 2, 3)]
        result = compare([a, b, c])
        self.assertEqual(result["common_recordings"], 1)
        self.assertEqual([r["mean"] for r in result["contrasts"][:3]], [1, 2, 3])
        with self.assertRaises(ValueError):
            compare([a, b, source(3, (0, 1))])
        with self.assertRaises(ValueError):
            compare([a, b, {"results": []}])

        import copy
        with self.assertRaises(ValueError):
            compare([b,a,c])
        for field,value in (("high",99),("count",19),("left",float("nan")),("low",True)):
            bad=copy.deepcopy(c)
            bad["results"][0]["bins"][0][field]=value
            with self.assertRaises(ValueError):
                compare([a,b,bad])
        bad=copy.deepcopy(c)
        bad["results"]*=2
        with self.assertRaises(ValueError):
            compare([a,b,bad])
