import copy
import unittest
from pianomotion_projection import summarize


class ProjectionTests(unittest.TestCase):
    def test_summary(self):
        a = dict(record=["g","a"], status="ok", count=40, left_corr=.2,
                 right_corr=-.2, center_corr=.4, ordered_fraction=.9)
        b = dict(a, record=["g","b"], center_corr=.6)
        c = dict(a, record=["g","c"], center_corr=None)
        source = {"results":[a,b,c]}
        result = summarize(source)
        self.assertEqual(result["complete"],2)
        self.assertEqual(result["metrics"]["center_corr"]["mean"],.5)
        self.assertEqual(result,summarize({"results":[c,b,a]}))
        for k,v in (("record","ga"),("count",39),("left_corr",float("nan")),("ordered_fraction",1.1)):
            bad=copy.deepcopy(source)
            bad["results"][2][k]=v
            with self.assertRaises(ValueError):
                summarize(bad)
