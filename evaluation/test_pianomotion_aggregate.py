import unittest
from copy import deepcopy
from pianomotion_aggregate import aggregate

def row():
    return {"record":["private","id"],"hands":[{"pairs":100,"local_median":2,"local_p95":4},{"pairs":100,"local_median":1,"local_p95":2}],"paired_local_delta_median":0.5}

class AggregateTests(unittest.TestCase):
    def test_export(self):
        a=aggregate({"records":[row()]},"common_support")
        self.assertEqual(a["local_median"]["median_difference"],1)
        self.assertEqual(a["paired_difference"]["median"],0.5)
        self.assertNotIn("private",str(a))
    def test_invalid(self):
        for change in (lambda r:r["hands"].append(r["hands"][0]),lambda r:r["hands"][0].update(pairs=True),lambda r:r["hands"][0].update(pairs=-1),lambda r:r["hands"][0].update(local_median=float("inf")),lambda r:r["hands"][0].update(local_p95=0),lambda r:r.pop("paired_local_delta_median"),lambda r:r["hands"][0].update(pairs=101)):
            r=row();change(r)
            with self.assertRaises(ValueError):aggregate({"records":[r]},"common_support")
        with self.assertRaises(ValueError):aggregate({"records":[row(),row()]},"common_support")
        with self.assertRaises(ValueError):aggregate({"records":[]},"common_support")
        with self.assertRaises(ValueError):aggregate({"records":[row()]},"individual_support")
