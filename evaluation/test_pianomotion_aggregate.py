import unittest
from pianomotion_aggregate import aggregate


class AggregateTests(unittest.TestCase):
    def test_export(self):
        h = lambda n,v: {"pairs":n,"local_median":v,"local_p95":v*2}
        source = {"records":[{"record":"private-id","hands":[h(100,2),h(100,1)],
                              "paired_local_delta_median":0.5},
                             {"record":"excluded","hands":[h(99,9),h(100,1)]}]}
        a = aggregate(source)
        self.assertEqual(a["eligible_recordings"],1)
        self.assertEqual(a["local_median"]["median_difference"],1)
        self.assertEqual(a["paired_difference"]["median"],0.5)
        self.assertNotIn("private-id",str(a))
        self.assertNotIn("excluded",str(a))

    def test_empty(self):
        with self.assertRaises(ValueError):
            aggregate({"records":[]})
