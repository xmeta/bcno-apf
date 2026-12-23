import unittest
from pianomotion_sync_summary import summarize

class SyncTests(unittest.TestCase):
    def test_matched(self):
        r={"record":["private","id"],"final":.5,"final_zero":.25,"final_v5":.5,"final_fixed":.5,"margin":.1,"null_n":19,"null_exceed":0}
        a=summarize({"results":[r]})
        self.assertEqual(a["all"]["comparisons"]["final_zero"]["ci95"],[.25,.25])
        self.assertEqual(a["screened"]["count"],1)
        self.assertNotIn("private",str(a))
        with self.assertRaises(ValueError):summarize({"results":[r,r]})
        with self.assertRaises(ValueError):summarize({"results":[dict(r,final=2)]})
