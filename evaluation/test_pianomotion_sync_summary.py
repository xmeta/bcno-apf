import unittest
from pianomotion_sync_summary import summarize

class SyncTests(unittest.TestCase):
    def test_matched(self):
        r={"status":"ok","record":["private","id"],"final":.5,"final_zero":.25,"final_v5":.5,"final_fixed":.5,"margin":.1,"null_n":19,"null_exceed":0}
        a=summarize({"results":[r]})
        self.assertEqual(a["all"]["comparisons"]["final_zero"]["ci95"],[.25,.25])
        self.assertEqual(a["screened"]["count"],1)
        self.assertNotIn("private",str(a))
        with self.assertRaises(ValueError):summarize({"results":[r,r]})
        with self.assertRaises(ValueError):summarize({"results":[dict(r,final=2)]})

        for change in ({"null_exceed":-1},{"null_exceed":20},{"null_n":True},{"margin":float("nan")},{"record":"ab"},{"null_exceed":None}):
            with self.assertRaises(ValueError):summarize({"results":[dict(r,**change)]})
        with self.assertRaises(ValueError):summarize({"results":[]})
        excluded=dict(r,record=["private","excluded"],final=None)
        second=dict(r,record=["private","second"],final=.25,margin=.01)
        a=summarize({"results":[r,excluded,second]})
        self.assertEqual(a["all"]["count"],2)
        self.assertEqual(a["screened"]["count"],1)
        self.assertEqual(a,summarize({"results":[second,excluded,r]}))
