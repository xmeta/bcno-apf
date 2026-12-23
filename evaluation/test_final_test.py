import copy
import unittest

from final_test import RIVALS, SYSTEM, check_recordings, summarize


def row(work, pianist):
    return dict(composer="c", piece=work, work=work, pianist=pianist)


class FinalTest(unittest.TestCase):
    def test_overlap_with_used_recordings_is_refused(self):
        audit = dict(splits={"a": dict(role="train"), "h": dict(role="excluded"),
                             "t": dict(role="excluded")},
                     sha256={"Fingering_GT/h.tsv": "0"})
        good = dict(test={"t": row("new", "P")},
                    used={"a": row("old", "Q"), "h": row("other", "P")})

        def check(listed):
            rows = {**listed["used"], **listed["test"]}
            metadata = {k: dict(composer="c", piece=r["piece"], P1_name=r["pianist"])
                        for k, r in rows.items()}
            check_recordings(listed, audit, metadata)
        check(good)
        for part, key, value in (("test", "t", row("old", "P")),      # training work
                                 ("test", "t", row("other", "P")),    # human-labelled work
                                 ("test", "t", row("new", "Q")),      # training pianist
                                 ("test", "a", row("new", "P")),      # training recording
                                 ("test", "h", row("new", "P")),      # human-labelled one
                                 ("test", "t", dict(row("new", "P"), work=""))):
            bad = copy.deepcopy(good)
            bad[part][key] = value
            with self.assertRaises(ValueError, msg=(key, value)):
                check(bad)
        for part, key in (("test", "t"), ("used", "a"), ("used", "h")):
            bad = copy.deepcopy(good)
            del bad[part][key]
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):  # the list must agree with the metadata
            check_recordings(good, audit, {
                k: dict(composer="c", piece=r["piece"], P1_name="other")
                for k, r in {**good["used"], **good["test"]}.items()})

    def test_ahead_of_all_needs_every_rival(self):
        listed = {"a": row("x", "P"), "b": row("y", "Q")}
        cells = {n: {"a": [10, 5, 0, 1], "b": [30, 15, 0, 2]} for n in RIVALS}
        cells[SYSTEM] = {"a": [10, 8, 0, 1], "b": [30, 21, 0, 2]}
        result = summarize(cells, listed)
        self.assertEqual((result["labels"], result["works"]), (40, 2))
        self.assertAlmostEqual(result["systems"][SYSTEM]["agreement"], 29/40)
        self.assertEqual(result["systems"][SYSTEM]["by_pianist"], {"P": 0.8, "Q": 0.7})
        self.assertAlmostEqual(result["systems"]["BEM-1"]["gain"], 9/40)
        self.assertEqual(result["systems"]["BEM-1"]["works_ahead"], 2)
        self.assertTrue(result["ahead_of_all"])

        tied = copy.deepcopy(cells)
        tied["ArGNN"]["a"][1] = 8  # equal on one work: the interval reaches zero
        self.assertFalse(summarize(tied, listed)["ahead_of_all"])
        missing = {k: v for k, v in cells.items() if k != "ArGNN"}
        self.assertFalse(summarize(missing, listed)["ahead_of_all"])
        cells["ArGNN"]["a"][0] = 9
        with self.assertRaises(ValueError):
            summarize(cells, listed)


if __name__ == "__main__":
    unittest.main()
