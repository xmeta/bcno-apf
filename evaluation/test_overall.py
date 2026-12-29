import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

try:
    import numpy as np
    import encoder_study
    import overall
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    overall = None


@unittest.skipUnless(overall, "needs numpy")
class Tests(unittest.TestCase):
    def test_what_counts(self):
        rows = [(0, 1, 60, 0, 1), (0, 1, 50, 1, 2), (1, 2, 62, 0, 0), (1, 2, 52, 1, -1), (2, 3, 64, 0, 3)]
        own = np.eye(5)[[0, 1, 0, 0, 2]]
        # The third note says nothing, the fourth only its hand; the fifth is given to the wrong hand.
        self.assertEqual(overall.tally(rows, [-1, 1, 1, 1, 1], own), (4, 3, 3, 2))

    def test_only_the_scores_are_told_unless_all_is_read_as_played(self):
        self.assertEqual([overall.told(k, False) for k in ("PDMX", "PianoVAM")], [True, False])
        self.assertFalse(overall.told("PDMX", True))

    def test_the_mode_is_said_and_reaches_the_network(self):
        self.assertIn("--as-played", overall.mode(True))
        self.assertNotIn("--as-played", overall.mode(False))
        import joint_model
        rows = [(0, 1, 60, 0, 1)]
        items = [(k, "g", rows, 1) for k in ("PDMX", "PianoVAM")]
        for as_played, told in ((False, [True, False]), (True, [False, False])):
            answer = (np.array([-1.]), np.eye(5)[[0]])
            with unittest.mock.patch.object(joint_model, "restore"), \
                    unittest.mock.patch.object(joint_model, "predict", return_value=answer) as predict:
                overall.play(("network", items, as_played))
            self.assertEqual([c.args[2] for c in predict.call_args_list], told)

    def test_a_work_of_no_fold_is_played_by_every_network(self):
        self.assertEqual(overall.played_by(2, 4), [(2, 1)])
        self.assertEqual(overall.played_by(None, 4), [(i, .25) for i in range(4)])

    def table(self, vam, sky, mosa):
        return {"PianoVAM": {"a": (100, 90, 100, vam), "b": (300, 270, 300, 3*vam)},
                "SKY-Piano": {"c": (10, 9, 10, sky)}, "MOSA": {"d": (50, mosa, 0, 0)}}

    def test_every_data_set_counts_the_same(self):
        rows = overall.summarize({"old": self.table(60, 5, 40), "new": self.table(50, 8, 45)}, np.random.default_rng(0))
        found = {(what, kind, name): (rate, low, high) for what, kind, name, rate, low, high in rows}
        self.assertNotIn(("hand and finger", "MOSA", "new"), found)
        self.assertAlmostEqual(found["hand and finger", "mean of 2", "old"][0], (.6 + .5)/2)
        self.assertAlmostEqual(found["hand and finger", "mean of 2", "new"][0], (.5 + .8)/2)
        np.testing.assert_allclose(found["hand and finger", "mean of 2", "new"][1:], .1)
        self.assertAlmostEqual(found["hand", "mean of 3", "new"][0], (.9 + .9 + .9)/3)
        self.assertEqual(found["hand", "mean of 3", "old"][1:], (0, 0))

    def test_runs_on_other_notes_are_refused(self):
        other = self.table(50, 8, 45)
        other["SKY-Piano"]["c"] = (11, 9, 11, 8)
        with self.assertRaisesRegex(ValueError, "same notes"):
            overall.summarize({"old": self.table(60, 5, 40), "new": other}, np.random.default_rng(0))

    def test_runs_with_other_groups_are_refused(self):
        more = self.table(50, 8, 45)
        more["SKY-Piano"]["e"] = (10, 9, 10, 8)
        for tables in ({"old": self.table(60, 5, 40), "new": more}, {"old": more, "new": self.table(60, 5, 40)}):
            with self.assertRaisesRegex(ValueError, "same groups"):
                overall.summarize(tables, np.random.default_rng(0))

    def test_parts_of_a_set_are_not_counted_twice(self):
        table = self.table(50, 8, 45) | {"SKY new pieces": {"c": (10, 9, 10, 0)}}
        found = {(w, k): r for w, k, _, r, *_ in overall.summarize({"a": table}, np.random.default_rng(0))}
        self.assertEqual(found["hand and finger", "SKY new pieces"], 0)
        self.assertAlmostEqual(found["hand and finger", "mean of 2"], (.5 + .8)/2)

    def test_a_run_must_be_made_from_what_is_read_now(self):
        data = {k: [(0, 1, 60, 0, 1), (1, 2, 50, 1, 5)] for k in "abcd"}
        works = {k: dict(work=k, player=k, train=True) for k in data}
        held = [["a"], ["b"], ["c"], ["d"]]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for i in range(4):
                (tmp/f"n.{i}.pt").write_bytes(bytes([i]))
            models = {str(i): hashlib.sha256(bytes([i])).hexdigest() for i in range(4)}
            about = dict(**encoder_study.identity(data, works), scored=list("abcd"), models=models,
                         settings=dict(sky="c", start="m"), pretrained=dict(model="m", candidates="s", sky="c"))
            truth = {k + "/truth": np.array([1, -5]) for k in data}

            def check(change={}, arrays={}, **options):
                saved = dict(truth | arrays, identity=json.dumps(about | change))
                return overall.check("n", saved, data, works, held, tmp, "c", "s", [["m"], [], [], []], **options)
            with unittest.mock.patch.object(encoder_study, "folds", return_value=held):
                about["folds"] = held
                check()
                for reason, change, arrays in (
                        ("other notes", dict(notes=about["notes"] | dict(a="x")), {}),
                        ("other folds", dict(folds=held[::-1]), {}),
                        ("all folds", dict(scored=list("abc")), {}),
                        ("other labels", {}, {"a/truth": np.array([2, -5])}),
                        ("another cache", dict(settings=dict(sky="x")), {}),
                        ("networks", dict(models=models | {"0": models["1"]}), {}),
                        ("kept apart", dict(pretrained=dict(model="m", candidates="x", sky="c")), {}),
                        ("kept apart", dict(pretrained=dict(model="m", candidates="s", sky="x")), {}),
                        ("kept apart", dict(pretrained=dict(model="m", candidates="s", sky=None)), {}),
                        ("kept apart", dict(pretrained=dict(model="m", candidates="s")), {}),
                        ("kept apart", dict(pretrained=None), {})):
                    with self.assertRaisesRegex(ValueError, reason):
                        check(change, arrays)
                learned = dict(settings=about["settings"] | dict(mosa=True))
                self.assertTrue(check(learned | dict(mosa=[["m"], [], [], []])))
                with self.assertRaisesRegex(ValueError, "other MOSA works"):
                    check(learned | dict(mosa=[[], ["m"], [], []]))
                with self.assertRaisesRegex(ValueError, "MOSA folds"):
                    check(learned)
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    self.assertFalse(check(learned, unrecorded=True))
                self.assertIn("MOSA is left out", printed.getvalue())
                learned = dict(settings=about["settings"] | dict(printed="p"))
                check(learned | dict(printed=dict(candidates="s", sky="c")))
                for record in (None, dict(candidates="x", sky="c"), dict(candidates="s", sky=None)):
                    with self.assertRaisesRegex(ValueError, "printed fingers"):
                        check(learned | dict(printed=record))
                del about["models"]
                with self.assertRaisesRegex(ValueError, "--unrecorded"):
                    check()
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    check(unrecorded=True)
                self.assertIn("UNPROVEN", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
