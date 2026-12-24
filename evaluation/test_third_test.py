import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("needs torch") from error

import third_test
from third_test import SYSTEM

TUNE = [60, 62, 64, 65, 67, 65, 69, 67, 71, 72, 67, 64, 65, 62, 60, 64, 67, 72, 71, 67, 69, 65, 62, 59]
OTHER = [72, 60, 71, 61, 70, 62, 69, 63, 68, 64, 67, 60, 72, 63, 70, 61, 65, 60, 69, 62, 71, 64, 68, 61]


def rows(pitches, shift=0, finger=1):
    return [(i*.5, i*.5 + .5, p + shift, 0, finger) for i, p in enumerate(pitches)]


def score(pitches, fingers):
    step = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}
    notes = ""
    for p, f in zip(pitches, fingers):
        name, alter = (step[p % 12], 0) if p % 12 in step else (step[p % 12 - 1], 1)
        mark = f"<notations><technical><fingering>{f}</fingering></technical></notations>" if f else ""
        notes += (f"<note><pitch><step>{name}</step><alter>{alter}</alter><octave>{p//12 - 1}</octave>"
                  f"</pitch><duration>1</duration><staff>1</staff>{mark}</note>")
    text = ("<score-partwise><part id='P1'><measure><attributes><divisions>1</divisions>"
            f"<staves>2</staves></attributes>{notes}</measure></part></score-partwise>")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("META-INF/container.xml", "<container><rootfiles><rootfile full-path='s.xml'/></rootfiles></container>")
        z.writestr("s.xml", text)
    return data.getvalue()


class ThirdTest(unittest.TestCase):
    def test_malformed_mxl_refusal_does_not_hide_hash_mismatch(self):
        # One unreadable archive followed by valid metadata-only empty XML.
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("META-INF/container.xml",
                       '<container><rootfiles><rootfile full-path="score.xml"/>'
                       '</rootfiles></container>')
            z.writestr("score.xml", '<score-partwise><part><measure><attributes>'
                       '<staves>2</staves></attributes></measure></part></score-partwise>')
        blobs = [b"not an archive", out.getvalue()]
        index = [dict(number=i, original_path="fixture", title="metadata", composer="",
                      sha256=hashlib.sha256(raw).hexdigest())
                 for i, raw in enumerate(blobs, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, raw in enumerate(blobs, 1):
                (root / f"{i:04d}.mxl").write_bytes(raw)
            selected = third_test.select(root, index, [])
            self.assertEqual(len(selected), 2)
            self.assertEqual(selected[0]["refused"], "invalid MXL archive")
            self.assertEqual(selected[1]["refused"], "too few labels")
            index[0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "not the listed file"):
                third_test.select(root, index, [])

    def test_melody_finds_a_transposed_copy(self):
        self.assertEqual(third_test.shared(third_test.melody(rows(TUNE)), third_test.melody(rows(TUNE, 5))), 1)
        self.assertEqual(third_test.shared(third_test.melody(rows(TUNE)), third_test.melody(rows(OTHER))), 0)
        self.assertEqual(third_test.shared(set(), set()), 0)

    def test_selection_and_corpus_check(self):
        fingers = [1, 2, 3, 4]*6
        files = [score(OTHER, fingers), score([p + 2 for p in OTHER], fingers[:22] + [0, 0]),
                 score(TUNE, fingers), score(OTHER, [1] + [0]*23), b"not a score"]
        with tempfile.TemporaryDirectory() as tmp:
            index = []
            for i, data in enumerate(files, 1):
                (Path(tmp)/f"{i:04d}.mxl").write_bytes(data)
                index.append(dict(number=i, sha256=hashlib.sha256(data).hexdigest(), title="t", composer="c",
                                  original_path="p"))
            chosen = third_test.select(Path(tmp), index[:4], [rows(TUNE, 3)])
            self.assertEqual([r.get("refused") for r in chosen],
                             [None, "shares its melody with score 1",
                              "shares its melody with a training recording", "too few labels"])
            with self.assertRaises(ValueError):  # no group given
                third_test.cases_of(Path(tmp), [dict(chosen[0], group="")])
            cases, totals = third_test.cases_of(Path(tmp), [dict(chosen[0], group="g"), *chosen[1:]])
            self.assertEqual(totals, {1: 24})
            self.assertEqual(cases[0][2], fingers)
            with self.assertRaises(ValueError):  # not the file listed
                third_test.cases_of(Path(tmp), [dict(chosen[0], group="g", sha256="0")])

    def test_corpus_list_is_complete(self):
        corpus = json.loads((Path(__file__).parent/"third_test_corpus.json").read_text(encoding="utf-8"))
        self.assertEqual(set(corpus["models"]), {
            "binary", "networks", "networks_record", "recurrent", "window", "rivals", "works",
            "labels", "pianovam"})
        self.assertTrue(all(len(v) == 64 for v in corpus["models"].values()))
        rows = corpus["scores"]
        self.assertEqual([r["number"] for r in rows], list(range(1, 219)))
        self.assertEqual(len({r["sha256"] for r in rows}), 218)
        for r in rows:
            self.assertNotEqual("refused" in r, bool(r.get("group")), r["number"])
        named = {n for numbers in third_test.GROUPS.values() for n in numbers}
        self.assertFalse(named & {r["number"] for r in rows if "refused" in r})
        kept = [r for r in rows if "refused" not in r]
        self.assertTrue(all(r["labels"] >= third_test.LABELS and r["shared"] <= third_test.SHARED
                            for r in kept))

    def test_a_started_run_cannot_start_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp)/"third_test"
            with self.assertRaises(RuntimeError), third_test.RunLog(ledger):
                raise RuntimeError("stopped before any score")
            with self.assertRaises(FileExistsError):
                third_test.RunLog(ledger)

    def test_training_files_are_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part in ("TSV", "Fingering"):
                (root/part).mkdir()
                for key in "ab":
                    (root/part/f"{key}.tsv").write_text(part + key)
            works = {"a": dict(train=True), "b": dict(train=False), "fe000": dict(train=True)}
            before = third_test.pianovam_digest(root, works)
            (root/"TSV"/"b.tsv").write_text("not read")
            self.assertEqual(third_test.pianovam_digest(root, works), before)
            (root/"Fingering"/"a.tsv").write_text("changed")
            self.assertNotEqual(third_test.pianovam_digest(root, works), before)

    def test_groups_are_the_unit_and_both_weightings_must_lead(self):
        totals = {1: 100, 2: 100, 3: 10}
        group = {1: "a", 2: "a", 3: "b"}
        table = {SYSTEM: dict(correct={1: 80, 2: 80, 3: 2}, failed={}),
                 "BEM-1": dict(correct={1: 50, 2: 50, 3: 5}, failed={})}
        result = third_test.summarize(table, totals, group)
        by = result["weighting"]
        self.assertEqual(result["groups"], 2)
        self.assertAlmostEqual(by["labels"]["systems"][SYSTEM]["agreement"], 162/210)
        self.assertAlmostEqual(by["groups"]["systems"][SYSTEM]["agreement"], .5)
        self.assertEqual(by["groups"]["systems"]["BEM-1"]["groups_ahead"], 1)
        self.assertFalse(result["ahead_of_others"])

    def test_our_other_networks_are_not_rivals(self):
        totals = {1: 100, 2: 100}
        cell = lambda n: dict(correct={1: n, 2: n}, failed={})
        table = {SYSTEM: cell(80), "BEM-1": cell(50), third_test.OURS[0]: cell(90)}
        result = third_test.summarize(table, totals, {1: "a", 2: "b"})
        self.assertTrue(result["ahead_of_others"])
        self.assertLess(result["weighting"]["labels"]["systems"][third_test.OURS[0]]["gain"], 0)
        table["BEM-1"] = cell(80)
        self.assertFalse(third_test.summarize(table, totals, {1: "a", 2: "b"})["ahead_of_others"])

    def test_failed_passages_have_no_correct_label(self):
        def works(notes):
            return [1]*len(notes)

        def breaks(notes):
            raise ValueError("no")
        notes = [(0., .5, 60, 0), (.5, 1., 62, 0)]
        table = third_test.count({"a": works, "b": breaks}, [(7, notes, [1, None])], {7: 1}, 1)
        self.assertEqual(table["a"]["correct"], {7: 1})
        self.assertEqual(table["b"]["correct"], {7: 0})
        self.assertEqual(sum(table["b"]["failed"].values()), 1)


if __name__ == "__main__":
    unittest.main()
