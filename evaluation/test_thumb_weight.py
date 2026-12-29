import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import thumb_weight

BINARY = Path(os.environ.get("BCNO_BIN", Path(__file__).resolve().parent.parent/"target"/"release"/"bcno-apf"))
STEP = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}


def score(pitches, fingers):
    notes = ""
    for p, f in zip(pitches, fingers):
        name, alter = (STEP[p % 12], 0) if p % 12 in STEP else (STEP[p % 12 - 1], 1)
        mark = f"<notations><technical><fingering>{f}</fingering></technical></notations>" if f else ""
        notes += (f"<note><pitch><step>{name}</step><alter>{alter}</alter><octave>{p//12 - 1}</octave>"
                  f"</pitch><duration>1</duration><staff>1</staff>{mark}</note>")
    text = ("<score-partwise><part id='P1'><measure><attributes><divisions>1</divisions>"
            f"<staves>2</staves></attributes>{notes}</measure></part></score-partwise>")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("META-INF/container.xml",
                   "<container><rootfiles><rootfile full-path='s.xml'/></rootfiles></container>")
        z.writestr("s.xml", text)
    return data.getvalue()


SCALE = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
FINGERS = [1, 2, 3, 1, 2, 3, 4, 5, 4, 3, 2, 1, 3, 2, 1]


def entry(number, data, path, **extra):
    return dict(number=number, path=path, sha256=hashlib.sha256(data).hexdigest(),
                notes=len(SCALE), labels=len(SCALE), group=f"score {number}", **extra)


class ThumbWeight(unittest.TestCase):
    def test_default_weights_are_read_from_the_source(self):
        base = thumb_weight.default_weights()
        self.assertEqual(len(base), 9)
        self.assertEqual(thumb_weight.weights_text(base, 1).split()[0], "BEM-1-semitone-v2")
        self.assertEqual(int(thumb_weight.weights_text(base, 1).split()[1 + thumb_weight.THUMB]), 1)
        self.assertEqual(thumb_weight.weights_text(base, base[thumb_weight.THUMB]).split()[1:],
                         [str(v) for v in base])

    def test_both_layouts_and_refusals(self):
        data = score(SCALE, FINGERS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"mxl"/"1").mkdir(parents=True)
            (root/"mxl"/"1"/"a.mxl").write_bytes(data)
            (root/"0002.mxl").write_bytes(data)
            corpus = [entry(1, data, "mxl/1/a.mxl"), entry(2, data, "missing.mxl"),
                      dict(number=3, path="x", sha256="0", refused="too few labels")]
            cases, totals, group = thumb_weight.cases_of(root, corpus)
            self.assertEqual(totals, {1: len(SCALE), 2: len(SCALE)})
            self.assertEqual(group, {1: "score 1", 2: "score 2"})
            self.assertEqual(len(cases), 2)
            with self.assertRaisesRegex(ValueError, "not the listed file"):
                thumb_weight.cases_of(root, [dict(entry(1, data, "mxl/1/a.mxl"), sha256="0")])
            with self.assertRaisesRegex(ValueError, "does not match"):
                thumb_weight.cases_of(root, [dict(entry(1, data, "mxl/1/a.mxl"), labels=3)])
            with self.assertRaises(FileNotFoundError):
                thumb_weight.cases_of(root, [entry(4, data, "none.mxl")])

    def test_summary_compares_with_the_first_weight(self):
        table = {"thumb 3": dict(correct={1: 5, 2: 4}, failed={}),
                 "thumb 1": dict(correct={1: 7, 2: 4}, failed={})}
        labels = {"thumb 3": [1, 2, 3, 4], "thumb 1": [1, 3, 3, None]}
        result = thumb_weight.summarize(table, labels, {1: 10, 2: 10}, {1: "a", 2: "b"}, "thumb 3")
        rows = result["weighting"]["labels"]
        self.assertAlmostEqual(rows["thumb 3"]["agreement"], 9/20)
        self.assertAlmostEqual(rows["thumb 1"]["gain"], 2/20)
        self.assertEqual((rows["thumb 1"]["groups_ahead"], rows["thumb 1"]["groups_behind"]), (1, 0))
        self.assertEqual(result["changed_labels"], {"thumb 1": dict(finger=1, failed_in_one=1)})

    @unittest.skipUnless(BINARY.is_file(), "needs a release build")
    def test_a_thumb_weight_changes_the_fingers(self):
        up = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84]
        tune = up + up[-2::-1]
        data = score(tune, [1]*len(tune))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"0001.mxl").write_bytes(data)
            item = dict(entry(1, data, "x.mxl"), notes=len(tune), labels=len(tune))
            cases, totals, group = thumb_weight.cases_of(root, [item])
            base = thumb_weight.default_weights()
            systems = {}
            for w in (3, 1000):
                path = root/f"w{w}.txt"
                path.write_text(thumb_weight.weights_text(base, w), encoding="utf-8")
                systems[f"thumb {w}"] = thumb_weight.bcno(BINARY, "--weights", path)
            table, labels = thumb_weight.count(systems, cases, totals, 1)
        result = thumb_weight.summarize(table, labels, totals, group, "thumb 3")
        # A two-octave scale passes the thumb; a heavy weight avoids it with other fingers.
        self.assertGreater(result["changed_labels"]["thumb 1000"]["finger"], 0)
        self.assertEqual(result["changed_labels"]["thumb 1000"]["failed_in_one"], 0)
        self.assertGreater(labels["thumb 3"].count(1), labels["thumb 1000"].count(1))

    def test_source_commit(self):
        found = thumb_weight.source_commit()
        if found is not None:
            self.assertRegex(found["commit"], "^[0-9a-f]{40}$")

    @unittest.skipUnless(BINARY.is_file(), "needs a release build")
    def test_runs_the_binary_with_each_weight(self):
        data = score(SCALE, FINGERS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"0001.mxl").write_bytes(data)
            cases, totals, group = thumb_weight.cases_of(root, [entry(1, data, "x.mxl")])
            base = thumb_weight.default_weights()
            systems = {}
            for w in (3, 1):
                path = root/f"w{w}.txt"
                path.write_text(thumb_weight.weights_text(base, w), encoding="utf-8")
                systems[f"thumb {w}"] = thumb_weight.bcno(BINARY, "--weights", path)
            table, labels = thumb_weight.count(systems, cases, totals, 1)
        for name in systems:
            self.assertEqual(table[name]["failed"], {})
            self.assertEqual(len(labels[name]), len(SCALE))
            self.assertLessEqual(table[name]["correct"][1], len(SCALE))


if __name__ == "__main__":
    unittest.main()
