import unittest

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import external
from external import (COMMITS, attempt, bcno, bootstrap, broken_limits, by_hand, check_audit, chirality_hmm,
                      evaluate, fraction, group_onsets,
                      verify_clone, verify_file, without_fingering)
from pianovam import REVISION


class ContextModelNameTests(unittest.TestCase):
    def test_ambiguous_context_model_names_refused_before_io(self):
        # Path labels only: no actual score, model or external corpus.
        for paths in [
            ("a/model.bem2", "b/model.bem2"),
            ("a/model.bem2", "a/model.bem2"),
            ("a/model.bem2", "b/model relaxed.bem2"),
            ("b/model relaxed.bem2", "a/model.bem2"),
            ("a/model.bem2", "ok/other.bem2", "b/model.bem2"),
        ]:
            argv = ["external.py", "unused", "unused", "unused", "unused"]
            for path in paths:
                argv.extend(("--context-model", path))
            errors = io.StringIO()
            with self.subTest(paths=paths), patch.object(sys, "argv", argv), \
                 patch.object(Path, "read_text") as read_text, \
                 patch.object(Path, "read_bytes") as read_bytes, \
                 patch.object(Path, "open") as opened, \
                 patch.object(external, "load") as load, \
                 patch.object(external, "evaluate") as evaluate, \
                 redirect_stderr(errors):
                with self.assertRaises(SystemExit) as error:
                    external.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("context model comparison names collide", errors.getvalue())
                for call in (read_text, read_bytes, opened, load, evaluate):
                    call.assert_not_called()

    def test_unique_context_model_names_preserve_report_order_and_hashes(self):
        # Run the actual CLI orchestration with opaque file bytes and a mocked
        # corpus/evaluator; no musical material or trained models are used.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root/"audit.json"
            audit.write_text(json.dumps({"counts": {"human_labelled": 0}}))
            binary = root/"binary"
            binary.write_bytes(b"opaque-binary")
            models = [root/"alpha.bem2", root/"beta.bem2"]
            for i, path in enumerate(models):
                path.write_bytes(f"opaque-{i}".encode())
            for count in range(3):
                selected = models[:count]
                output = root/f"result-{count}.json"
                argv = ["external.py", str(root), str(audit), str(binary), str(output)]
                for path in selected:
                    argv.extend(("--context-model", str(path)))
                with self.subTest(count=count), patch.object(sys, "argv", argv), \
                     patch.object(external, "check_audit"), \
                     patch.object(external, "load", return_value=[]), \
                     patch.object(external, "bcno", side_effect=lambda *args: args) as bcno, \
                     patch.object(external, "evaluate", return_value={}) as evaluate, \
                     redirect_stdout(io.StringIO()):
                    external.main()
                expected = {
                    "classic": (binary.resolve(), "--classic"),
                    "BEM-1": (binary.resolve(), "--strict"),
                    "BEM-1 relaxed": (binary.resolve(),),
                }
                for path in selected:
                    expected["BEM-2 " + path.stem] = (
                        binary.resolve(), "--strict", "--context-model", path.resolve())
                    expected["BEM-2 " + path.stem + " relaxed"] = (
                        binary.resolve(), "--context-model", path.resolve())
                self.assertEqual(list(evaluate.call_args.args[1].items()), list(expected.items()))
                self.assertEqual(bcno.call_count, len(expected))
                report = json.loads(output.read_text())
                expected_hashes = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in selected}
                self.assertEqual(list(report["model_sha256"].items()), list(expected_hashes.items()))
                self.assertEqual(report["binary_sha256"],
                                 hashlib.sha256(binary.read_bytes()).hexdigest())
                self.assertEqual(report["results"], {})


class ExternalTests(unittest.TestCase):
    def test_grouping_is_per_hand_and_anchored_to_first_onset(self):
        notes = [(1.0, 2.0, 60, 0), (1.02, 2.0, 64, 0), (1.04, 2.0, 67, 0), (1.01, 2.0, 40, 1)]
        self.assertEqual([n[0] for n in group_onsets(notes)], [1.0, 1.0, 1.04, 1.01])

    def test_by_hand_restores_input_order_and_sign(self):
        notes = [(2.0, 3.0, 60, 0), (1.0, 2.0, 40, 1), (1.0, 2.0, 62, 0), (1.0, 2.0, 60, 0)]
        self.assertEqual(by_hand(notes, lambda part, hand: list(range(1, len(part) + 1))),
                         [3, -1, 2, 1])
        with self.assertRaises(ValueError):
            by_hand(notes, lambda part, hand: [0] * len(part))

    def test_failures_count_as_incorrect(self):
        def segment(pitches):
            return [((float(i), i + 0.5, i + 0.5, p, 64), 1) for i, p in enumerate(pitches)]
        cases = [("a", segment([60, 62]), [1, None]), ("b", segment([64]), [1])]

        def partial(notes):
            if len(notes) == 1:
                raise ValueError
            return [1, 1]
        report = evaluate(cases, {"BEM-1": partial, "x": lambda n: [1] * len(n)},
                          {"a": 2, "b": 1, "c": 1})["raw"]
        self.assertEqual((report["BEM-1"]["accuracy"], report["x"]["accuracy"]), (0.25, 0.5))
        self.assertEqual(report["BEM-1"]["covered"], 1)
        self.assertEqual(report["x"]["accuracy_where_bem1_solves"], 1.0)

    def test_unscored_labels_stay_in_every_interval(self):
        # Recording b has 9 labels outside every window.
        cases = [("a", [((0.0, 0.5, 0.5, 60, 64), 1)], [1]),
                 ("b", [((0.0, 0.5, 0.5, 60, 64), 1)], [1])]
        systems = {"BEM-1": lambda n: [2], "x": lambda n: [1]}
        row = evaluate(cases, systems, {"a": 1, "b": 10})["raw"]["x"]
        self.assertEqual(row["accuracy"], 2 / 11)
        self.assertEqual(row["minus_bem1_ci95"], (0.1, 1.0))
        with self.assertRaises(ValueError):
            evaluate([("a", cases[0][1], [1, 1])], systems, {"a": 1})

    def test_malformed_predictions_are_failures(self):
        right, left = [(0.0, 1.0, 60, 0)], [(0.0, 1.0, 60, 1)]
        for notes, fingers in [(right, []), (right, [1, 1]), (right, [-1]), (right, [6]),
                               (right, [0]), (left, [1]), (right, [True]), (right, [1.0]),
                               (right, [None])]:
            self.assertEqual(attempt(lambda _: fingers, notes)[:2], (None, "InvalidPrediction"))
        self.assertEqual(attempt(lambda _: [-1], left)[:2], ([-1], None))

    def test_declined_hands_are_counted_separately(self):
        segment = [((0.0, 0.5, 0.5, 60, 64), 1), ((0.0, 0.5, 0.5, 40, 64), -1)]

        def declines_left(notes):
            return by_hand(notes, lambda part, hand: None if hand else [1] * len(part))
        row = evaluate([("a", segment, [1, -3])], {"BEM-1": declines_left}, {"a": 2})["raw"]
        self.assertEqual((row["BEM-1"]["correct"], row["BEM-1"]["defaulted"],
                          row["BEM-1"]["defaulted_correct"]), (2, 1, 1))

    def test_hmm_adapter_defaults_on_none_and_empty_decodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)/"src"/"chirality"/"hmm"
            package.mkdir(parents=True)
            (package.parent/"__init__.py").touch()
            (package/"__init__.py").touch()
            (package/"pig.py").write_text("def PIGNote(*a): return a\n")
            (package/"model.py").write_text(
                "class FingeringHMM:\n"
                "    def __init__(self, order): pass\n"
                "    def fit(self, pieces): return self\n"
                "    def decode_hand(self, notes, hand): return [] if hand else None\n")
            before = set(sys.modules)
            try:
                predict = chirality_hmm(Path(tmp), 1, [])
            finally:
                sys.path.remove(str(Path(tmp)/"src"))
                for module in set(sys.modules) - before:
                    if module.split(".")[0] == "chirality":
                        del sys.modules[module]
            result = attempt(predict, [(0.0, 1.0, 60, 0), (0.0, 1.0, 40, 1)])
            self.assertEqual((result[0], result[1], result[3]), ([3, -3], None, [0, 1]))

    def test_common_accuracy_without_strict_successes(self):
        def fails(notes):
            raise ValueError
        case = ("a", [((0.0, 0.5, 0.5, 60, 64), 1)], [1])
        row = evaluate([case], {"BEM-1": fails}, {"a": 1})["raw"]["BEM-1"]
        self.assertEqual(fraction(row["accuracy_where_bem1_solves"]), "n/a")

    def test_incomplete_corpus_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["TSV/h.tsv", "Fingering/h.tsv", "Fingering_GT/h.tsv",
                     "TSV/t.tsv", "Fingering/t.tsv"]
            for name in names:
                (root/name).parent.mkdir(exist_ok=True)
                (root/name).touch()
            audit = dict(expected_revision=REVISION, sha256=dict.fromkeys(names, ""),
                         counts={"train_recordings": 1},
                         splits={"h": {"role": "excluded"}, "t": {"role": "train"}})
            check_audit(root, audit)
            for name in names:
                (root/name).unlink()
                with self.assertRaises(ValueError):
                    check_audit(root, audit)
                (root/name).touch()

    def test_score_comparison_ignores_only_fingering(self):
        def parse(pitch, extra=""):
            return without_fingering(ET.fromstring(
                f"<m><note id='n0'><pitch>{pitch}</pitch><duration>2</duration>{extra}</note></m>"))
        marks = "<notations><technical><fingering>1</fingering></technical></notations>"
        self.assertEqual(parse("C"), parse("C", marks))
        self.assertNotEqual(parse("C"), parse("D", marks))

    def test_bcno_generated_score_integrity_and_relaxation(self):
        import external

        notes = [(0., .1, 60, 0), (1., 1.1, 48, 1)]
        for mode in ("valid", "cursor", "rewrite_input", "extra_notation", "malformed"):
            with self.subTest(mode=mode):
                def fake(cmd, **kwargs):
                    src, dst = map(Path, cmd[1:3])
                    tree = ET.parse(src)
                    if mode == "malformed":
                        dst.write_text("<broken>")
                        return
                    if mode == "cursor":
                        tree.find(".//forward/duration").text = "100"
                    elif mode == "rewrite_input":
                        tree.find(".//note/pitch/step").text = "G"
                        tree.find(".//note/staff").text = "2"
                        tree.write(src)
                    for note in tree.findall(".//note"):
                        technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                        ET.SubElement(technical, "fingering").text = "1"
                    if mode == "extra_notation":
                        ET.SubElement(tree.find(".//notations"), "articulations")
                    ET.indent(tree)
                    tree.write(dst, encoding="utf-8", xml_declaration=True)
                with patch("external.subprocess.run", side_effect=fake):
                    result = attempt(bcno("fake", "--strict"), notes)
                self.assertEqual(result[:2], ([1, -1], None) if mode == "valid"
                                 else (None, "ValueError"))

        # The shared structure checker must not reject a legitimate relaxed
        # result, and must leave the independent broken-limit check in place.
        chord = [(0., 1., 60, 0), (0., 1., 79, 0)]
        valid_record = dict(ticks_per_quarter=500000, released=[], stretched=[
            dict(hand="right", onset_tick=0, pitches=[60, 79], fingers=[1, 5],
                 excess_semitones=4)])
        for mode in ("valid", "missing", "wrong", "strict"):
            with self.subTest(relaxation=mode):
                def relaxed_fake(cmd, **kwargs):
                    src, dst = map(Path, cmd[1:3])
                    tree = ET.parse(src)
                    for note, finger in zip(tree.findall(".//note"), ("1", "5")):
                        technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                        ET.SubElement(technical, "fingering").text = finger
                    record = valid_record if mode != "wrong" else dict(valid_record, stretched=[])
                    prefix = ("" if mode == "missing" else
                              f"<!--bcno-apf-relaxation-v1 {json.dumps(record)} -->")
                    dst.write_bytes(prefix.encode() + ET.tostring(tree.getroot(), encoding="utf-8"))
                options = ("--strict",) if mode == "strict" else ()
                with patch("external.subprocess.run", side_effect=relaxed_fake):
                    result = attempt(bcno("fake", *options), chord)
                self.assertEqual(result[:2], ([1, 5], None) if mode == "valid"
                                 else (None, "ValueError"))
                self.assertEqual(external._broken, [0, 1, 4] if mode == "valid" else [])

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_bcno_native_generated_score_integrity(self):
        import external

        binary = os.environ["BCNO_BIN"]
        notes = [(0., .1, 60, 0), (1., 1.1, 48, 1)]
        chord = [(0., 1., 60, 0), (0., 1., 79, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "constant.bem2"
            model.write_text(
                "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150\n"
                "span displacement non_thumb_crossing thumb_pass short_black "
                "rapid_repetition three_note speed_excess same_finger_pitch\n"
                + "".join(f"{row} 2 2 16 3 5 12 6 2 10\n" for row in
                          ("single_normal", "chord_normal", "single_short", "chord_short")),
                encoding="utf-8")
            context = ("--context-model", model)
            for options in (("--classic",), ("--strict",), ("--strict", *context)):
                result = attempt(bcno(binary, *options), notes)
                self.assertIsNone(result[1])
                self.assertEqual(len(result[0]), 2)
                self.assertIn(result[0][0], range(1, 6))
                self.assertIn(result[0][1], range(-5, 0))
                self.assertEqual(external._broken, [0, 0, 0])
            for options in ((), context):
                result = attempt(bcno(binary, *options), chord)
                self.assertEqual(result[:2], ([1, 5], None))
                self.assertEqual(external._broken, [0, 1, 4])
                self.assertIsNotNone(attempt(bcno(binary, "--strict", *options), chord)[1])

    def test_relaxation_record_is_validated(self):
        # C4 is released when G5 starts; the left hand stretches a chord.
        notes = [(0, 9, 60, 0), (4, 9, 79, 0), (0, 4, 40, 1), (0, 4, 60, 1)]
        fingers = [1, 5, 5, 1]
        release = dict(hand="right", pitch=60, finger=1, onset_tick=0, written_end_tick=9,
                       release_tick=4)
        stretch = dict(hand="left", onset_tick=0, pitches=[40, 60], fingers=[5, 1],
                       excess_semitones=5)
        record = dict(ticks_per_quarter=500000, released=[release], stretched=[stretch])

        def check(value, copies=1):
            mark = f"<!--bcno-apf-relaxation-v1 {json.dumps(value)} -->"
            return broken_limits(mark*copies + "<score/>", notes, fingers)
        self.assertEqual(broken_limits("<score/>", notes[:1] + notes[2:3], [1, 5]), (0, 0, 0))
        with self.assertRaises(ValueError):  # a missing record hides broken limits
            broken_limits("<score/>", notes, fingers)
        with self.assertRaises(ValueError):  # crossed fingers inside a chord
            broken_limits("<score/>", notes[2:], [1, 5])
        self.assertEqual(check(record), (1, 1, 5))
        bad = [dict(record, extra=1), dict(record, released=[], stretched=[]),
               dict(record, released=[]), dict(record, stretched=[]), [], None,
               dict(record, released=[release]*2), dict(record, stretched=[stretch]*2)]
        bad += [dict(record, ticks_per_quarter=v) for v in (0, True, 500000.0, 1)]
        bad += [dict(record, released=[dict(release, **{k: v})]) for k, v in (
            ("hand", "left"), ("hand", 0), ("pitch", 61), ("finger", 2), ("finger", True),
            ("onset_tick", 1), ("written_end_tick", 8), ("release_tick", 9), ("release_tick", 5))]
        bad += [dict(record, stretched=[dict(stretch, **{k: v})]) for k, v in (
            ("excess_semitones", 0), ("excess_semitones", 4), ("excess_semitones", "right"),
            ("excess_semitones", 1.5), ("excess_semitones", True),
            ("excess_semitones", float("nan")), ("pitches", [60, 40]), ("pitches", [40]),
            ("fingers", [4, 1]), ("onset_tick", 4))]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                check(value)
        with self.assertRaises(ValueError):
            check(record, copies=2)
        # The same release in the left hand, mirrored around 62.
        left = dict(release, hand="left", pitch=64)
        mark = "<!--bcno-apf-relaxation-v1 " + json.dumps(
            dict(record, released=[left], stretched=[])) + " -->"
        hand = [(0, 9, 64, 1), (4, 9, 45, 1)]
        self.assertEqual(broken_limits(mark, hand, [1, 5]), (1, 0, 0))
        for text in (mark.replace("left", "right"), mark.replace("64", "60"),
                     mark.replace('"pitch": 64', '"pitch": 64, "pitch": 64')):
            with self.assertRaises(ValueError):
                broken_limits(text, hand, [1, 5])
        for text in ("<!--bcno-apf-relaxation-v2 {} -->", "<!--bcno-apf-relaxation-v1 {-->"):
            with self.assertRaises(ValueError):
                broken_limits(text, notes, fingers)

    def test_provenance_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights"
            path.write_text("changed")
            with self.assertRaises(ValueError):
                verify_file(path, "0" * 64)
            subprocess.run(["git", "init", "-q", tmp], check=True)
            subprocess.run(["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                            "commit", "-q", "--allow-empty", "-m", "x"], check=True)
            with self.assertRaises(ValueError):
                verify_clone(next(iter(COMMITS)), Path(tmp))

    def test_bootstrap_of_constant_difference(self):
        self.assertEqual(bootstrap([2, 2], [1, 1], [10, 10], draws=100), (0.1, 0.1))


if __name__ == "__main__":
    unittest.main()
