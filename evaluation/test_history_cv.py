import itertools
import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path

from history_checks import DEFAULT, compare_labels, moves, search, shared_sequences
from external import digest, name
from history_cv import by_pianist, check_folds, load_works, split, summarize, train, window_id
from predict import score
from speed import compare, line

BIN = os.environ.get("BCNO_BIN")


def segment(fingers):
    pitches = [60, 62, 64, 65, 67]
    return [((Decimal(i), Decimal(i + 1), Decimal(i + 1), p, 64), f)
            for i, (p, f) in enumerate(zip(pitches, fingers))]


class HistoryCV(unittest.TestCase):
    def test_folds_partition_recordings(self):
        groups = {str(i): f"piece {i//3}" for i in range(28)}
        folds = split(groups)
        self.assertEqual(sorted(k for f in folds for k in f), sorted(groups))
        self.assertEqual(folds, split(dict(reversed(groups.items()))))
        self.assertLessEqual(max(map(len, folds)) - min(map(len, folds)), 3)
        for piece in set(groups.values()):
            self.assertEqual(sum(any(groups[k] == piece for k in f) for f in folds), 1)

        with self.assertRaises(ValueError):
            split({"a": "x", "b": "x"}, 2)
        for folds in ([["a"], ["b"]], [["a", "b"]], [["a", "b"], ["b", "c"]]):
            with self.assertRaises(ValueError):
                check_folds(folds, {"a": "x", "b": "x", "c": "y"})

    def test_pianist_folds_need_one_named_pianist(self):
        def folds(*rows):
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp)/"metadata.json"
                file.write_text(json.dumps({str(i): dict(record_time=k, P1_name=a, P2_name=b)
                                            for i, (k, a, b) in enumerate(rows)}))
                return by_pianist(Path(tmp), dict(sha256={"metadata.json": digest(file)}),
                                  {"a", "b", "c"})
        a, b, c = ("a", "P", None), ("b", "Q", None), ("c", "P", None)
        self.assertEqual(folds(a, b, c, ("d", "R", None)), [["a", "c"], ["b"]])
        for bad in ((a, b), (a, b, c, c), (a, b, ("c", " ", None)), (a, b, ("c", None, None)),
                    (a, b, ("c", "P", "Q"))):
            with self.assertRaises(ValueError, msg=bad):
                folds(*bad)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"metadata.json").write_text("{}")
            with self.assertRaises(ValueError):
                by_pianist(Path(tmp), dict(sha256={"metadata.json": "0"}), set())

    def test_pianist_spelling_variants_never_train_across_held_fold(self):
        from unittest.mock import patch
        from history_cv import run_fold, fold_protocol
        self.assertEqual(fold_protocol(False), dict(protocol="pianovam-history-cv-v8", folds_by="work"))
        self.assertEqual(fold_protocol(True), dict(protocol="pianovam-history-cv-v9", folds_by="pianist",
                                                 performer_identity_rule="casefold-whitespace-v1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root/"metadata.json"
            rows = [
                ("a", "PERFORMER A", None),
                ("b", " performer  a ", ""),
                ("c", "Performer B", None),
                ("d", "Performer C", None),
            ]
            metadata.write_text(json.dumps({str(i): dict(record_time=k, P1_name=n, P2_name=p)
                                            for i, (k, n, p) in enumerate(rows)}))
            audit = dict(sha256={"metadata.json": digest(metadata)})
            keys = {r[0] for r in rows}
            folds = by_pianist(root, audit, keys)
            self.assertEqual(folds, [["a", "b"], ["c"], ["d"]])
            self.assertEqual(sorted(k for fold in folds for k in fold), sorted(keys))
            works = {"a": "work-a", "b": "work-b", "c": "work-c", "d": "work-a"}
            # Opaque short segment markers; no model, score or notes needed.
            data = {k: [(f"segment-{k}",)] for k in keys}
            seen = []

            def fake_train(binary, fitting, directory):
                seen.extend(fitting)
                model = directory/"model"
                model.write_bytes(b"placeholder")
                return model

            with patch("history_cv.train", side_effect=fake_train), patch("history_cv.bcno"):
                _, info = run_fold((0, folds[0], data, works, "unused", None, False, 0))
            self.assertEqual(seen, [("segment-c",)])
            self.assertEqual(info["recordings"], {"a": "work-a", "b": "work-b"})
            self.assertEqual(info["excluded_from_training"], ["d"])

    def test_pianist_unknown_or_ambiguous_metadata_rejected(self):
        from history_cv import pianist_key
        for unknown in ("", "  ", " N/A ", "None", "nAn", "-", "NOINFO", "unknown", 0, None):
            with self.subTest(value=unknown), self.assertRaises(ValueError):
                pianist_key(unknown)
        self.assertEqual(pianist_key(" Performer\t A "), "performer a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root/"metadata.json"
            row = dict(record_time="a", P1_name="Performer A", P2_name=False)
            metadata.write_text(json.dumps({"0": row}))
            with self.assertRaises(ValueError):
                by_pianist(root, dict(sha256={"metadata.json": digest(metadata)}), {"a"})
            row["P2_name"] = None
            second = dict(record_time="b", P1_name=" performer a ", P2_name=None)
            metadata.write_text(json.dumps({"0": row, "1": second}))
            with self.assertRaisesRegex(ValueError, "at least two normalized"):
                by_pianist(root, dict(sha256={"metadata.json": digest(metadata)}), {"a", "b"})
            del row["P2_name"]
            metadata.write_text(json.dumps({"0": row}))
            with self.assertRaises(ValueError):
                by_pianist(root, dict(sha256={"metadata.json": digest(metadata)}), {"a"})

    def test_work_manifest_fails_closed(self):
        rows = {"0": dict(record_time="a", composer="W. A. Mozart", piece="K. 545"),
                "1": dict(record_time="b", composer="Mozart", piece="Sonata K.545")}
        good = {r["record_time"]: dict(composer=r["composer"], piece=r["piece"],
                                       work="mozart: k.545") for r in rows.values()}

        def check(manifest, metadata=rows):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/"metadata.json").write_text(json.dumps(metadata))
                (root/"works").write_text(
                    manifest if isinstance(manifest, str) else json.dumps(manifest))
                audit = dict(sha256={"metadata.json": digest(root/"metadata.json")})
                return load_works(root, audit, root/"works", ["a", "b"])
        self.assertEqual(check(good), {"a": "mozart: k.545", "b": "mozart: k.545"})
        for bad in ({"a": good["a"]}, dict(good, c=good["a"]),
                    dict(good, a=dict(good["a"], piece="K 545")),
                    dict(good, a=dict(good["a"], work="")), dict(good, a=dict(good["a"], work=1)),
                    dict(good, a="work"), [],
                    dict(good, a=dict(good["a"], work="Mozart: K.545")),
                    json.dumps(good)[:-1] + ', "a": ' + json.dumps(good["a"]) + "}"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(good, dict(rows, **{"2": rows["0"]}))

    def test_summary_counts_failures_as_incorrect(self):
        rows = [("BEM-1 + history relaxed", "a", "w", 10, False, 8, (2, 1, 3)),
                ("BEM-1", "a", "w", 10, True, 0, None),
                ("HMM", "a", "w", 10, False, 5, None)]
        result = summarize(rows, {"a": "piece"})
        learned = result["BEM-1 + history relaxed"]
        self.assertEqual([learned[k] for k in ("covered", "released", "stretched_pairs",
                                                    "excess_semitones")], [10, 2, 1, 3])
        self.assertIsNone(result["HMM"]["released"])
        self.assertIsNone(result["BEM-1"]["released"])  # every window failed
        self.assertEqual(result["BEM-1"]["covered"], 0)
        self.assertEqual(result["BEM-1"]["accuracy"], 0)
        self.assertEqual(result["BEM-1"]["failed_windows"], 1)
        self.assertEqual(result["BEM-1"]["gain_ci95"], (0.8, 0.8))
        with self.assertRaises(ValueError):
            summarize(rows[:1] + [("BEM-1", "a", "other", 10, False, 5, (0, 0, 0))],
                      {"a": "piece"})

    def test_window_id_covers_every_note_and_label(self):
        base = segment([1, 2, 3, 4, 5])
        other = segment([1, 2, 3, 4, 4])
        self.assertEqual(window_id(base), window_id(segment([1, 2, 3, 4, 5])))
        self.assertNotEqual(window_id(base), window_id(other))
        moved = base[:4] + [((Decimal(4), Decimal(6), Decimal(6), 67, 64), 5)]
        self.assertNotEqual(window_id(base), window_id(moved))

    def test_coordinate_search_finds_better_weights(self):
        target = (4, 2, 0, 3, 5, 12, 6, 2, 10)
        weights, first, best = search(
            lambda w: -sum(abs(a - b) for a, b in zip(w, target)), random.Random(1))
        self.assertEqual((weights, first, best), (target, -18, 0))
        self.assertEqual(len(list(moves(DEFAULT))), 29)

    def test_shared_sequences(self):
        scale = list(range(60, 72))
        rows = shared_sequences(dict(a=scale, b=[50] + scale, c=[60, 61]*6),
                                dict(a="x", b="x", c="y"))
        self.assertEqual(rows[0], (1, 5, True, "a", "b"))
        self.assertEqual([r[0] for r in rows[1:]], [0, 0])

    def test_label_comparison(self):
        rows = [(1, 1), (-2, -3), (4, None), (None, 5), (3, -3)]
        self.assertEqual(compare_labels(rows), dict(human=4, both=3, equal=1, same_hand=2))

    @unittest.skipUnless(BIN, "BCNO_BIN not set")
    def test_speed_driver_checks_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Long enough to be polled: a five-note run can end before one reading.
            (root/"in.xml").write_bytes(score([
                (str(i), on, off, name(p), "0") for i, (on, off, p) in enumerate(line())]))
            rows = compare([BIN, BIN], root/"in.xml", [], 2, root)
            self.assertTrue(all(r["cpu_ms"] >= 0 for r in rows))
            fake = root/"fake"
            fake.write_text("#!/bin/sh\necho x > $2\n")
            fake.chmod(0o755)
            with self.assertRaises(ValueError):
                compare([BIN, fake], root/"in.xml", [], 1, root)
            with self.assertRaises(ValueError):
                compare([BIN, BIN], root/"in.xml", [], 0, root)

    @unittest.skipUnless(BIN, "BCNO_BIN not set")
    def test_smoothing_matches_direct_formula(self):
        rng = random.Random(5)
        corpus = []
        for _ in range(30):
            pitches = [rng.randrange(48, 80) for _ in range(8)]
            corpus.append([((Decimal(i), Decimal(i + 1), Decimal(i + 1), p, 64),
                            rng.randint(1, 5) * rng.choice((1, 1, -1)))
                           for i, p in enumerate(pitches)])
        pairs, triples = [], []
        for piece in corpus:
            for sign in (1, -1):
                # The left hand is reflected onto the right.
                seq = [(k[3] if sign == 1 else 124 - k[3], abs(f)) for k, f in piece if f * sign > 0]
                pairs += zip(seq, seq[1:])
                triples += zip(seq, seq[1:], seq[2:])
        black = {1, 3, 6, 8, 10}

        def step(a, b):
            return max(-24, min(24, b[0] - a[0]))

        def cost(p):
            return max(-5000, min(5000, -100 * math.log(p)))
        fingers, steps, colours = range(1, 6), range(-24, 25), [(a, b) for a in (0, 1) for b in (0, 1)]
        P = Counter((a[1], b[1], a[0] % 12 in black, b[0] % 12 in black, step(a, b)) for a, b in pairs)
        G, GF = Counter(a[1] for a, _ in pairs), Counter((a[1], b[1]) for a, b in pairs)
        GFD = Counter((a[1], b[1], step(a, b)) for a, b in pairs)
        expected = [[], []]
        for g, f, (x, y), d in itertools.product(fingers, fingers, colours, steps):
            blind = (GFD[g, f, d] + .5) / (GF[g, f] + 24.5) / 4
            expected[0].append(cost((GF[g, f] + 1) / (G[g] + 5)
                                    * (P[g, f, x, y, d] + 5*blind) / (GF[g, f] + 5)))
        E = Counter((a[1], b[1], c[1]) for a, b, c in triples)
        EG, M = Counter((a[1], b[1]) for a, b, _ in triples), Counter(b[1] for _, b, _ in triples)
        GF3, EF = Counter((b[1], c[1]) for _, b, c in triples), Counter((a[1], c[1]) for a, _, c in triples)
        EFD = Counter((a[1], c[1], step(a, c)) for a, _, c in triples)
        for e, g, f, d in itertools.product(fingers, fingers, fingers, steps):
            back = (GF3[g, f] + 1) / (M[g] + 5)
            ratio = (E[e, g, f] + 5*back) / (EG[e, g] + 5) / back
            expected[1].append(cost(ratio * (EFD[e, f, d] + .5) / (EF[e, f] + 24.5)))
        with tempfile.TemporaryDirectory() as tmp:
            lines = train(BIN, corpus, Path(tmp)).read_text().splitlines()[1:]
        for line, table in zip(lines, expected):
            actual = [int(v) for v in line.split()]
            self.assertEqual(len(actual), len(table))
            self.assertLess(max(abs(a - b) for a, b in zip(actual, table)), .501)

    @unittest.skipUnless(BIN, "BCNO_BIN not set")
    def test_hand_candidates_rerank_midi(self):
        from test_midi_cli import smf, EOT
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = train(BIN, [segment([2, 3, 4, 5, 5])] * 20, root)
            src = root/"input.mid"
            track = b"".join(bytes([0, 144, p, 64, 96, 128, p, 0]) for p in (60, 62))
            src.write_bytes(smf(0, track + EOT))
            dst = root/"out.json"
            cmd = [BIN, src, dst, "--auto-hands", "--beam", "64", "--history-model", model]

            def run(*options):
                subprocess.run(cmd + list(options), check=True, capture_output=True)
                result = json.loads(dst.read_bytes())
                dst.unlink()
                return result

            default = run()
            single = run("--hand-candidates", "1")
            ranked = run("--hand-candidates", "8")
            self.assertEqual(default["notes"], single["notes"])
            self.assertNotEqual([n["hand"] for n in default["notes"]],
                                [n["hand"] for n in ranked["notes"]])
            detailed = run("--hand-candidates", "8", "--candidate-details",
                           "--finger-bem-scale", "10", "--repeat-hand-weight", "250")
            self.assertEqual(detailed["hand_candidate_scores"], ranked["hand_candidate_scores"])
            for n in detailed["notes"]:
                self.assertEqual(n["candidate_fingers"][detailed["selected_hand_candidate"]-1],
                                 n["finger"] * (1 if n["hand"] == "right" else -1))
            src.write_bytes(smf(0, track[:8] * 2 + EOT))
            plain = run("--hand-candidates", "8", "--finger-bem-scale", "0")
            repeat = run("--hand-candidates", "8", "--finger-bem-scale", "0",
                         "--repeat-hand-weight", "250")
            self.assertIn(1, repeat["repeat_hand_switches"])
            self.assertEqual(repeat["hand_candidate_scores"],
                             [s + 250 * c for s, c in zip(plain["hand_candidate_scores"],
                                                          repeat["repeat_hand_switches"])])
            scores = ranked["hand_candidate_scores"]
            self.assertEqual(len(scores), 4)  # RR, RL, LR, LL despite finger variants
            self.assertEqual(scores[0], single["hand_candidate_scores"][0])
            self.assertEqual(scores.count(min(scores)), 2)
            self.assertEqual(ranked["selected_hand_candidate"], scores.index(min(scores)) + 1)
            self.assertEqual(ranked["refingering_cost"], min(scores))
            for args in (cmd + ["--candidate-details"], cmd + ["--repeat-hand-weight", "2"],
                         cmd + ["--finger-bem-scale", "11"],
                         cmd[:-2] + ["--hand-candidates", "2"],
                         cmd + ["--hand-candidates", "0"], cmd + ["--hand-candidates", "9"],
                         cmd + ["--hand-candidates", "1", "--hand-candidates", "2"]):
                self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
                self.assertFalse(dst.exists())

    @unittest.skipUnless(BIN, "BCNO_BIN not set")
    def test_trained_model_changes_fingering(self):
        # An unusual but playable pattern, repeated until it outweighs BEM-1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = train(BIN, [segment([2, 3, 4, 5, 5])] * 200, root)
            again = root/"again"
            again.mkdir()
            self.assertEqual(train(BIN, [segment([2, 3, 4, 5, 5])] * 200, again).read_bytes(),
                             model.read_bytes())
            source = root/"in.xml"
            from external import bcno, to_notes
            notes = to_notes(segment([1] * 5))
            plain, learned = bcno(BIN)(notes), bcno(BIN, "--history-model", model)(notes)
            self.assertNotEqual(plain, learned)
            source.write_bytes((root/"0.xml").read_bytes())
            joint = root/"joint.json"
            subprocess.run([BIN, source, joint, "--auto-hands", "--history-model", model],
                           check=True, capture_output=True)
            data = json.loads(joint.read_bytes())
            self.assertIn("refingering_cost", data)
            self.assertEqual([n["finger"] for n in data["notes"]], [2, 3, 4, 5, 5])
            for extra in (["--classic"], ["--context-model", model]):
                run = subprocess.run([BIN, source, root/"out.xml", "--history-model", model, *extra],
                                     capture_output=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse((root/"out.xml").exists())
            (root/"bad").write_text("BEM-1-history-v1\n0\n0\n")
            run = subprocess.run([BIN, source, root/"out.xml", "--history-model", root/"bad"],
                                 capture_output=True)
            self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
