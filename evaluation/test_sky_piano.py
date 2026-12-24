import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import hand_model
    import recurrent_model
    import sky_piano
    import training_record
    import torch

HEAD = "onset,offset,pitch,hand,finger,finger_name,distance_mm\n"


@unittest.skipUnless(HAS_TORCH, "needs torch")
class SkyPianoTest(unittest.TestCase):
    def rows(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"x.csv"
            path.write_text(HEAD + text)
            return sky_piano.read(path)

    def test_only_accepted_labels_count(self):
        rows = self.rows("1.0,1.5,64,R,2,RIF,\n0.5,0.9,40,L,5,LLF,\n"
                         "1.0,1.5,43,,,LMF,\n1.0,1.2,66,,,,\n")
        self.assertEqual(rows, [(.5, .9, 40, 1, 5), (1., 1.5, 43, 1, 0), (1., 1.5, 64, 0, 2),
                                (1., 1.2, 66, 0, 0)])

    def test_rows_of_one_attack_are_joined(self):
        for text, expected in (
                # An exact copy, and one in the same millisecond that is held longer.
                ("0.5,0.9,60,R,1,RTF,\n0.5,0.9,60,R,1,RTF,\n", (.5, .9, 60, 0, 1)),
                ("0.5001,0.9,60,R,1,RTF,\n0.5003,1.2,60,R,1,RTF,\n", (.5, 1.2, 60, 0, 1)),
                # One label is enough; two different ones are none.
                ("0.5,0.9,60,,,LTF,\n0.5,0.9,60,R,1,RTF,\n", (.5, .9, 60, 0, 1)),
                ("0.5,0.9,60,R,2,RIF,\n0.5,0.9,60,R,1,RTF,\n", (.5, .9, 60, 0, 0))):
            for lines in (text, "".join(reversed(text.splitlines(True)))):
                self.assertEqual(self.rows(lines), [expected])
        # Different hands leave the hand to the nearest labelled note.
        self.assertEqual(self.rows("0.5,0.9,60,R,2,RIF,\n0.5,0.9,60,L,2,LIF,\n"
                                   "0.6,0.9,55,L,4,LRF,\n")[0], (.5, .9, 60, 1, 0))
        # The next millisecond is another attack, and ends the one before.
        self.assertEqual(self.rows("0.5,0.9,60,R,1,RTF,\n0.501,0.8,60,R,2,RIF,\n"),
                         [(.5, .501, 60, 0, 1), (.501, .8, 60, 0, 2)])

    def test_piece_without_any_hand_is_an_error(self):
        for text in ("", "0.5,0.9,60,,,,\n0.6,0.9,62,,,,\n",
                     "0.5,0.9,60,R,1,RTF,\n0.5,0.9,60,L,1,LTF,\n"):
            with self.assertRaisesRegex(ValueError, "no attack has a known hand"):
                self.rows(text)
        # A rejected label still names a hand.
        self.assertEqual(self.rows("0.5,0.9,60,,,LTF,\n0.6,0.9,62,,,,\n"),
                         [(.5, .9, 60, 1, 0), (.6, .9, 62, 1, 0)])

    def test_passages_keep_onsets_whole(self):
        rows = [(i//3, i//3 + 1, 60 + i % 3, 0, 1) for i in range(800)]
        parts = list(sky_piano.cut(rows))
        self.assertEqual(sum(parts, []), rows)
        self.assertLessEqual(max(map(len, parts)), hand_model.PASSAGE)
        self.assertTrue(all(a[-1][0] < b[0][0] for a, b in zip(parts, parts[1:])))

    @unittest.skipUnless(BIN, "needs BCNO_BIN")
    def test_every_method_answers_every_attack_and_a_record_scores_once(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"sky/a").mkdir(parents=True)
            text = "".join(f"{i*.5},{i*.5 + .4},{60 + i % 5},R,{i % 5 + 1},RTF,\n"*(1 + i % 2)
                           + f"{i*.5},{i*.5 + .4},{45 + i % 3},L,2,LIF,\n" for i in range(20))
            piece = root/"sky/a/fingering_events.csv"
            piece.write_text(HEAD + text)
            works = {"p": dict(work="P", train=True), "q": dict(work="Q", train=False)}
            (root/"works").write_text(json.dumps(works))
            (root/"same").write_text(json.dumps({"a": ["q"]}))
            for name, model in (("hands", hand_model.dump([hand_model.HandNetwork(4)])),
                                ("net", recurrent_model.dump([recurrent_model.Network()]))):
                training_record.save(root/name, lambda: (model, training_record.about(
                    {"p": [(0, 1, 60, 0, 1)]}, root/"works", works)))
            files = dict(binary=Path(BIN).resolve(), hands=root/"hands", networks=root/"net",
                         recurrent=root/"net", works=root/"works", same=root/"same")
            row = sky_piano.evaluate(files["binary"], sky_piano.read(piece), files)
            self.assertEqual((row["attacks"], row["labels"]), (40, 40))
            for name in sky_piano.FREE:
                self.assertEqual(row["right"][f"answered, {name}"], 40, name)
            self.assertFalse(any(t.get("failed") for t in row["tally"].values()))

            def main(step, output=()):
                argv = ["x", step, root/"sky", root/"record", *output,
                        *(v for k, f in files.items() for v in (f"--{k}", f))]
                with patch.object(sys, "argv", list(map(str, argv))), \
                        patch.object(sky_piano, "source", return_value="commit"), \
                        patch("builtins.print") as shown:
                    sky_piano.main()
                return [" ".join(map(str, c.args)) for c in shown.call_args_list]
            # A piece without accepted labels is N/A; without any label, nothing starts.
            other = root/"sky/b/fingering_events.csv"
            other.parent.mkdir()
            other.write_text(HEAD + "0.5,0.9,60,,,RTF,\n0.6,0.9,62,,,RIF,\n")
            (root/"same").write_text(json.dumps({"a": ["q"], "b": []}))
            piece.write_text(other.read_text())
            with self.assertRaisesRegex(ValueError, "no piece has an accepted label"):
                main("freeze")
            for same in ({"a": ["p"]}, {"a": ["unknown"]}, {}):
                same = same and {**same, "b": []}
                (root/"same").write_text(json.dumps(same))
                with self.assertRaises(ValueError):
                    main("freeze")
            self.assertFalse((root/"record").exists())
            piece.write_text(HEAD + text)
            (root/"same").write_text(json.dumps({"a": ["q"], "b": []}))
            main("freeze")
            with self.assertRaises(FileExistsError):
                main("freeze")
            piece.write_text(HEAD + text + "20,21,60,R,1,RTF,\n")
            with self.assertRaises(ValueError):
                main("score", output=[root/"o1"])
            piece.write_text(HEAD + text)
            lines = main("score", output=[root/"o1"])
            self.assertIn("b 2 attacks 0 labels", lines)
            self.assertIn("all 42 attacks 40 labels", lines)
            self.assertEqual(sum("N/A" in v for v in lines), len(row["right"]))
            with self.assertRaises(FileExistsError):
                main("score", output=[root/"o2"])
            self.assertFalse((root/"o2").exists())


if __name__ == "__main__":
    unittest.main()
