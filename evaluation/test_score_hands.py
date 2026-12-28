import io
import json
import tempfile
import types
import unittest
import unittest.mock
import zipfile
from pathlib import Path

try:
    import numpy as np
    import joint_model
    import score_hands
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "torch"):
        raise
    score_hands = None


def score(tune, bass=48, finger=None):
    """An .mxl file with one quarter note of the tune and one of the bass at a time."""
    def note(pitch, staff):
        octave, step = divmod(pitch, 12)
        name, alter = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0), ("F", 1), ("G", 0),
                       ("G", 1), ("A", 0), ("A", 1), ("B", 0)][step]
        mark = (f"<notations><technical><fingering>{finger}</fingering></technical></notations>"
                if finger and staff == 1 else "")
        return (f"<note><pitch><step>{name}</step><alter>{alter}</alter><octave>{octave - 1}</octave></pitch>"
                f"<duration>1</duration><voice>{staff}</voice><staff>{staff}</staff>{mark}</note>")
    bars = "".join(f"<measure number='{i}'>" + ("<attributes><divisions>1</divisions><staves>2</staves></attributes>"
                                                if not i else "")
                   + note(p, 1) + "<backup><duration>1</duration></backup>" + note(bass + i % 3, 2) + "</measure>"
                   for i, p in enumerate(tune))
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("META-INF/container.xml", "<container><rootfiles><rootfile full-path='a.xml'/></rootfiles></container>")
        archive.writestr("a.xml", f"<score-partwise><part id='P1'>{bars}</part></score-partwise>")
    return data.getvalue()


def melody(seed, size=80):
    return [int(v) for v in np.random.default_rng(seed).integers(65, 85, size)]


@unittest.skipUnless(score_hands, "needs numpy and torch")
class Tests(unittest.TestCase):
    def rows(self, tune):
        return score_hands.read(score_hands.unpack(score(tune)))

    def test_a_kept_work_is_left_out_transposed_or_in_part(self):
        known = score_hands.Known([score_hands.tune(self.rows(melody(1))), score_hands.tune(self.rows(melody(2, 30)))])
        score_hands.begin(known)
        self.assertEqual(score_hands.one(score(melody(1))), "a work kept apart")
        self.assertEqual(score_hands.one(score([p + 3 for p in melody(1)])), "a work kept apart")
        self.assertEqual(score_hands.one(score(melody(3, 200) + melody(2, 30))), "a work kept apart")
        rows, _ = score_hands.one(score(melody(4), finger=3))
        self.assertEqual(rows.shape, (160, 5))
        self.assertEqual(sorted(set(rows[rows[:, 3] == 0, 4])), [3])
        self.assertEqual(sorted(set(rows[rows[:, 3] == 1, 4])), [-1])

    def test_a_part_for_each_hand(self):
        def parts(program="1", rest=""):
            bars = "".join(f"<measure number='{i}'><attributes><divisions>1</divisions></attributes><note><pitch>"
                           "<step>{}</step><octave>{}</octave></pitch><duration>2</duration></note>{}</measure>"
                           for i in range(3))
            return (f"<score-partwise><part-list>" + "".join(
                f"<score-part id='P{i}'><midi-instrument id='I{i}'><midi-program>{program}</midi-program>"
                "</midi-instrument></score-part>" for i in (1, 2)) + "</part-list><part id='P1'>"
                + bars.format(*["C", 5, ""]*3) + "</part><part id='P2'>" + bars.format(*["E", 3, rest]*3)
                + "</part></score-partwise>").encode()
        self.assertEqual(score_hands.read(parts(), two_parts=True),
                         [(i, i + 1, p, h, 0) for i in range(3) for p, h in ((52, 1), (72, 0))])
        with self.assertRaisesRegex(score_hands.Unreadable, "single part"):
            score_hands.read(parts())  # the rules of the PDMX test have not changed
        with self.assertRaisesRegex(score_hands.Unreadable, "not a piano"):
            score_hands.read(parts("41"), two_parts=True)
        with self.assertRaisesRegex(score_hands.Unreadable, "different measures"):
            score_hands.read(parts(rest="<forward><duration>1</duration></forward>"), two_parts=True)

    def test_unfit_scores(self):
        score_hands.begin(score_hands.Known([]))
        self.assertEqual(score_hands.one(b"nothing"), "unreadable")
        self.assertEqual(score_hands.one(score(melody(1, 20))), "short")
        self.assertEqual(score_hands.one(score(melody(1), bass=90)), "hands the wrong way round")
        rows = [(i, i + 1, p, 0, 0) for i in range(60) for p in (60, 80)] + [(i, i + 1, 40, 1, 0) for i in range(60)]
        self.assertEqual(score_hands.unfit(rows), "wider than a hand")

    def test_copies_are_dropped_but_the_longest_stays(self):
        tunes = [score_hands.tune(self.rows(v)) for v in (melody(6, 200)[:100], melody(6, 200), melody(5))]
        self.assertEqual(score_hands.distinct(tunes, [200, 400, 160]).tolist(), [False, True, True])

    def test_pretrained_network_starts_the_training(self):
        score_hands.begin(score_hands.Known([]))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"works.json").write_text("{}")
            works = score_hands.hashlib.sha256(b"{}").hexdigest()
            (tmp/"labels.json").write_text("{}")
            rows = [score_hands.one(score(melody(i), finger=2 if i else None))[0] for i in range(3)]
            np.savez(tmp/"scores.npz", rows=np.concatenate(rows), size=[len(r) for r in rows], about=json.dumps(dict(works=works, labels=works, sky=None)))
            options = types.SimpleNamespace(scores=tmp/"scores.npz", works=tmp/"works.json", out=tmp/"first.pt", seed=0,
                                            width=160, layers=3, epochs=1, rate=1e-3, notes=10**6, device="cpu")
            joint_model.pretrain(options)
            run = types.SimpleNamespace(start=tmp/"first.pt", works=tmp/"works.json", labels=tmp/"labels.json", sky=None)
            self.assertEqual(joint_model.pretraining(run)["labels"], works)
            (tmp/"labels.json").write_text("{ }")
            with self.assertRaisesRegex(ValueError, "another labels"):
                joint_model.pretraining(run)
            (tmp/"labels.json").write_text("{}")
            with unittest.mock.patch.object(joint_model, "sources", return_value=dict(sky="other")):
                run.sky = tmp
                with self.assertRaisesRegex(ValueError, "without keeping this"):
                    joint_model.pretraining(run)
            (tmp/"other.pt").write_bytes((tmp/"first.pt").read_bytes())
            run.start, run.sky = tmp/"other.pt", None
            with self.assertRaises(FileNotFoundError):
                joint_model.pretraining(run)
            run.start, run.printed, run.repeat, run.fingers_only = None, tmp/"scores.npz", 2, False
            data, about, _ = joint_model.printed(run)
            # Only the two scores that print fingers, twice each.
            self.assertEqual(sorted(data), [f"printed_{i}_{n}" for i in (1, 2) for n in (0, 1)])
            self.assertEqual({v["work"] for v in about.values()}, {"printed"})
            self.assertIn(-1, {v[4] for v in data["printed_1_0"]})
            run.fingers_only = True
            data, *_ = joint_model.printed(run)
            self.assertEqual({v[4] for v in data["printed_1_0"]}, {0, 2})
            run.fingers_only = False
            (tmp/"labels.json").write_text("{ }")
            with self.assertRaisesRegex(ValueError, "another labels"):
                joint_model.printed(run)
            (tmp/"labels.json").write_text("{}")
            first = joint_model.restore(tmp/"first.pt")
            self.assertTrue(all(np.isfinite(v.numpy()).all() for v in first.state_dict().values()))
            # With no steps to take, the training returns the network it starts from.
            options.epochs, options.start = 0, tmp/"first.pt"
            again = joint_model.train([[tuple(r) for r in rows[1].tolist()]], options)
            for a, b in zip(first.parameters(), again.parameters()):
                self.assertTrue(bool((a == b).all()))
            (tmp/"works.json").write_text("{ }")
            with self.assertRaisesRegex(ValueError, "other works"):
                joint_model.pretrain(options)


if __name__ == "__main__":
    unittest.main()
