"""Checks of the label-keeping transforms in augment.py (#274)."""
import os
import random
import tempfile
import unittest
from pathlib import Path

import augment
from augment import colour_runs, colours_kept, jitter, piece, shift, tempo


def held(rows):
    """For each note, the onsets it is held over, by position among all onsets."""
    starts = sorted({r[0] for r in rows})
    return [tuple(i for i, t in enumerate(starts) if a < t < b) for a, b, *_ in rows]


def groups(rows):
    """Notes struck together, as sets of row positions, in onset order."""
    found = {}
    for i, r in enumerate(rows):
        found.setdefault(r[0], set()).add(i)
    return [found[t] for t in sorted(found)]


class Transforms(unittest.TestCase):
    def setUp(self):
        self.rows = piece(random.Random(5), 2)

    def test_piece_is_valid_and_in_key(self):
        augment.check(self.rows)
        self.assertTrue(all((p - 2) % 12 in augment.MAJOR for _, _, p, _, _ in self.rows))
        self.assertEqual({r[3] for r in self.rows}, {0, 1})

    def test_shift_keeps_everything_but_pitch(self):
        moved = shift(self.rows, 12)
        self.assertEqual([r[:2] + r[3:] for r in moved], [r[:2] + r[3:] for r in self.rows])
        self.assertEqual([r[2] - 12 for r in moved], [r[2] for r in self.rows])
        self.assertEqual([augment.black(r[2]) for r in moved],
                         [augment.black(r[2]) for r in self.rows])
        with self.assertRaises(ValueError):
            shift([(0, 1, 105, 0, 1)], 4)

    def test_colours(self):
        self.assertTrue(colours_kept([(0, 1, 60, 0, 1)], 12))
        self.assertFalse(colours_kept([(0, 1, 60, 0, 1)], 1))   # C to C sharp
        self.assertTrue(colours_kept([(0, 1, 60, 0, 2)], 1))    # not thumb or fifth
        self.assertTrue(colours_kept([(0, 1, 61, 0, 5)], 1))    # black to white

    def test_colour_runs_cut_at_black_thumbs(self):
        rows = [(i*10, i*10 + 5, 60 + 2*(i % 2), 0, 1 if i == 10 else 2) for i in range(25)]
        runs = colour_runs(rows, 1)
        self.assertEqual([len(r) for r in runs], [10, 14])
        self.assertTrue(all(colours_kept(shift(r, -1), 1) for r in runs))
        self.assertEqual(colour_runs(rows, 1, minimum=15), [])

    def test_tempo_keeps_order_and_chords(self):
        for factor in (.5, .8, 1.25, 2):
            moved = tempo(self.rows, factor)
            self.assertEqual(groups(moved), groups(self.rows))
            self.assertEqual(held(moved), held(self.rows))
            self.assertEqual(augment.structure(moved), augment.structure(self.rows))
            self.assertEqual([r[2:] for r in moved], [r[2:] for r in self.rows])
        with self.assertRaises(ValueError):
            tempo([(0, 1, 60, 0, 1)], .4)

    def test_tempo_refuses_rounding_that_changes_structure(self):
        # Halving rounds both onsets to 0: two attacks would become one chord.
        with self.assertRaisesRegex(ValueError, "struck or held"):
            tempo([(0, 4, 60, 0, 1), (1, 5, 62, 0, 2)], .5)
        # Here the first note would end exactly at the second attack, no longer held over it.
        with self.assertRaisesRegex(ValueError, "struck or held"):
            tempo([(0, 5, 60, 0, 1), (4, 8, 62, 0, 2)], .25)
        self.assertEqual(tempo([(0, 4, 60, 0, 1), (2, 6, 62, 0, 2)], .5),
                         [(0, 2, 60, 0, 1), (1, 3, 62, 0, 2)])

    def test_jitter_keeps_order_chords_and_holds(self):
        for seed in range(20):
            moved = jitter(self.rows, random.Random(seed), 30000)
            augment.check(moved)
            self.assertEqual(groups(moved), groups(self.rows))
            self.assertEqual(held(moved), held(self.rows))
            self.assertEqual([r[2:] for r in moved], [r[2:] for r in self.rows])
            order = sorted({r[0] for r in self.rows})
            new = {a: c for (a, *_), (c, *_) in zip(self.rows, moved)}
            self.assertEqual([new[t] for t in order], sorted(new[t] for t in order))
            self.assertLessEqual(max(abs(new[t] - t) for t in order), 60000)

    def test_score_round_trip(self):
        data = augment.to_xml(self.rows, True)
        self.assertEqual(data.count(b"<fingering>"), len(self.rows))
        self.assertNotIn(b"<fingering>", augment.to_xml(self.rows, False))
        # Passages cut from a piece start late; times are taken from their first onset.
        late = [(10250000, 10500000, 60, 0, 1), (9000000, 9100000, 62, 0, 2)]
        self.assertEqual(augment.to_xml(late, True).count(b"<fingering>"), 2)


@unittest.skipUnless(os.environ.get("BCNO_BIN"), "set BCNO_BIN to the release binary")
class WithBinary(unittest.TestCase):
    binary = Path(os.environ.get("BCNO_BIN", "missing")).resolve()

    def test_octave_keeps_both_teachers(self):
        rows = piece(random.Random(1), 0, notes=24)
        for options in (("--strict",), ("--classic",)):
            found, relaxed = augment.solve(self.binary, rows, *options)
            self.assertIsNotNone(found)
            self.assertFalse(relaxed)
            self.assertTrue(augment.feasible(self.binary, found))
            again, _ = augment.solve(self.binary, shift(found, 12), *options)
            self.assertEqual([r[4] for r in again], [r[4] for r in found])

    def test_history_model_from_augmented_scores(self):
        rows, _ = augment.solve(self.binary, piece(random.Random(2), 0, notes=24), "--classic")
        scores = augment.augmented([rows], "transpose", self.binary)
        self.assertEqual(len(scores), 12)
        with tempfile.TemporaryDirectory() as tmp:
            digest = augment.history_model(self.binary, scores, Path(tmp)/"m")
            self.assertEqual(len(digest), 64)
            self.assertIsNotNone(augment.solve(self.binary, rows, "--history-model", Path(tmp)/"m")[0])

    def test_relaxed_solve_is_reported(self):
        # C4 and E5 under one hand's 1 and 5 exceed BEM-1's span; only a relaxed solve fingers it.
        rows = [(0, 500000, 60, 0, 1), (0, 500000, 76, 0, 1)]
        found, relaxed = augment.solve(self.binary, rows)
        self.assertIsNotNone(found)
        self.assertTrue(relaxed)
        self.assertEqual(augment.solve(self.binary, rows, "--strict"), (None, False))


if __name__ == "__main__":
    unittest.main()
