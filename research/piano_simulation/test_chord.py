import unittest

from chord import ASIDE, CHORDS, FURTHEST, LIFT, ONSET, RELEASE, SPEED, Hand, cases, correct, well


def found(**changes):
    return {"onsets": [ONSET] * 3, "speeds": [SPEED] * 3, "lifts": [LIFT] * 3, "aside": [0.0] * 3, "notes": [(ONSET, SPEED)] * 3, "missed": 0,
            "releases": [RELEASE] * 3, "extra": [], "repeated": 0, "touched": [], "limit_overshoot": 0.0, **changes}


class ChordTest(unittest.TestCase):
    def test_every_choice_of_fingers_gets_a_turn(self):
        per_chord = {name: [f for n, f in cases() if n == name] for name in CHORDS}
        self.assertEqual([len(per_chord[n]) for n in ("C E G", "C E G Bb", "C C")], [10, 5, 10])
        self.assertEqual(len(set(cases())), len(cases()))

    def test_well(self):
        self.assertTrue(well(found()))
        for wrong in ({"notes": [(ONSET + 0.006, SPEED)] + [(ONSET, SPEED)] * 2}, {"notes": [(ONSET, 0.8 * SPEED)] + [(ONSET, SPEED)] * 2},
                      {"notes": [None] + [(ONSET, SPEED)] * 2, "missed": 1}, {"extra": [(74, 0.3, 0.1)]}, {"repeated": 1},
                      {"releases": [RELEASE, RELEASE, RELEASE + 0.06]}, {"releases": [RELEASE, RELEASE, None]}, {"limit_overshoot": 0.06}):
            self.assertFalse(well(found(**wrong)), wrong)

    def test_corrections_go_against_the_error(self):
        chord, fingers = CHORDS["C E G"], (2, 3, 5)
        late_and_soft = found(notes=[(ONSET + 0.01, 0.8 * SPEED), (ONSET, SPEED), None], missed=1, releases=[RELEASE + 0.02, RELEASE, None])
        onsets, speeds, lifts, aside = correct(late_and_soft, chord, fingers)
        self.assertLess(onsets[0], ONSET)
        self.assertGreater(speeds[0], SPEED)
        self.assertLess(lifts[0], LIFT)
        self.assertEqual(lifts[1], LIFT)
        self.assertEqual((onsets[1], speeds[1], aside), (ONSET, SPEED, [0.0] * 3))
        self.assertGreater(speeds[2], SPEED)
        # Only the finger that touched the wrong key moves, away from it, and not off its own key.
        touching = found(extra=[(74, 0.33, 0.1)], touched=[(2, 72), (2, 74), (3, 76)])
        self.assertEqual(correct(touching, chord, fingers)[3], [-ASIDE, 0.0, 0.0])
        self.assertEqual(correct({**touching, "aside": [-FURTHEST, 0.0, 0.0]}, chord, fingers)[3], [-FURTHEST, 0.0, 0.0])

    def test_a_finger_beside_the_middle_of_its_key_spares_the_neighbour(self):
        chord, fingers = CHORDS["C E G"], (2, 3, 5)
        first = Hand(chord, fingers).play([ONSET] * 3, [SPEED] * 3, [LIFT] * 3)
        self.assertEqual([s[0] for s in first["extra"]], [74])
        self.assertIn((2, 74), first["touched"])
        second = Hand(chord, fingers, aside=correct(first, chord, fingers)[3]).play([ONSET] * 3, [SPEED] * 3, [LIFT] * 3)
        self.assertEqual((second["extra"], second["missed"]), ([], 0))
        self.assertGreater(second["effort"], second["arm_effort"])


if __name__ == "__main__":
    unittest.main()
