import unittest
from unittest import mock

import numpy as np

import chord as chord_module
from body_piano import BodyPiano, Place, own_muscles
from chord import ASIDE, CHORDS, FURTHEST, LIFT, ONSET, RELEASE, SEEDS, SPEED, Hand, cases, correct, flaws, strain, tune, well
from posture import clear_starts, room


def found(**changes):
    return {"onsets": [ONSET] * 3, "speeds": [SPEED] * 3, "lifts": [LIFT] * 3, "aside": [0.0] * 3, "notes": [(ONSET, SPEED)] * 3, "missed": 0,
            "releases": [RELEASE] * 3, "extra": [], "repeated": 0, "touched": [],
            "over_rad": 0.0, "overlap_m": 0.0, "penetration_m": 0.0, "arm_effort": 0.2, **changes}


class ChordTest(unittest.TestCase):
    def test_every_choice_of_fingers_gets_a_turn(self):
        per_chord = {name: [f for n, f, _ in cases() if n == name] for name in CHORDS}
        self.assertEqual([len(per_chord[n]) for n in ("C E G", "C E G Bb", "C C")], [len(SEEDS) * n for n in (10, 5, 10)])
        self.assertEqual(len(set(cases())), len(cases()))

    def test_well(self):
        self.assertTrue(well(found()))
        for wrong in ({"notes": [(ONSET + 0.006, SPEED)] + [(ONSET, SPEED)] * 2}, {"notes": [(ONSET, 0.8 * SPEED)] + [(ONSET, SPEED)] * 2},
                      {"notes": [None] + [(ONSET, SPEED)] * 2, "missed": 1}, {"extra": [(74, 0.3, 0.1)]}, {"repeated": 1},
                      {"releases": [RELEASE, RELEASE, RELEASE + 0.03]}, {"releases": [RELEASE, RELEASE, None]}):
            self.assertTrue(flaws(found(**wrong)), wrong)
            self.assertFalse(well(found(**wrong)), wrong)

    def test_keys_let_go_together_at_the_wrong_time_do_not_count(self):
        for shift in (-0.13, 0.12):
            self.assertEqual(list(flaws(found(releases=[RELEASE + shift] * 3))), ["release"])
            self.assertFalse(well(found(releases=[RELEASE + shift] * 3)))

    def test_right_notes_do_not_excuse_a_strained_body(self):
        for wrong in ({"over_rad": 0.06}, {"overlap_m": 0.002}, {"penetration_m": 0.004}, {"over_rad": float("nan")}):
            self.assertEqual(flaws(found(**wrong)), {})
            self.assertEqual(len(strain(found(**wrong))), 1)
            self.assertFalse(well(found(**wrong)), wrong)
        self.assertFalse(well(found(notes=[(ONSET, float("nan"))] + [(ONSET, SPEED)] * 2)))

    def test_only_a_try_that_stands_a_finer_time_step_is_kept(self):
        """The cheaper start breaks off, the next is played badly, the last holds; all three are on record."""
        efforts, plays = iter((0.1, 0.2, 0.3)), []

        class Played:
            def __init__(self, chord, fingers, aside=None, deeper=None, begin=None, timestep=0.001):
                self.fine, self.piano = timestep < 0.001, mock.Mock(aside=np.array(aside))
                self.effort = begin or 0.1

            def play(self, onsets, speeds, lifts):
                if self.fine:
                    plays.append(self.effort)
                    if self.effort == 0.1:
                        raise FloatingPointError("broke off")
                    return found(arm_effort=self.effort, missed=int(self.effort == 0.2))
                return found(arm_effort=self.effort)

        starts = [{"begin": effort, "aside": [0.0] * 3, "deeper": [0.0] * 3, "room": 0.0} for effort in list(efforts)[1:]]
        with mock.patch.multiple(chord_module, Hand=Played, clear_starts=lambda *a, **k: starts, ROUNDS=1):
            record = tune("C E G", (1, 3, 5))
        self.assertEqual(plays, [0.1, 0.2, 0.3])
        self.assertEqual(record["kept"]["arm_effort"], 0.3)
        self.assertEqual([r["well"] for r in record["replays"]], [False, False, True])
        self.assertEqual(record["replays"][0]["error"], "broke off")

    def test_the_same_muscles_count_whatever_is_played(self):
        one, other = (BodyPiano(tuple(Place("r", f, n) for f, n in places)) for places in (((1, 72), (5, 84)), ((3, 60),)))
        names = [[p.model.actuator(i).name for i in np.flatnonzero(own_muscles(p.model))] for p in (one, other)]
        self.assertEqual(*names)
        self.assertTrue({"FDP5", "OP", "ECU"} <= set(names[0]))
        self.assertFalse([n for n in names[0] if n.endswith("_l")])

    def test_a_hand_with_room_plays_an_octave(self):
        """Thumb and little finger strike C and C; no key between them sounds."""
        chord = CHORDS["C C"]
        piano = BodyPiano((Place("r", 1, chord[0]), Place("r", 5, chord[1])))
        start = clear_starts(piano, 2, tries=3000)[1]
        onsets, speeds, lifts, aside, deeper = [ONSET] * 2, [SPEED] * 2, [LIFT] * 2, start["aside"], start["deeper"]
        for _ in range(4):
            tried = Hand(chord, (1, 5), aside, deeper, start["begin"]).play(onsets, speeds, lifts)
            if well(tried):
                break
            onsets, speeds, lifts, aside = correct(tried, chord, (1, 5))
        self.assertEqual((flaws(tried), strain(tried)), ({}, {}))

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
