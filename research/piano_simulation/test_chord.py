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

    def test_a_value_that_is_not_a_number_fails_wherever_it_stands(self):
        for i in range(3):
            for bad in (float("nan"), float("inf"), -float("inf")):
                notes, releases = [(ONSET, SPEED)] * 3, [RELEASE] * 3
                for name, wrong in (("time", {"notes": notes[:i] + [(bad, SPEED)] + notes[i + 1:]}),
                                    ("speed", {"notes": notes[:i] + [(ONSET, bad)] + notes[i + 1:]}),
                                    ("release", {"releases": releases[:i] + [bad] + releases[i + 1:]})):
                    self.assertEqual(list(flaws(found(**wrong))), [name])
                    self.assertFalse(well(found(**wrong)))

    def test_an_event_that_is_not_a_number_breaks_off_the_try(self):
        hand = Hand(CHORDS["C E G"], (1, 3, 5))
        for field in ("time", "velocity"):
            for i in range(3):
                events = [mock.Mock(key=0, kind="release", time=0.1, velocity=0.1) for _ in range(3)]
                setattr(events[i], field, float("nan"))
                with mock.patch.object(chord_module, "Performer") as performer:
                    performer.return_value.play.side_effect = lambda: hand.piano.events.extend(events)
                    with self.assertRaises(FloatingPointError):
                        hand.play([ONSET] * 3, [SPEED] * 3, [LIFT] * 3)

    def test_tries_are_confirmed_in_the_order_of_effort(self):
        """One start gives five tries: one breaks off at the finer step, one is played badly, one holds within the wider limits only."""
        plays, coarse = [], iter((0.3, 0.1, 0.4, 0.2, 0.5))
        fine = {0.2: {"missed": 1}, 0.3: {"releases": [RELEASE + 0.03] * 3}, 0.4: {}}

        class Played:
            def __init__(self, chord, fingers, aside=None, deeper=None, begin=None, timestep=0.001):
                self.fine, self.piano = timestep < 0.001, mock.Mock(aside=np.array(aside))

            def play(self, onsets, speeds, lifts):
                if not self.fine:
                    effort = next(coarse)
                    return found(arm_effort=effort, speeds=[effort] * 3)
                plays.append(speeds[0])
                if speeds[0] == 0.1:
                    raise FloatingPointError("broke off")
                return found(arm_effort=2 * speeds[0], **fine[speeds[0]])

        with mock.patch.multiple(chord_module, Hand=Played, clear_starts=lambda *a, **k: [], ROUNDS=5):
            record = tune("C E G", (1, 3, 5))
        self.assertEqual(plays, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual([(r["well"], r["strict"]) for r in record["replays"]], [(False, False), (False, False), (True, False), (True, True)])
        self.assertEqual(record["replays"][0]["error"], "broke off")
        self.assertEqual([(record[k]["arm_effort"], record[k]["fine_arm_effort"]) for k in ("kept", "strict")], [(0.3, 0.6), (0.4, 0.8)])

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
