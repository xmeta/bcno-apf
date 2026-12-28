import unittest
from unittest import mock

import mujoco
import numpy as np

import passing
from body_piano import BodyPiano, Performer, Place
from chord import SPEED
from control import Stroke
from passing import APART, FINGERS, PASSAGES, attempt, correct, first_asked, flaws, nearest, passage, placement, play

NOTES = list(zip(FINGERS, PASSAGES["C D E F G A"]))
ONSETS = [0.4 + 0.5 * i for i in range(6)]


def found(**changes):
    keys = [n for _, n in NOTES]
    return {"onsets": [(k, t, SPEED) for k, t in zip(keys, ONSETS)], "releases": [(k, t, 0.1) for k, t in zip(keys, ONSETS[1:])],
            "room_m": 0.001, "over_rad": 0.0, "overlap_m": 0.0, "penetration_m": 0.0, "arm_effort": 2.0, **changes}


class PassingTest(unittest.TestCase):
    def test_a_passage(self):
        places, strokes, travels, seconds = passage(NOTES, ioi=0.5)
        self.assertEqual([p.note for p in places], [72, 74, 76, 77, 79, 81])
        self.assertEqual([strokes[i][0].onset for i in range(6)], ONSETS)
        self.assertEqual(seconds, ONSETS[-1] + 0.5)
        self.assertEqual(sorted(travels), [4, 5])            # the thumb passes while the others still play
        for leave, there in travels.values():
            self.assertGreater(leave, ONSETS[3])
            self.assertLess(there, ONSETS[4])

    def test_a_finger_without_a_note_goes_along(self):
        places, strokes, travels, _ = passage([(1, 72), (2, 74), (1, 76)])
        self.assertEqual((places[3], places[3].finger), (Place("r", 2, 77), 2))
        self.assertNotIn(3, strokes)
        self.assertIn(3, travels)

    def test_what_is_no_passage(self):
        for notes in ([(1, 72), (2, 73), (1, 74)], [(2, 72), (1, 74)], [(1, 72), (2, 74)]):
            with self.assertRaises(ValueError):
                passage(notes)

    def test_fingers_go_down_between_the_black_keys(self):
        places, *_ = passage(NOTES)
        piano = BodyPiano(places)
        aside, _ = placement(piano.keyboard, places)
        keyboard = piano.keyboard
        for place, x in zip(places, aside):
            if place.finger != 1:
                tip = keyboard.middle(place.note) + x
                rooms = [abs(tip - keyboard.middle(n)) for n in (place.note - 1, place.note + 1) if keyboard.is_black(n)]
                self.assertGreater(min(rooms), keyboard.black_width / 2 + 0.005)

    def test_the_room_for_the_thumb_and_its_slope(self):
        piano = BodyPiano(passage(NOTES)[0])
        q = piano.ready(aim=True)[0]
        piano.look(q)
        room, m, d = nearest(piano, q), piano.model, piano.scratch
        rows = piano.crowded([0], d, room + 0.001)
        self.assertAlmostEqual(max(short for short, _ in rows), 0.001, places=6)
        self.assertEqual(piano.crowded([0], d, room - 0.001), [])
        slope = max(rows, key=lambda r: r[0])[1]
        for i in np.argsort(-abs(slope))[:3]:
            v, moved = np.zeros(m.nv), q.copy()
            v[i] = 1.0
            mujoco.mj_integratePos(m, moved, v, 1e-5)
            self.assertAlmostEqual((nearest(piano, moved) - room) / 1e-5, slope[i], delta=0.02 * abs(slope[i]) + 1e-4)

    def test_a_finger_can_go_to_a_place_without_a_stroke(self):
        piano = BodyPiano((Place("r", 1, 72), Place("r", 2, 74), Place("r", 2, 76)))
        ready = piano.ready()
        performer = Performer(piano, ready, {0: [Stroke(1, 0.4, SPEED)]}, 1.0, travels={2: (0.5, 0.8)})
        shift = performer.shift[:, performer.first.index(1)]
        far = piano.spot(2) - piano.spot(1)
        np.testing.assert_allclose(shift[performer.times <= 0.5], 0, atol=1e-9)
        np.testing.assert_allclose(shift[performer.times >= 0.8], np.tile(far, ((performer.times >= 0.8).sum(), 1)), atol=1e-9)
        with self.assertRaises(ValueError):
            Performer(piano, ready, {}, 1.0, travels={2: (0.8, 0.8)})

    def test_flaws(self):
        good = found()
        self.assertEqual(flaws(good, NOTES, ONSETS), {})
        on, up = good["onsets"], good["releases"]
        for name, wrong in (("missed notes", {"onsets": on[:-1]}), ("extra notes", {"onsets": on + [(75, 1.0, 0.1)]}),
                            ("extra notes", {"onsets": on + [on[0]]}), ("time", {"onsets": [(72, 0.421, SPEED)] + on[1:]}),
                            ("speed", {"onsets": [(72, 0.4, 0.79 * SPEED)] + on[1:]}), ("release", {"releases": up[1:]}),
                            ("release", {"releases": [(72, ONSETS[1] + 0.051, 0.1)] + up[1:]}), ("thumb in finger", {"room_m": -0.0011}),
                            ("thumb in finger", {"room_m": float("nan")}), ("time", {"onsets": [(72, float("nan"), SPEED)] + on[1:]}),
                            ("speed", {"onsets": [(72, 0.4, float("nan"))] + on[1:]})):
            self.assertEqual(list(flaws(found(**wrong), NOTES, ONSETS)), [name], wrong)
        self.assertEqual(len(flaws(found(over_rad=0.06), NOTES, ONSETS)), 1)

    def test_correct(self):
        asked = first_asked(ONSETS)
        self.assertEqual(correct(found(), NOTES, ONSETS, asked)[0], ONSETS)
        on = found()["onsets"]
        times, speeds, lifts = correct(found(onsets=[(72, 0.41, 0.8 * SPEED)] + on[1:], releases=[(72, 0.92, 0.1)]), NOTES, ONSETS, asked)
        self.assertLess(times[0], ONSETS[0])
        self.assertGreater(speeds[0], SPEED)
        self.assertLess(lifts[0], asked[2][0])
        self.assertEqual((times[1:], lifts[1:]), (asked[0][1:], asked[2][1:]))

    def test_replays_start_with_the_least_effort_and_stop_at_one_that_counts(self):
        efforts, replayed = iter((3.0, 2.0, 2.5, 4.0)), []

        def played(*_, timestep=0.001, guided=True, **__):
            if timestep < 0.001:
                replayed.append(timestep)
                return found(arm_effort=2.1, over_rad=0.06 if len(replayed) == 1 else 0.0)
            return found(arm_effort=next(efforts) if guided else 1.0)

        with mock.patch.object(passing, "play", played):
            result = attempt("C D E F G A", 0.5, 1)
        self.assertEqual([r["coarse_arm_effort"] for r in result["replays"]], [2.0, 2.5])
        self.assertIsNone(result["unguided"])

    def test_the_thumb_passes_under_without_touching(self):
        result = play(NOTES, ioi=0.5)
        self.assertEqual([k for k, *_ in result["onsets"]], [n for _, n in NOTES])
        self.assertLess(max(abs(t - wanted) for (_, t, _), wanted in zip(result["onsets"], ONSETS)), 0.03)
        self.assertGreater(result["planned_room_m"], APART / 2)
        self.assertGreater(result["room_m"], 0)


if __name__ == "__main__":
    unittest.main()
