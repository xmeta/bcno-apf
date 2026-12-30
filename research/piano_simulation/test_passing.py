from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mujoco
import numpy as np

import passing
import report
from body_piano import BodyPiano, Performer, Place
from chord import SPEED
from control import Stroke
from passing import APART, PASSAGES, attempt, correct, counts, first_asked, flaws, nearest, passage, placement, play, well_played

NOTES = PASSAGES["C D E F G A"]
GOAL = passing.wanted(6, 0.5)
ONSETS = GOAL.onsets


def found(**changes):
    keys = [n for _, n in NOTES]
    return {"onsets": [(k, t, SPEED) for k, t in zip(keys, ONSETS)], "releases": [(k, t, 0.1) for k, t in zip(keys, GOAL.ends)],
            "room_m": 0.001, "thumb_clear": True, "over_rad": 0.0, "overlap_m": 0.0, "penetration_m": 0.0, "arm_effort": 2.0, **changes}


class PassingTest(unittest.TestCase):
    def test_a_passage(self):
        places, strokes, travels, seconds = passage(NOTES, ioi=0.5)
        self.assertEqual([p.note for p in places], [72, 74, 76, 77, 79, 81])
        self.assertEqual([strokes[i][0].onset for i in range(6)], ONSETS)
        self.assertAlmostEqual(seconds, ONSETS[-1] + 0.5 + passing.AFTER)
        self.assertEqual(sorted(travels), [4, 5])            # the thumb passes while the others still play
        for leave, there in travels.values():
            self.assertGreater(leave, ONSETS[3])
            self.assertLess(there, ONSETS[4])

    def test_a_finger_without_a_note_goes_along(self):
        places, strokes, travels, _ = passage([(1, 72), (2, 74), (1, 76)])
        self.assertEqual((places[3], places[3].finger), (Place("r", 2, 77), 2))
        self.assertNotIn(3, strokes)
        self.assertIn(3, travels)

    def test_going_down_the_hand_has_the_same_places_the_other_way_round(self):
        up, down = PASSAGES["C D E F G A B C"], PASSAGES["C B A G F E D C"]
        self.assertEqual(down, up[::-1])
        places, strokes, travels, seconds = passage(down, ioi=0.5)
        self.assertEqual([(p.finger, p.note) for p in places], [(1, 77), (2, 79), (3, 81), (4, 83), (5, 84), (1, 72), (2, 74), (3, 76), (4, 77), (5, 79)])
        first, second = passage(up, ioi=0.5)[0][:5], passage(up, ioi=0.5)[0][5:]
        self.assertEqual(places, second + first)
        heard = sorted((s.onset, s.finger, places[i].note) for i, group in strokes.items() for s in group)
        self.assertEqual([(finger, note) for _, finger, note in heard], down)
        self.assertEqual(seconds, passage(up, ioi=0.5)[3])
        self.assertEqual(sorted(travels), [6, 7, 8, 9])         # the others pass over the thumb while it plays F
        for leave, there in travels.values():
            self.assertGreater(leave, heard[4][0])
            self.assertLess(there, heard[5][0])

        # The places on the keys are the same too, but for the thumb that ends the way and a little finger that starts it.
        keyboard = BodyPiano(places).keyboard
        rising = np.array(placement(keyboard, first + second))
        rising = np.hstack([rising[:, 5:], rising[:, :5]])
        for little in (False, True):
            aside, deeper = np.array(placement(keyboard, places, little=little)) - rising
            np.testing.assert_allclose(deeper, 0, atol=1e-12)
            self.assertAlmostEqual(aside[5], passing.LEANT)
            self.assertEqual(aside[4] > 0.005, little)
            np.testing.assert_allclose(np.delete(aside, [4, 5]), 0, atol=1e-12)

    def test_what_is_no_passage(self):
        for notes in ([(1, 72), (2, 73), (1, 74)], [(2, 72), (1, 74)], [(1, 72), (2, 74)], [(1, 72), (2, 74), (2, 76), (1, 77)],
                      [(1, 72), (2, 74), (1, 76), (2, 77), (2, 79)], [(1, 76), (2, 74), (1, 72), (2, 71)], [(2, 74), (1, 72)]):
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
                for side in (-1, 1):
                    if not keyboard.is_black(place.note + side):       # a white key follows on that side
                        edge = keyboard.middle(place.note) + side * (keyboard.white_width / 2 + keyboard.gap)
                        self.assertGreaterEqual(side * (edge - tip), passing.TIP + passing.BESIDE - 1e-12)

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

    def test_shapes_that_just_touch_are_still_told_apart(self):
        piano = BodyPiano(passage(NOTES)[0])
        piano.look(piano.ready(aim=True)[0])
        m, d = piano.model, piano.scratch
        thumb, others = piano.digits["r"]
        ends = np.zeros(6)
        one, other = min(((a, b) for a in thumb for finger in others for b in finger), key=lambda p: mujoco.mj_geomDistance(m, d, *p, 1.0, None))
        distance = mujoco.mj_geomDistance(m, d, one, other, 1.0, ends)
        way = (ends[3:] - ends[:3]) / distance
        for left in (1e-7, 0.0, -1e-7):
            piano.look(piano.scratch.qpos.copy())
            for _ in range(20):
                d.geom_xpos[other] -= way * (mujoco.mj_geomDistance(m, d, one, other, 1.0, None) - left)
            self.assertLess(abs(mujoco.mj_geomDistance(m, d, one, other, 1.0, None) - left), 1e-8)
            np.testing.assert_allclose(piano._away(d, (one, other), ends.reshape(2, 3), 0.0), way, atol=0.02)
            self.assertGreater(max(short for short, _ in piano.crowded([0], d, APART)), APART - 1e-6)
        with mock.patch("body_piano.mujoco.mj_geomDistance", return_value=0.0), self.assertRaises(ArithmeticError):
            piano._away(d, (one, other), ends.reshape(2, 3), 0.0)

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

    def test_a_finger_that_came_to_its_key_goes_into_it_without_a_stop(self):
        piano = BodyPiano((Place("r", 1, 72), Place("r", 2, 74), Place("r", 2, 76)))
        ready = piano.ready()
        strokes = {0: [Stroke(1, 0.4, SPEED)], 1: [Stroke(2, 0.3, SPEED)], 2: [Stroke(2, 0.9, SPEED)]}
        stopping, through = (Performer(piano, ready, strokes, 1.2, travels={2: (0.5, 0.8)}, **more) for more in ({}, {"through": {0: 0.5, 2: 0.5}}))
        thumb, index = (through.first.index(i) for i in (0, 1))
        late = through.times > 0.6
        np.testing.assert_array_equal(stopping.height[:, thumb], through.height[:, thumb])                       # where they began
        np.testing.assert_array_equal(stopping.height[~late, index], through.height[~late, index])
        self.assertGreater(np.abs(stopping.height[late, index] - through.height[late, index]).max(), 1e-3)
        speeds = []
        for performer in (stopping, through):
            height, down = performer.height[late, index], -np.gradient(performer.height[late, index], performer.interval)
            speeds.append(down[(height < 0.002) & (height > -0.001) & (performer.times[late] < 0.9)].min())     # around the top of the key
            at = np.argmin(np.abs(performer.times[late] - 0.9))
            self.assertAlmostEqual(down[at], SPEED, delta=0.01)                 # at the let-off nothing changes
            self.assertAlmostEqual(height[at], -piano.p["letoff_depth"], delta=1e-3)
        self.assertLess(speeds[0], 0.01)
        self.assertGreater(speeds[1], 0.05)
        for wrong in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                Performer(piano, ready, {}, 0.2, through={0: wrong})

    def test_only_loud_notes_are_gone_into_without_a_stop(self):
        notes = PASSAGES["C D E F G A B C"]
        places, strokes, _, _ = passage(notes, ioi=0.4)
        share = {manner: passing.momentum(places, strokes, notes, passing.wanted(8, 0.4, manner)) for manner in passing.MANNERS}
        for manner in ("even", "soft", "detached"):
            self.assertEqual(set(share[manner].values()), {0.0})
        np.testing.assert_allclose(list(share["loud"].values()), passing.THROUGH)
        self.assertEqual(set(share["loud"]), set(strokes))
        growing = [share["growing"][place] for place in strokes]
        self.assertEqual(growing[0], 0)
        self.assertAlmostEqual(growing[-1], passing.THROUGH)
        self.assertTrue((np.diff(growing) >= 0).all())

    def test_how_loud_is_what_is_wanted_and_not_what_a_try_asks_for(self):
        class Planned(Exception):
            pass

        def planned(**more):
            """(speeds of the strokes, shares) that `play` gives to the performer."""
            with mock.patch.object(passing, "Performer", side_effect=Planned) as performer, self.assertRaises(Planned):
                play(notes, ioi=0.4, **more)
            strokes, through = performer.call_args.args[2], performer.call_args.kwargs["through"]
            self.assertEqual(set(strokes), set(through))
            return {s.speed for group in strokes.values() for s in group}, set(through.values())

        notes = PASSAGES["C D E F G A B C"]
        even, loud = (passing.wanted(8, 0.4, manner) for manner in ("even", "loud"))
        for goal in (even, loud):
            np.testing.assert_allclose(passing.goal_of(first_asked(goal)).ends, goal.ends)
        self.assertEqual(planned(), ({SPEED}, {0.0}))
        # Only asked: it is what is wanted
        self.assertEqual(planned(asked=first_asked(loud)), ({passing.LOUD}, {passing.THROUGH}))
        self.assertEqual(planned(asked=first_asked(even)), ({SPEED}, {0.0}))
        # Both, and they differ, as after a correction
        self.assertEqual(planned(asked=first_asked(loud), goal=even), ({passing.LOUD}, {0.0}))
        self.assertEqual(planned(asked=first_asked(even), goal=loud), ({SPEED}, {passing.THROUGH}))

    def test_flaws(self):
        good = found()
        self.assertEqual(flaws(good, NOTES, GOAL), {})
        on, up = good["onsets"], good["releases"]
        for name, wrong in (("missed notes", {"onsets": on[:-1]}), ("extra notes", {"onsets": on + [(75, 1.0, 0.1)]}),
                            ("extra notes", {"onsets": on + [on[0]]}), ("time", {"onsets": [(72, 0.421, SPEED)] + on[1:]}),
                            ("speed", {"onsets": [(72, 0.4, 0.79 * SPEED)] + on[1:]}), ("release", {"releases": up[1:]}),
                            ("release", {"releases": [(72, ONSETS[1] + 0.051, 0.1)] + up[1:]}),
                            ("release", {"releases": up[:-1] + [(81, ONSETS[-1] + 0.1, 0.1)]}), ("release", {"releases": up[:-1]}), ("thumb in finger", {"room_m": -0.0011}), ("thumb in finger", {"room_m": -0.0005}),
                            ("thumb in finger", {"room_m": 0.0}),
                            ("thumb in finger", {"room_m": float("nan")}), ("time", {"onsets": [(72, float("nan"), SPEED)] + on[1:]}),
                            ("speed", {"onsets": [(72, 0.4, float("nan"))] + on[1:]})):
            self.assertEqual(list(flaws(found(**wrong), NOTES, GOAL)), [name], wrong)
        self.assertEqual(len(flaws(found(over_rad=0.06), NOTES, GOAL)), 1)

    def test_a_thumb_that_touches_a_finger_never_counts(self):
        for room, clear in ((0.0001, True), (0.0, False), (-0.0005, False), (-0.0011, False), (float("nan"), False)):
            wrong = flaws(found(room_m=room), NOTES, GOAL)
            self.assertEqual((counts({"flaws": wrong}), well_played({"flaws": wrong})), (clear, clear), room)
            if np.isfinite(room):
                with mock.patch.object(passing, "nearest", return_value=room), mock.patch.object(passing.Performer, "play"):
                    self.assertEqual(play(NOTES[:4], guided=False)["thumb_clear"], clear)

    def test_a_thumb_that_touches_fails_at_either_time_step(self):
        for coarse, fine in ((-0.0005, 0.001), (0.0, 0.001), (float("nan"), 0.001), (0.001, -0.0005), (0.001, 0.0), (0.001, float("nan"))):
            with mock.patch.object(passing, "play", lambda *_, timestep=passing.STEP, **__: found(room_m=fine if timestep < passing.STEP else coarse)):
                result = attempt("C D E F G A", 0.5, 1)
            self.assertEqual(len(result["replays"]), passing.ROUNDS if coarse > 0 else 0, (coarse, fine))
            self.assertFalse(any(map(counts, result["replays"])))
            self.assertEqual(result["checks"], [])

    def test_the_report_judges_by_the_same_rule(self):
        def run(room):
            with mock.patch.object(passing, "play", lambda *_, **__: found(room_m=room)):
                return {**attempt("C D E F G A", 0.5, 1), "revision": "x"}
        self.assertTrue(all(map(counts, report.passings([run(0.001)])[0]["tries"])))
        for room in (0.0, -0.0005, float("nan")):
            self.assertFalse(any(map(counts, report.passings([run(room)])[0]["tries"])))
        lenient = {**run(-0.0005), "replays": [{**found(), "coarse_arm_effort": 2.0}]}
        with self.assertRaises(ValueError):
            report.passings([lenient])
        with mock.patch("builtins.print") as shown:
            report.passing_table(report.passings([run(0.001), run(-0.0005)]))
        self.assertIn("| C D E F G A | 0.5 | even | 8 | 8 | 8 | 4 | 4 | 4 | 1 of 2 |", [c.args[0] for c in shown.call_args_list if c.args])

    def test_a_way_that_misses_between_its_postures_is_refused(self):
        places, strokes, travels, seconds = passage(NOTES[:4])
        piano = BodyPiano(places)
        ready, more = piano.ready(aim=True), {"travels": travels, "arm": {"thumb": 1.0}, "apart": APART}
        with mock.patch.object(passing, "STEPS", 2), mock.patch.object(passing, "REFINE", 0), mock.patch.object(passing, "OFF", 1e-6):
            with self.assertRaisesRegex(ArithmeticError, "between the postures"):
                Performer(piano, ready, strokes, seconds, guide=passing.guide, **more)

    def test_every_posture_of_the_way_is_judged(self):
        piano = BodyPiano(passage(NOTES)[0])
        performer = mock.Mock(body=piano, first=piano.first_places())
        q = piano.ready(aim=True)[0]
        goals, ranges = np.array([passing.tips(performer, q)] * 3), piano.joint_ranges(q)
        room = nearest(piano, q)
        self.assertLessEqual(passing.misses(performer, [q] * 3, goals, ranges, room).max(), 1e-6)
        self.assertGreater(passing.misses(performer, [q] * 3, goals, ranges, room + 0.001)[1], 1.9)
        aside = goals.copy()
        aside[1, 0, 0] += 0.001
        self.assertEqual((passing.misses(performer, [q] * 3, aside, ranges, room) > 1).tolist(), [False, True, False])
        bent = q.copy()
        bent[ranges[2][0]] = ranges[1][0] + 0.01
        self.assertEqual((passing.misses(performer, [q, q, bent], goals, ranges, room) > 1).tolist(), [False, False, True])

    def test_a_finger_is_free_between_its_notes(self):
        places, strokes, travels, _ = passage(PASSAGES["C D E F G A B C"], ioi=0.5)
        held = passing.needed(places, strokes, travels)
        self.assertEqual(sorted(held), [2, 3, 4, 5])         # the thumb always has a place
        self.assertEqual([len(held[f]) for f in (2, 3, 4, 5)], [2, 2, 1, 1])
        (_, up), (there, _) = held[2]
        self.assertAlmostEqual(up, 1.34)                     # the finger starts up 0.06 s before the third note sounds
        self.assertLess(up, there)
        self.assertLess(there, 2.4)

    def test_a_free_finger_may_be_anywhere_above_its_floor(self):
        piano = BodyPiano(passage(NOTES)[0])
        performer = mock.Mock(body=piano, first=piano.first_places())
        q = piano.ready(aim=True)[0]
        goals, ranges, room = np.array([passing.tips(performer, q)]), piano.joint_ranges(q), nearest(piano, q)
        aside, floors = goals.copy(), np.full((1, len(performer.first)), np.nan)
        aside[0, 1, :2] += 0.02
        self.assertGreater(passing.misses(performer, [q], aside, ranges, room, floors)[0], 1)
        floors[0, 1] = goals[0, 1, 2] - 0.001
        self.assertLessEqual(passing.misses(performer, [q], aside, ranges, room, floors)[0], 1)
        floors[0, 1] = goals[0, 1, 2] + 0.001
        self.assertAlmostEqual(passing.misses(performer, [q], aside, ranges, room, floors)[0], 0.001 / passing.OFF, places=3)
        give = np.ones(len(piano.free))
        found = piano.reach(q, performer.first, aside[0], give, floors=floors[0])
        now = passing.tips(performer, found)
        self.assertGreater(now[1, 2], floors[0, 1] - 2e-5)
        np.testing.assert_allclose(np.delete(now, 1, axis=0), np.delete(goals[0], 1, axis=0), atol=1e-6)

    def test_a_hand_with_only_free_fingers(self):
        piano = BodyPiano(passage(NOTES)[0])
        performer = mock.Mock(body=piano, first=piano.first_places())
        q, give = piano.ready(aim=True)[0], np.ones(len(piano.free))
        heights = passing.tips(performer, q)[:, 2]
        anywhere = np.full((len(heights), 3), np.nan)
        np.testing.assert_array_equal(piano.reach(q, performer.first, anywhere, give, floors=heights - 0.005), q)     # nothing to do
        higher = heights + [0.004, 0.0, 0.003]
        found = piano.reach(q, performer.first, anywhere, give, floors=higher)
        self.assertGreater((passing.tips(performer, found)[:, 2] - higher).min(), -2e-5)
        self.assertIsNone(piano.reach(q, performer.first, anywhere, 0 * give, floors=higher))                         # no joint may help

    def test_an_idle_finger_that_sinks_between_two_postures(self):
        places, strokes, travels, seconds = passage(NOTES[:4], ioi=0.5)       # ring and little finger never play
        piano = BodyPiano(places)
        performer = mock.Mock(body=piano, first=piano.first_places())
        q = piano.ready(aim=True)[0]
        goals, ranges, room = np.array([passing.tips(performer, q)] * 3), piano.joint_ranges(q), nearest(piano, q)
        piano.look(q)
        lowest = min(piano.tip_of("r", f, piano.scratch)[2] for f in (4, 5))
        self.assertLessEqual(passing.misses(performer, [q] * 3, goals, ranges, room, over=lowest).max(), 1e-6)
        sunk = q.copy()
        sunk[piano.model.joint("mcp5_flexion_r").qposadr[0]] += 0.2
        self.assertEqual((passing.misses(performer, [q, sunk, q], goals, ranges, room, over=lowest) > 1).tolist(), [False, True, False])
        self.assertLessEqual(passing.misses(performer, [q, sunk, q], goals, ranges, room).max(), 1)    # what was overlooked before

        # A way that sinks somewhere is put right there: all postures of the finished plan keep the idle fingers up.
        piano.aside[:], piano.deeper[:] = placement(piano.keyboard, places)
        over, spoilt = piano.key_height + piano.keyboard.black_back_height + passing.CLEAR, []
        calmest, reach = passing.calmest, piano.reach

        def careless(*args):
            kept = calmest(*args)
            spoilt.append(len(kept) // 2)
            kept[spoilt[0], piano.model.joint("mcp5_flexion_r").qposadr[0]] += 0.08
            return kept

        with mock.patch.object(passing, "calmest", careless), mock.patch.object(piano, "reach", mock.Mock(side_effect=reach)) as mended:
            performer = Performer(piano, piano.ready(aim=True), strokes, seconds, travels=travels, arm={"thumb": 1.0}, apart=APART,
                                  guide=lambda p: passing.guide(p, passing.needed(places, strokes, travels)))
        self.assertTrue(spoilt and any(c.kwargs.get("floors") is not None for c in mended.call_args_list))
        for q in performer.path:
            piano.look(q)
            self.assertGreater(min(piano.tip_of("r", f, piano.scratch)[2] for f in (4, 5)), over - passing.OFF - 1e-9)

    def test_a_way_that_is_already_calm(self):
        """A step of zero must not divide by zero."""
        places, strokes, travels, seconds = passage(NOTES[:4], ioi=0.5)
        piano = BodyPiano(places)
        performer = Performer(piano, piano.ready(aim=True), {}, 0.2)
        kept = np.array([performer.path[0]] * 6)
        with mock.patch.object(passing, "solveh_banded", lambda band, pull, lower: np.zeros_like(pull)), np.errstate(all="raise"):
            way = passing.calmest(performer, kept, np.array([passing.tips(performer, q) for q in kept]), np.full((6, 3), np.nan),
                                  piano.joint_ranges(kept[0]), APART, 0.0)
        np.testing.assert_allclose(way, kept, atol=1e-3)     # `expand` works out the joints that depend on others

    def test_the_plan_is_calm_and_the_tips_stay_on_their_keys(self):
        notes = NOTES[:4]
        places, strokes, travels, seconds = passage(notes, ioi=0.5)
        piano, held = BodyPiano(places), passing.needed(places, strokes, travels)
        piano.aside[:], piano.deeper[:] = placement(piano.keyboard, places)
        performer = Performer(piano, piano.ready(aim=True), strokes, seconds, travels=travels, arm={"thumb": 1.0}, apart=APART,
                              guide=lambda p: passing.guide(p, held))
        way = np.array([passing.tips(performer, q) for q in performer.path])
        for finger in (2, 3):
            j, (a, b) = [piano.places[i].finger for i in performer.first].index(finger), held[finger][0]
            on = (performer.times >= a) & (performer.times <= b)
            self.assertLess(np.ptp(way[on, j, 1]), 0.002)    # m, along the key, while it goes down 10 mm
        arm = [piano.model.jnt_qposadr[piano.model.joint(n).id] for n in passing.ARM]
        jolts = np.diff(performer.path[:, arm], 2, axis=0) / performer.interval ** 2
        self.assertLess(np.abs(jolts).max(), 40)             # rad/s^2; up to 400 when each posture was put right by itself

    def test_the_plan_bends_the_end_joints_along_with_the_middle_joints(self):
        places, strokes, travels, seconds = passage(PASSAGES["C D E F G A B"], ioi=0.5)
        piano = BodyPiano(places, slips=True, timestep=passing.STEP)
        piano.aside[:], piano.deeper[:] = placement(piano.keyboard, places)
        ready, found = piano.ready(aim=True), []
        for tight in (piano.slips, None):
            performer = Performer(piano, ready, strokes, seconds, travels=travels, apart=APART,
                                  guide=lambda p: passing.guide(p, passing.needed(places, strokes, travels), tight=tight),
                                  arm={"thumb": 1.0, "pro_sup": 1.0, "deviation": 1.0})
            middle = [piano.places[i].finger for i in performer.first].index(3)
            up = (performer.times > passing.EASE) & (performer.height[:, middle] > 0)      # in the air
            short = [s for q in performer.path[up][::10] for finger, s, _ in piano.slips.stretched(q) if finger == 3]
            found.append(np.median(short or [0]))
        self.assertTrue(found[0] < passing.SOFT < found[1], found)          # with and without that part of the plan

    def test_versions_are_kept_apart(self):
        good = {**found(), "asked": None, "flaws": {}}
        row = {"revision": "a", "passage": "C D E F G A", "ioi": 0.5, "draw": 0, "shift": [], "tries": [good], "checks": [], "unguided": None,
               "replays": [{**good, "coarse_arm_effort": good["arm_effort"]}]}
        with tempfile.TemporaryDirectory() as folder:
            def write(**wrong):
                for name, (slips, changed) in report.VERSIONS.items():
                    (Path(folder) / f"{name}.jsonl").write_text(json.dumps({**row, "slips": slips, "changed": changed, **wrong}) + "\n")

            write()
            versions = report.versions(folder)
            self.assertEqual(list(versions), list(report.VERSIONS))
            self.assertTrue(all(counts(v[0]["tries"][0]) and "onsets" not in v[0]["tries"][0] for v in versions.values()))
            printed = io.StringIO()
            with redirect_stdout(printed):
                report.versions_table(versions)
            self.assertIn("| Together |  | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |", printed.getvalue())
            write(slips=True)
            with self.assertRaises(ValueError):
                report.versions(folder)

    def test_the_plan_as_it_was_before(self):
        keyboard, places = self.keyboard_and_places()
        now, before = (np.array(placement(keyboard, places, clear=clear)) * 1000 for clear in (True, False))
        moved = {(place.finger, place.note): tuple(np.round(a - b, 1)) for place, a, b in zip(places, now.T, before.T)}
        # (to the right, further in) in mm. The middle finger on E keeps clear of F and the second thumb of the finger before it.
        # Once that thumb has passed, the middle finger plays in front of the black keys.
        self.assertEqual({k: v for k, v in moved.items() if any(v)}, {(3, 76): (-0.9, 0), (1, 77): (2, 0), (3, 81): (0, -6)})
        # Clear of the white key to the left as well, but not a finger over which the hand will lean to the right.
        for name, last in (("C D E F G A B C", (5, 84)), ("C D E F G A B", (4, 77))):
            places = passage(PASSAGES[name])[0]
            i = [(p.finger, p.note) for p in places].index(last)
            now, before = (placement(BodyPiano(places).keyboard, places, clear=clear)[0][i] for clear in (True, False))
            self.assertTrue(now == before if last[0] == 4 else now > before + 0.0005, (name, now, before))
        strokes = passage(NOTES, ioi=0.5, thumb_up=0.1)[1]
        self.assertEqual({s.up for group in strokes.values() for s in group}, {0.1})
        self.assertEqual([strokes_[0].up for strokes_ in passage(NOTES, ioi=0.5)[1].values() if strokes_[0].finger == 1], [passing.THUMB_UP] * 2)

    def keyboard_and_places(self):
        places = passage(NOTES)[0]
        return BodyPiano(places).keyboard, places

    def test_what_is_left_out_is_handed_on_and_written_down(self):
        asked = []

        def played(*_, slips, changed, **__):
            asked.append((slips, changed))
            return found(onsets=[])

        with mock.patch.object(passing, "play", played):
            row = attempt("C D E F G A", 0.5, 1, slips=False, changed=False)
        self.assertEqual((set(asked), row["slips"], row["changed"]), ({(False, False)}, False, False))
        with self.assertRaises(SystemExit):
            passing.main("nowhere.jsonl", "tendons")

    def test_a_finger_on_a_key_that_it_does_not_play_is_recorded(self):
        piano = BodyPiano((Place("r", 2, 74), Place("r", 3, 76)))
        goal = passing.Wanted([0.3], [SPEED], [0.5])
        # aside: m to the right, a white key to the left, where the finger does not belong. The same stroke of the right finger on the
        # right key is no stray at its time, one when the note is wanted at another time, and one when another finger has the note.
        for aside, note, time, strays in ((0.0, (3, 76), 0.0, []), (-0.0235, (3, 76), 0.0, [(3, 74, False)]),
                                          (0.0, (3, 76), 1.0, [(3, 76, True)]), (0.0, (2, 76), 0.0, [(3, 76, False)])):
            piano.aside[1] = aside
            ready = piano.ready(aim=True)
            watch = piano.step = passing.Watch(piano, passing.allowed([note], goal._replace(onsets=[0.3 + time], ends=[0.5 + time])))
            Performer(piano, ready, {1: [Stroke(3, 0.3, SPEED)]}, 0.5).play()
            found = watch.read()["strays"]
            self.assertEqual([tuple(s[:3]) for s in found if s[4] > 0], strays)
            for *_, seconds, pressed, most, down in found:
                self.assertTrue(0 <= pressed <= seconds <= 0.5 and (pressed > 0) == (down >= passing.WEIGHT) and down <= most < 20, found)
        watch.clear()
        self.assertEqual(watch.read()["strays"], [])

    def test_a_finger_has_its_key_only_around_its_note(self):
        goal = passing.wanted(3, 0.5)
        found = passing.allowed([(1, 72), (2, 74), (1, 72)], goal)
        self.assertEqual(set(found), {(1, 72), (2, 74)})
        np.testing.assert_allclose(found[1, 72], [(0.3, 1.0), (1.3, 2.0)])     # s: 0.1 before the onset, 0.1 after the end

    def test_a_short_press_and_a_long_light_touch_are_told_apart(self):
        piano = BodyPiano((Place("r", 2, 74),))
        light, hard = 0.5 * passing.WEIGHT, 3 * passing.WEIGHT
        for steps in ([hard] * 5, [light] * 500, [light] * 250 + [hard] * 5 + [light] * 245, [passing.WEIGHT] * 500):
            watch = passing.Watch(piano)
            for down in steps:
                watch.stray((3, 76), down, down)
            (_, _, _, seconds, pressed, _, most), = watch.read()["strays"]
            self.assertAlmostEqual(seconds, len(steps) * piano.timestep)
            self.assertAlmostEqual(pressed, sum(d >= passing.WEIGHT for d in steps) * piano.timestep)
            self.assertAlmostEqual(most, max(steps), 5)

    def test_the_report_adds_up_the_time_of_the_presses(self):
        row = {"passage": "C D E F G A", "ioi": 0.5, "manner": "even"}
        light, peak, own = (3, 77, False, 0.4, 0.0, 0.5, 0.5), (1, 76, False, 0.3, 0.01, 2.0, 1.5), (2, 74, True, 0.1, 0.05, 1.0, 1.0)
        tries = [{"flaws": {}, "strays": s} for s in ([], [light], [light, peak], [own])] + [{"error": "x"}]
        with redirect_stdout(io.StringIO()) as printed:
            report.stray_table([{**row, "tries": tries}])
        self.assertIn("| C D E F G A | 0.5 | even | 5 | 1 | 4 | 2 | 0.003 | 0.013 | 0.05 | 1.50 | 0.300 | 1 on E (1), 2 on D (1) |", printed.getvalue())

    def test_a_case_in_which_every_try_broke_off_does_not_stop_the_report(self):
        broken = {"passage": "C D E F G A", "ioi": 0.4, "manner": "even", "tries": [{"error": "x"}] * 4}
        good = {**broken, "ioi": 0.5, "tries": [{"flaws": {}, "strays": [(1, 76, False, 0.4, 0.2, 2.0, 1.5)]}, {"error": "x"}]}
        nothing = " | ".join(["N/A"] * 7)
        for rows, lines in (([broken, good], ("| C D E F G A | 0.4 | even | 4 | 4 | 0 | " + nothing, "| C D E F G A | 0.5 | even | 2 | 1 | 1 | 1 | 0.200",
                                              "| Together |  |  | 6 | 5 | 1 | 1 | 0.200")),
                            ([broken], ("| Together |  |  | 4 | 4 | 0 | " + nothing,)), ([], ("| Together |  |  | 0 | 0 | 0 | " + nothing,))):
            with redirect_stdout(io.StringIO()) as printed:
                report.stray_table(rows)
            for line in lines:
                self.assertIn(line, printed.getvalue())
            self.assertEqual(len({line.count("|") for line in printed.getvalue().splitlines() if line}), 1)     # as many cells in every row

    def test_the_other_tables_take_a_case_in_which_every_try_broke_off(self):
        with mock.patch.object(passing, "play", side_effect=ValueError("x")):
            row = {**attempt("C D E F G A", 0.5, 1), "revision": "x"}
        self.assertEqual([t["error"] for t in row["tries"]], ["x"])
        with redirect_stdout(io.StringIO()) as printed:
            rows = report.passings([row])
            report.passing_table(rows)
            report.stray_table(rows)
            report.versions_table({name: rows for name in report.VERSIONS})
        self.assertIn("| C D E F G A | 0.5 | even | 1 | 0 | 0 | 0 | 0 | 0 | 0 of 1 |", printed.getvalue())

    def test_the_other_manners_have_their_own_file(self):
        asked = []

        class Pool:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def submit(self, _, *hand, **__): asked.append(hand)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(passing, "ProcessPoolExecutor", Pool), mock.patch.object(passing, "as_completed", lambda _: []):
            passing.main(Path(folder) / "a.jsonl")
            even, asked[:] = list(asked), []
            passing.main(Path(folder) / "b.jsonl", "manners")
            manners, asked[:] = list(asked), []
            passing.main(Path(folder) / "c.jsonl", "down")
            down, asked[:] = list(asked), manners
        self.assertEqual({h[:2] for h in down}, {(passing.backwards(name), ioi) for name, ioi in passing.CASES})
        self.assertEqual(len(down), len(even))
        self.assertEqual((len(even), {h[3] for h in even}), (len(passing.CASES) * passing.DRAWS, {"even"}))
        self.assertEqual({h[3] for h in asked}, set(passing.MANNERS) - {"even"})
        self.assertEqual(({h[:2] for h in asked}, len(asked)), ({passing.MANNERED}, 5 * passing.DRAWS))

    def test_the_work_of_the_slips_is_kept_apart(self):
        for slips in (True, False):
            piano = BodyPiano((Place("r", 3, 76),), slips=slips, timestep=passing.STEP)
            piano.start(*piano.ready(aim=True))
            piano.data.qvel[:] = 0.3 * np.sin(np.arange(piano.model.nv))
            meter = passing.Watch(piano)
            meter(np.full(piano.model.nu, 0.2))
            read = meter.read()
            self.assertEqual("slip_work_J" in read, slips)
            if slips:
                self.assertGreater(read["slip_work_J"] + read["slip_negative_work_J"], 0)
                self.assertAlmostEqual(read["joint_work_J"] - read["joint_negative_work_J"], read["work_J"] - read["negative_work_J"]
                                       + read["slip_work_J"] - read["slip_negative_work_J"], places=12)

    def test_correct(self):
        asked = first_asked(GOAL)
        self.assertEqual(correct(found(), NOTES, GOAL, asked)[0], ONSETS)
        on = found()["onsets"]
        times, speeds, lifts = correct(found(onsets=[(72, 0.41, 0.8 * SPEED)] + on[1:], releases=[(72, 0.92, 0.1)]), NOTES, GOAL, asked)
        self.assertLess(times[0], ONSETS[0])
        self.assertGreater(speeds[0], SPEED)
        self.assertLess(lifts[0], asked[2][0])
        self.assertEqual((times[1:], lifts[1:]), (asked[0][1:], asked[2][1:]))

    def test_each_note_has_its_own_speed_and_end(self):
        goal = passing.wanted(6, 0.5, "accented")
        self.assertEqual((goal.speeds[:2], goal.ends[1]), ([0.35, 0.2], ONSETS[2]))
        self.assertAlmostEqual(goal.ends[0], ONSETS[0] + 0.3)
        good = found(onsets=[(k, t, v) for (_, k), t, v in zip(NOTES, goal.onsets, goal.speeds)],
                     releases=[(k, t, 0.1) for (_, k), t in zip(NOTES, goal.ends)])
        self.assertEqual((flaws(good, NOTES, goal), list(flaws(good, NOTES, GOAL))), ({}, ["speed", "release"]))
        asked = first_asked(goal)
        self.assertEqual(correct(good, NOTES, goal, asked), tuple(asked))
        speeds, lifts = correct(found(), NOTES, goal, asked)[1:]
        self.assertTrue(speeds[0] > 0.35 and speeds[1] < 0.2 and lifts[0] < asked[2][0] and lifts[1] == asked[2][1])

    def test_every_try_that_counts_is_played_again_by_effort(self):
        efforts, replayed = iter((3.0, 2.0, 2.5, 4.0)), []

        def played(*_, timestep=passing.STEP, guided=True, **__):
            if timestep < passing.STEP:
                replayed.append(timestep)
                return found(arm_effort=2.1, over_rad=0.06 if len(replayed) == 1 else 0.0)
            return found(arm_effort=next(efforts) if guided else 1.0)

        with mock.patch.object(passing, "play", played):
            result = attempt("C D E F G A", 0.5, 1)
        self.assertEqual([r["coarse_arm_effort"] for r in result["replays"]], [2.0, 2.5, 3.0, 4.0])
        self.assertEqual(replayed, [passing.STEP / 2] * 4)
        self.assertEqual([counts(r) for r in result["replays"]], [False, True, True, True])
        self.assertIsNone(result["unguided"])
        self.assertEqual(result["checks"], [])

    def test_right_notes_in_a_strained_body_are_checked_but_never_count(self):
        with mock.patch.object(passing, "play", lambda *_, **__: found(over_rad=0.06)):
            result = attempt("C D E F G A", 0.5, 1)
        self.assertEqual((len(result["replays"]), len(result["checks"])), (0, passing.ROUNDS))

    def test_the_thumb_passes_under_without_touching(self):
        result = play(NOTES, ioi=0.5)
        self.assertEqual([k for k, *_ in result["onsets"]], [n for _, n in NOTES])
        self.assertLess(max(abs(t - wanted) for (_, t, _), wanted in zip(result["onsets"], ONSETS)), 0.03)
        self.assertGreaterEqual(result["planned_room_m"], APART - passing.TIGHT)
        self.assertGreater(result["room_m"], 0)

    def test_a_thumb_that_reaches_far_goes_down_further_in(self):
        for name, further in (("C D E F G A", -0.003), ("C D E F G A B C", -0.003), ("C D E F G A B", 0.007), ("G A B C D E F", 0.007)):
            places, *_ = passage(PASSAGES[name])
            _, deeper = placement(BodyPiano(places).keyboard, places)
            self.assertEqual([d for d, p in zip(deeper, places) if p.finger == 1], [-0.003, further], name)

    def test_the_thumb_after_the_ring_finger(self):
        self.play_all("C D E F G A B")

    def test_a_whole_octave(self):
        self.play_all("C D E F G A B C")

    def play_all(self, name):
        notes = PASSAGES[name]
        goal = passing.wanted(len(notes), 0.5)
        result = play(notes, ioi=0.5)
        result = play(notes, ioi=0.5, asked=correct(result, notes, goal, first_asked(goal)), goal=goal)
        self.assertEqual(passing.NOTE_FLAWS & set(flaws(result, notes, goal)), set())
        self.assertGreater(result["room_m"], 0)


if __name__ == "__main__":
    unittest.main()
