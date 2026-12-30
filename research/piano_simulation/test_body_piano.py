import unittest

import mujoco
import numpy as np

from body_piano import BodyPiano, Performer, Place
from control import Stroke


class BodyPianoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piano = BodyPiano()
        cls.ready = cls.piano.ready()

    def test_both_hands_play(self):
        """Right hand, then left, on muscles alone, while bench and floor carry the body."""
        piano = self.piano
        strokes = {0: [Stroke(3, 0.2, 0.25, hold=0.05, up=0.08)], 1: [Stroke(3, 0.35, 0.25, hold=0.05, up=0.08)]}
        player = Performer(piano, self.ready, strokes, 0.55)
        player.play()
        onsets = [e for e in piano.events if e.kind == "onset"]
        self.assertEqual([piano.keys[e.key] for e in onsets], [79, 50])
        self.assertEqual([piano.keys[e.key] for e in piano.events if e.kind == "release"], [79, 50])
        for event, wanted in zip(onsets, (0.2, 0.35)):
            self.assertAlmostEqual(event.time, wanted, delta=0.012)
            self.assertAlmostEqual(event.velocity, 0.25, delta=0.05)
        # The most is missing for a few ms when a finger that pressed on the key bed starts to lift.
        self.assertLess(player.unmet, 13.0)
        load = piano.loads()
        self.assertAlmostEqual((load["seat"] + load["foot"])[2], piano.mass * 9.81, delta=40)
        # The same excitations from the same start give the same motion.
        end = piano.data.qpos.copy()
        piano.start(*self.ready)
        for u in player.excitations:
            for _ in range(player.steps):
                piano.step(u)
        np.testing.assert_array_equal(piano.data.qpos, end)

    def test_keys_lie_where_the_keyboard_says(self):
        piano, model = self.piano, self.piano.model
        piano.start(*self.ready)
        self.assertEqual(piano.keys, (*range(46, 55), *range(75, 84)))
        for i, note in enumerate(piano.keys):
            geom = piano.data.geom(f"key{i}")
            half = model.geom(f"key{i}").size
            top = geom.xpos + geom.xmat.reshape(3, 3) @ [0, half[1], half[2]]        # front edge
            black = piano.keyboard.is_black(note)
            self.assertAlmostEqual(top[1], piano.key_front - (0.05 if black else 0), 4)
            self.assertAlmostEqual(top[2], piano.key_height + (0.013 if black else 0), 4)
        x = {note: piano.data.geom(f"key{i}").xpos[0] for i, note in enumerate(piano.keys)}
        self.assertAlmostEqual(x[76] - x[77], 0.0235)
        self.assertAlmostEqual(x[78] - x[80], piano.keyboard.distance(78, 80))
        self.assertAlmostEqual(piano.key_levers[piano.keys.index(78)], piano.p["key_length"] - 0.05)

    def test_height_and_dip_of_the_white_keys(self):
        """The tops lie 730 mm above the floor, and a key pushed to its end stop is 10 mm lower at the front edge."""
        piano, model = self.piano, self.piano.model
        data = mujoco.MjData(model)
        top = lambda i: (data.geom(f"key{i}").xpos + data.geom(f"key{i}").xmat.reshape(3, 3) @ [0, *model.geom(f"key{i}").size[1:]])[2]
        for i, note in enumerate(piano.keys):
            if piano.keyboard.is_black(note):
                continue
            joint = model.joint(f"key{i}")
            data.qpos[joint.qposadr[0]] = 0
            mujoco.mj_forward(model, data)
            up = top(i)
            data.qpos[joint.qposadr[0]] = joint.range[1]
            mujoco.mj_forward(model, data)
            self.assertAlmostEqual(up, 0.730, 6)
            self.assertAlmostEqual(up - top(i), 0.010, 4)

    def test_downweight(self):
        """A weight 1 g below the wanted one leaves a key in place just above the let-off, 1 g more sinks it."""
        piano = BodyPiano((Place("r", 3, 108), Place("l", 3, 22)))
        m, d, wanted = piano.model, piano.data, {21: 55.0, 22: 55 - 5 / 87, 107: 50 + 5 / 87, 108: 50.0}
        for note, grams in wanted.items():
            i = piano.keys.index(note)
            dof = piano.key_dofs[i]
            for more, sinks in ((-1, False), (1, True)):
                piano.start(m.qpos0, 0)
                d.qpos[piano.key_qpos[i]] = np.arcsin(0.0079 / piano.key_levers[i])
                d.qfrc_applied[dof] = (grams + more) * 9.81e-3 * piano.key_levers[i]
                for _ in range(100):
                    mujoco.mj_step(m, d)
                self.assertEqual(piano.key_depth()[i] > 0.0080, sinks, (note, more))

    def test_settled_posture_costs_what_it_should(self):
        q, activation = self.ready
        self.assertLess((activation ** 2).sum(), 1.3 * (self.piano.balance(q)["activation"] ** 2).sum())

    def test_from_a_white_to_a_black_key(self):
        """The same finger moves 40 mm in and 13 mm up, and no other key sounds."""
        piano = BodyPiano((Place("r", 3, 79), Place("r", 3, 82)))
        strokes = {i: [Stroke(3, t, 0.25, hold=0.05, up=0.08)] for i, t in ((0, 0.25), (1, 0.75))}
        Performer(piano, piano.ready(), strokes, 0.85).play()
        onsets = [e for e in piano.events if e.kind == "onset"]
        self.assertEqual([piano.keys[e.key] for e in onsets], [79, 82])
        self.assertAlmostEqual(onsets[1].time, 0.75, delta=0.02)

    def play(self, places, strokes, seconds, late=0.025):
        """Play and compare the notes with the plan: all of them, no other, each at most `late` off."""
        piano = BodyPiano(tuple(Place(*p) for p in places))
        strokes = {i: [Stroke(3, t, 0.25, hold=0.02, up=0.08) for t in times] for i, times in strokes.items()}
        Performer(piano, piano.ready(), strokes, seconds).play()
        onsets = [(piano.keys[e.key], e.time) for e in piano.events if e.kind == "onset"]
        wanted = [(places[i][2], s.onset) for i, group in strokes.items() for s in group]
        self.assertEqual(len(onsets), len(wanted), onsets)
        for (note, time), (goal, when) in zip(sorted(onsets), sorted(wanted)):
            self.assertEqual(note, goal, onsets)
            self.assertAlmostEqual(time, when, delta=late)

    def test_triads_with_both_hands(self):
        """C major, thumbs included: C5 E5 G5 in the right hand, then C3 E3 G3 in the left."""
        places = (("r", 1, 72), ("r", 3, 76), ("r", 5, 79), ("l", 5, 48), ("l", 3, 52), ("l", 1, 55))
        self.play(places, {i: [0.2 if i < 3 else 0.3] for i in range(6)}, 0.42)

    def test_trill(self):
        """Fingers 2 and 4 in turn, 165 ms apart."""
        self.play((("r", 2, 76), ("r", 4, 79)), {0: [0.2, 0.53], 1: [0.365]}, 0.65)

    def test_white_and_black_together(self):
        self.play((("r", 2, 75), ("r", 4, 79)), {0: [0.2], 1: [0.2]}, 0.32)

    def test_planned_force_belongs_to_the_key_being_played(self):
        """A finger that plays B4, then B5 expects the weight of each, and the weight grows with depth."""
        piano = BodyPiano((Place("r", 3, 71), Place("r", 3, 83)))
        strokes = {i: [Stroke(3, t, 0.25, hold=0.1, up=0.08)] for i, t in ((0, 0.3), (1, 1.3))}
        player = Performer(piano, piano.ready(), strokes, 1.6)
        p, resting = piano.p, [piano.balance_force(note) for note in (71, 83)]
        self.assertGreater(resting[0] - resting[1], 0.005)
        for time, weight in zip((0.3, 1.3), resting):
            row = round((time - 0.03) / player.interval)       # on the way down, hammer on the key
            depth, speed = -player.height[row, 0], -np.gradient(player.height[:, 0], player.interval)
            wanted = (weight + p["balance_rise"] * depth / p["key_travel"] + p["key_friction"]
                      + p["key_damping"] * speed[row] + p["key_mass"] * np.gradient(speed, player.interval)[row])
            self.assertGreater(depth, 0.001)
            self.assertAlmostEqual(player.force[row, 0], wanted, 6)

    def test_fingers_stay_within_their_ranges(self):
        piano = BodyPiano((Place("r", 2, 75), Place("r", 4, 79)))
        q, _ = piano.ready()
        joint = piano.model.joint("mcp2_abduction_r")
        self.assertLessEqual(abs(q[joint.qposadr[0]]), joint.range[1] + 0.03)

    def test_every_finger_has_a_tip(self):
        for side in "rl":
            tips = [self.piano.tip_of(side, finger) for finger in (1, 2, 3, 4, 5)]
            self.assertEqual(len({tuple(t) for t in tips}), 5)

    def test_bad_input(self):
        for place in (Place("x", 3, 60), Place("r", 6, 60), Place("r", 3, 109)):
            with self.assertRaises(ValueError):
                BodyPiano((place,))
        for overrides in ({"key_length": 0.055}, {"key_length": 0.14}, {"key_friction": 0.3}):
            with self.assertRaises(ValueError):
                BodyPiano(overrides=overrides)

    def test_strokes_that_cannot_be_planned(self):
        """At 0.25 m/s a stroke begins 0.12 s before its onset; the finger must be up by then."""
        def plan(*strokes, seconds=1.0, place=0):
            return Performer(self.piano, self.ready, {place: list(strokes)}, seconds, interval=0.01)
        first = Stroke(3, 0.2, 0.25, hold=0.05, up=0.08)
        close, enough = (Stroke(3, t, 0.25, hold=0.05, up=0.08) for t in (0.44, 0.46))
        plan(first, enough)
        with self.assertRaisesRegex(ValueError, "before the finger is up"):
            plan(first, close)
        for bad in (Stroke(3, 0.05, 0.25), Stroke(3, 0.3, 0.0), Stroke(3, 0.3, -1.0), Stroke(3, 0.3, 0.25, up=0.0),
                    Stroke(3, 0.3, 0.25, hold=-0.1), Stroke(3, 0.3, float("nan"))):
            with self.assertRaises(ValueError):
                plan(bad)
        for more in ({"seconds": 0.505}, {"seconds": 0.0}, {"seconds": -1.0}, {"place": 2}):
            with self.assertRaises(ValueError):
                plan(first, **more)


if __name__ == "__main__":
    unittest.main()
