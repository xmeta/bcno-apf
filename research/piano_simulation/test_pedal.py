import unittest

import mujoco
import numpy as np

from body_piano import RIGHT_LEG, BodyPiano, FootOffPedal, Performer, Place
from control import Stroke
from pedal import DEFAULTS, ENTRIES, NOSE, DamperPedal, Press


class PedalAloneTest(unittest.TestCase):
    """The lever without a body."""

    def build(self, **overrides):
        spec, pedal = mujoco.MjSpec(), DamperPedal(**overrides)
        pedal.add(spec, front=0.0)
        model = spec.compile()
        model.opt.timestep = 0.001
        pedal.bind(model)
        return pedal, model, mujoco.MjData(model)

    def press(self, force, seconds=3.0):
        pedal, model, data = self.build()
        steps = round(seconds / model.opt.timestep)
        for i in range(steps):
            before = pedal.depth(data)
            # A vertical force, 25 mm behind the front end, that grows slowly, so the pedal has no swing.
            data.qfrc_applied[pedal.dof] = force * min(1, 1.5 * i / steps) * pedal.arm * np.cos(data.qpos[pedal.at])
            mujoco.mj_step(model, data)
            pedal.note(before, data, model.opt.timestep)
        return pedal.depth(data), pedal.events

    def test_weight(self):
        p = DEFAULTS
        self.assertLess(self.press(p["force_at_rest"] + p["friction"] - 1)[0], 0.0005)
        self.assertGreater(self.press(p["force_at_rest"] + p["friction"] + 2)[0], 0.0005)
        half = (p["force_at_rest"] + p["force_at_bottom"]) / 2 + p["friction"]
        self.assertAlmostEqual(self.press(half)[0], p["travel"] / 2, delta=0.0005)
        self.assertAlmostEqual(self.press(p["force_at_bottom"] + p["friction"] + 5)[0], p["travel"], delta=0.0005)

    def test_dampers_leave_once(self):
        self.assertEqual([kind for kind, _ in self.press(50.0)[1]], ["dampers up"])
        self.assertEqual(self.press(18.0)[1], [])

    def test_position(self):
        pedal, model, data = self.build(aside=0.08, setback=0.1, height=0.07)
        mujoco.mj_forward(model, data)
        end = data.geom(DamperPedal.NAME)
        np.testing.assert_allclose(end.xpos, [-0.08, -0.1 - NOSE, 0.07 - NOSE], atol=1e-9)

    def test_values(self):
        for name, entry in ENTRIES.items():
            if name != "comment":
                self.assertLessEqual(entry["low"], entry["value"], name)
                self.assertGreaterEqual(entry["high"], entry["value"], name)
                self.assertIn(entry["basis"], ("literature", "assumed", "chosen"))
        for bad in ({"colour": 1.0}, {"mass": 0.0}, {"mass": float("nan")}, {"friction": 20.0}, {"travel": 0.07},
                    {"lift_depth": 0.03}, {"force_at_bottom": 10.0}):
            with self.assertRaises(ValueError):
                DamperPedal(**bad)


class PedalWithBodyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piano = BodyPiano((Place("r", 3, 79),), pedal=DamperPedal())
        cls.ready = cls.piano.ready()

    def test_foot_presses_and_lets_go_while_the_hand_plays(self):
        piano, press = self.piano, Press(0.3, 0.62)
        player = Performer(piano, self.ready, {0: [Stroke(3, 0.25, 0.25, hold=0.05, up=0.08)]}, 0.75, pedal=[press])
        player.play()
        self.assertEqual([piano.keys[e.key] for e in piano.events if e.kind == "onset"], [79])
        self.assertEqual([kind for kind, _ in piano.pedal.events], ["dampers up", "dampers down"])
        for (_, time), wanted in zip(piano.pedal.events, (press.down, press.up)):
            self.assertAlmostEqual(time, wanted, delta=0.04)
        self.assertLess(piano.pedal.depth(piano.data), 0.001)

    def test_only_the_right_leg_steps_on_it(self):
        piano, (q, _) = self.piano, self.ready
        down = piano.tread(q, -0.02)
        moved = {piano.model.joint(j).name for j in range(1, piano.model.njnt)
                 if abs(down[piano.model.jnt_qposadr[j]] - q[piano.model.jnt_qposadr[j]]) > 1e-9}
        # The knee carries tied joints with it.
        moved = {name for name in moved if name in piano.names}
        self.assertLessEqual(moved, set(RIGHT_LEG))
        piano.look(down)
        self.assertAlmostEqual(np.mean([gap for gap, _, _ in piano.sole(piano.scratch)]), 0, 5)
        for point, _ in piano.heel(piano.scratch):
            self.assertAlmostEqual(point[2], -0.001, 5)

    def test_slope_of_the_gap(self):
        """The direction in which the pedal pushes is the slope of the gap, checked by finite differences."""
        piano, (q, _) = self.piano, self.ready
        piano.look(q)
        slopes = [piano.foot_slope(piano.scratch, point, up) for _, point, up in piano.sole(piano.scratch)]
        for name in RIGHT_LEG:
            joint, step, gaps = piano.model.joint(name), 1e-6, []
            for sign in (1, -1):
                other = q.copy()
                other[joint.qposadr[0]] += sign * step
                piano.look(other)
                gaps.append([gap for gap, _, _ in piano.sole(piano.scratch)])
            wanted = (np.array(gaps[0]) - gaps[1]) / (2 * step)
            np.testing.assert_allclose([s[joint.dofadr[0]] for s in slopes], wanted, atol=1e-5, err_msg=name)

    def test_depths_and_forces_hold_at_the_load_point(self):
        """The foot moves the end of the lever, further than the load point and with less force."""
        for change in ({}, {"load_inset": 0.04, "lever": 0.18}, {"load_inset": 0.0}):
            with self.subTest(change):
                piano = BodyPiano((Place("r", 3, 79),), pedal=DamperPedal(**change))
                pedal, d, dof = piano.pedal, piano.scratch, piano.pedal.dof
                q, levels = self.ready[0], {}
                for height in (0.001, 0.0, -0.001, -0.015):
                    down = piano.tread(q, height)
                    piano.look(down)
                    levels[height] = piano.ball(d, "foot_col1_r")[2]
                    if height <= 0:
                        self.assertAlmostEqual(np.mean([gap for gap, _, _ in piano.sole(d)]), 0, 5)
                    end = d.geom(DamperPedal.NAME).xpos[2]
                    wanted = max(-height, 0)
                    self.assertAlmostEqual(pedal.depth(d), wanted, 9)
                    self.assertAlmostEqual(pedal.p["height"] - NOSE - end, wanted * pedal.nose_arm / pedal.arm, delta=1e-4)
                # The foot does not change its speed where it meets the pedal.
                above, below = levels[0.001] - levels[0.0], levels[0.0] - levels[-0.001]
                self.assertAlmostEqual(above / below, 1, delta=0.01)
                # The planned push of the sole carries the spring at 15 mm.
                mujoco.mj_forward(piano.model, d)
                force = pedal.force(0.015, 0.0, 0.0)
                hinge = d.body(DamperPedal.NAME).xpos
                for push, point, up in piano.sole_forces(d, force):
                    turn = np.cross(point - hinge, -push * up) @ [-1, 0, 0]
                    self.assertAlmostEqual(turn / -d.qfrc_passive[dof], 1, delta=0.005)

    def test_foot_beside_the_pedal(self):
        piano, (q, _) = self.piano, self.ready
        d, nose = piano.scratch, piano.model.geom(DamperPedal.NAME).id
        piano.look(piano.tread(q, 0.0))
        self.assertTrue(piano.on_pedal(d))
        d.geom_xpos[nose, 0] += 0.1
        self.assertFalse(piano.on_pedal(d))
        d.geom_xmat[nose] = d.geom("foot_col1_r").xmat
        with self.assertRaises(FootOffPedal):
            piano.sole(d)
        # Axes that cross have no direction between them.
        piano.look(piano.tread(q, 0.0))
        g = d.geom("foot_col1_r").id
        d.geom_xpos[nose] = d.geom_xpos[g]
        with self.assertRaisesRegex(FootOffPedal, "cross"):
            piano.sole(d)
        for place in ({"setback": 0.6}, {"aside": 0.7}):
            far = BodyPiano((Place("r", 3, 79),), pedal=DamperPedal(**place))
            self.assertIsNone(far.tread(q, 0.0))

    def test_push_that_would_not_turn_the_pedal(self):
        piano, (q, _) = self.piano, self.ready
        d, hinge = piano.scratch, piano.model.body(DamperPedal.NAME).id
        piano.look(piano.tread(q, 0.0))
        rows = piano.sole_forces(d, 20.0)
        self.assertTrue(all(np.isfinite(push) and push > 0 for push, _, _ in rows))
        _, point, up = piano.sole(d)[0]
        for behind in (0.0, -0.1):               # hinge on the line of the push, and on its other side
            d.xpos[hinge] = point - behind * np.cross(up, [1.0, 0, 0])
            with self.assertRaisesRegex(FootOffPedal, "cannot push"):
                piano.sole_forces(d, 20.0)

    def test_release_may_outlast_the_simulation(self):
        player = Performer(self.piano, self.ready, {}, 1.0, pedal=[Press(0.3, 1.0)])
        self.assertLess(player.foot[-1], 0)             # the foot is still on the pedal
        with self.assertRaisesRegex(ValueError, "simulation ends"):
            Performer(self.piano, self.ready, {}, 1.0, pedal=[Press(0.3, 1.01)])

    def test_presses_that_cannot_be_planned(self):
        for presses in ([Press(2.0, 3.0)], [Press(0.05, 0.5)], [Press(0.3, 0.35)], [Press(0.3, 0.6), Press(0.62, 0.9)],
                        [Press(0.3, 0.6, move=0.0)], [Press(float("nan"), 0.6)]):
            with self.assertRaises(ValueError):
                Performer(self.piano, self.ready, {}, 1.0, pedal=presses)
        plain = BodyPiano((Place("r", 3, 79),))
        with self.assertRaisesRegex(ValueError, "no pedal"):
            Performer(plain, (plain.model.qpos0, None), {}, 1.0, pedal=[Press(0.3, 0.6)])


if __name__ == "__main__":
    unittest.main()
