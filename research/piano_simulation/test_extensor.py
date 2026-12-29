import unittest
from unittest import mock

import mujoco
import numpy as np

from body_piano import BodyPiano, Place
from extensor import SLIPS, SOFT, dense_levers


class ExtensorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piano = BodyPiano((Place("r", 3, 76),), slips=True, timestep=0.0005)
        cls.slips = cls.piano.slips

    def bent(self, middle, end):
        q = self.piano.model.qpos0.copy()
        q[self.slips.at_middle], q[self.slips.at_end] = middle, end
        return q

    def test_all_tendons_of_both_hands(self):
        names = [self.piano.model.actuator(i).name for i in self.slips.muscles]
        self.assertEqual(names, [*SLIPS, *(n + "_l" for n in SLIPS)])

    def test_the_end_slip_is_slack_when_the_middle_joint_is_bent(self):
        self.assertLess(self.slips.share(self.bent(1.2, 0.0)).max(), 0.25)
        self.assertLess(self.slips.longer(self.bent(1.2, 0.0)).max(), 0)

    def test_the_end_slip_is_tight_when_only_the_end_joint_is_bent(self):
        self.assertGreater(self.slips.share(self.bent(0.0, 0.8)).min(), 0.95)

    def test_both_are_tight_when_the_finger_is_straight(self):
        np.testing.assert_allclose(self.slips.longer(self.bent(0.0, 0.0)), 0, atol=1e-9)

    def test_an_end_joint_that_is_too_straight(self):
        slips, q = self.slips, self.bent(1.2, 0.1)
        found = slips.stretched(q)
        self.assertEqual([finger for finger, *_ in found], [2, 3, 4, 5])
        for finger, short, slope in found:
            self.assertGreater(short, 0)
            step = np.zeros(self.piano.model.nv)
            step[np.flatnonzero(slope)] = 1e-3               # neither joint has another coordinate, and both are hinges
            moved = q.copy()
            moved[self.piano.model.jnt_qposadr[self.piano.model.dof_jntid[np.flatnonzero(slope)]]] += 1e-3
            left = {f: s for f, s, _ in slips.stretched(moved)}[finger]
            self.assertAlmostEqual(short - left, slope @ step, delta=3e-7)
        self.assertEqual(slips.stretched(self.bent(0.5, 0.8)), [])

    def test_the_levers_are_those_of_one_smooth_length(self):
        # Then the slips neither make nor lose energy at a constant force.
        slips, m, d = self.slips, self.piano.model, mujoco.MjData(self.piano.model)

        def length(q):
            d.qpos[:] = q
            mujoco.mj_fwdPosition(m, d)
            longer = slips.longer(q)
            return d.actuator_length[slips.muscles] - longer + SOFT * np.logaddexp(0, longer / SOFT)

        for middle, end in ((0.75, 0.2), (1.02, 0.4), (0.33, 0.1)):
            q = self.bent(middle, end)
            length(q)
            levers = dense_levers(m, d)
            slips.correct(q, levers)
            for at, dof in ((slips.at_middle, slips.middle), (slips.at_end, slips.end)):
                for tendon in range(len(slips.muscles)):
                    up, down = q.copy(), q.copy()
                    up[at[tendon]] += 1e-4
                    down[at[tendon]] -= 1e-4
                    slope = (length(up) - length(down))[tendon] / 2e-4
                    self.assertAlmostEqual(levers[slips.muscles[tendon], dof[tendon]], slope, delta=2.5e-4)

    def moving(self, load=None):
        """The hand in motion, with forces from outside on all its joints."""
        m, d = self.piano.model, mujoco.MjData(self.piano.model)
        d.qpos[:] = self.piano.ready(aim=True)[0]
        d.qvel[:] = 0.3 * np.sin(np.arange(m.nv))
        d.act[:] = d.ctrl[:] = 0.2
        d.qfrc_applied[:] = 0 if load is None else load
        return m, d

    def test_what_the_slips_add_comes_on_top_of_forces_from_outside(self):
        load = 0.002 * np.cos(np.arange(self.piano.model.nv))
        m, d = self.moving(load)
        _, by_hand = self.moving(load)
        self.slips.step(d)
        np.testing.assert_array_equal(d.qfrc_applied, load)              # as the caller left them
        mujoco.mj_step1(m, by_hand)
        mujoco.mj_fwdActuation(m, by_hand)
        added = np.zeros(m.nv)
        force = by_hand.actuator_force[self.slips.muscles]
        for dof, change in zip((self.slips.middle, self.slips.end), self.slips.change(by_hand.qpos, dense_levers(m, by_hand))):
            np.add.at(added, dof, force * change)
        self.assertGreater(np.abs(added).max(), 0.001)
        self.assertAlmostEqual(self.slips.power.sum(), added @ by_hand.qvel, places=12)
        by_hand.qfrc_applied[:] = load + added
        mujoco.mj_step2(m, by_hand)
        np.testing.assert_allclose(d.qpos, by_hand.qpos, rtol=0, atol=1e-13)
        np.testing.assert_allclose(d.qvel, by_hand.qvel, rtol=0, atol=1e-10)
        _, without = self.moving()
        self.slips.step(without)
        self.assertGreater(np.abs(without.qvel[self.slips.end] - d.qvel[self.slips.end]).max(), 1e-3)     # they count
        np.testing.assert_array_equal(without.qfrc_applied, 0)

    def test_forces_from_outside_stay_when_a_step_fails(self):
        load = np.full(self.piano.model.nv, 0.001)
        _, d = self.moving(load)
        with mock.patch("extensor.mujoco.mj_step2", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.slips.step(d)
        np.testing.assert_array_equal(d.qfrc_applied, load)

    def test_without_slips_nothing_changes(self):
        plain = BodyPiano((Place("r", 3, 76),))
        self.assertIsNone(plain.slips)
        before = plain.data.qfrc_applied.copy()
        plain.advance()
        np.testing.assert_array_equal(plain.data.qfrc_applied, before)


if __name__ == "__main__":
    unittest.main()
