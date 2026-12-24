import unittest

import numpy as np

from leap import START, Leap
from leap_angles import angles, markers


class LeapTest(unittest.TestCase):
    def test_one_octave(self):
        leap = Leap(START + 12, 0.9)
        still = np.zeros(5)
        clamped, held = leap.judge(still, clamped=True), leap.judge(still)
        self.assertTrue(clamped["feasible"] and held["feasible"])
        # Holding the trunk leaves the arm's task alone and adds its own effort.
        self.assertAlmostEqual(clamped["effort"], held["effort_arms"], delta=0.05 * clamped["effort"])
        self.assertEqual(clamped["effort_trunk"], 0)
        self.assertGreater(held["effort_trunk"], 0.1)
        moving = leap.judge(np.append(still, [0, 0.1, 0.1, 0]))
        self.assertTrue(moving["feasible"])
        self.assertGreater(moving["com_travel_m"], 3 * held["com_travel_m"])

    def test_out_of_reach_without_the_trunk(self):
        leap = Leap(START + 24, 0.9)
        far = leap.judge(np.zeros(5))
        self.assertIsNone(far["effort"])
        self.assertTrue(0 < far["reached"] < 1)
        self.assertTrue(leap.judge(np.append(np.zeros(5), [0, 0.1, 0.1, 0]))["feasible"])

    def test_marker_angles_have_the_recorded_signs(self):
        body = Leap(START + 12, 0.9).body
        for joint, angle, sign in (("flex_extension", "trunk_flexion", -1), ("lat_bending", "trunk_lean_right", 1),
                                   ("axial_rotation", "trunk_turn_left", 1)):
            q, bent = body.model.qpos0, body.model.qpos0.copy()
            bent[body.model.joint(joint).qposadr[0]] = 0.1
            body.expand(bent)
            found = angles(markers(body, [q, bent]))
            change = {name: found[name][1] - found[name][0] for name in ("trunk_flexion", "trunk_lean_right", "trunk_turn_left")}
            self.assertGreater(sign * change.pop(angle), 5)
            self.assertLess(max(map(abs, change.values())), 0.5)


if __name__ == "__main__":
    unittest.main()
