import unittest

import numpy as np

from leap import START, Leap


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


if __name__ == "__main__":
    unittest.main()
