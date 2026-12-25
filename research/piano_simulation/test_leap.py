import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from leap import FIRST, OVERLAP, ROOT_N, ROOT_NM, START, Leap, played_well
from leap_angles import angles, markers
from runs import finished, revision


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

    def test_a_body_without_support_is_not_feasible(self):
        leap = Leap(START + 12, 0.9)
        still = np.zeros(5)
        self.assertLess(leap.judge(still)["root_N"], 0.01 * ROOT_N)
        whole = leap.body.bounds

        def nothing_to_sit_or_stand_on(*args):
            top = whole(*args)
            top[leap.body.model.nu:] = 0
            return top

        leap.body.bounds = nothing_to_sit_or_stand_on
        falling = leap.judge(still)
        self.assertFalse(falling["feasible"])
        self.assertGreater(falling["root_N"], 100)          # most of the body's weight is missing
        self.assertGreater(falling["root_Nm"], ROOT_NM)
        self.assertTrue(leap.judge(still, clamped=True)["feasible"])        # held from outside, it needs neither

    def test_arm_must_not_pass_through_the_body(self):
        """Two octaves down, the right upper arm meets the ribs unless the trunk turns out of its way."""
        leap = Leap(START - 24, 0.9)
        still = np.zeros(5)
        self.assertGreater(leap.judge(still)["overlap_m"], 5 * OVERLAP)
        self.assertFalse(leap.judge(still)["feasible"])
        self.assertEqual(leap.judge(np.append(still, [0, 0.12, 0.12, 0]))["overlap_m"], 0)

    def test_played_well(self):
        def record(*onsets):
            return {"note": 91, "seconds": 0.6, "played": {"onsets": [list(o) for o in onsets]}}

        first, second = (START, FIRST, 0.22), (91, FIRST + 0.6, 0.22)
        self.assertTrue(played_well(record(first, second)))
        self.assertFalse(played_well(record(first, (91, FIRST + 0.63, 0.22))))      # late
        self.assertFalse(played_well(record(first, (91, FIRST + 0.6, 0.15))))       # soft
        self.assertFalse(played_well(record(first, second, (93, FIRST + 0.61, 0.1))))
        self.assertFalse(played_well(record(first)))
        self.assertIsNone(played_well({"note": 91, "seconds": 0.6}))

    def test_results_of_other_code_or_budget_are_refused(self):
        self.assertNotEqual(revision("leap.py", budget=1), revision("leap.py", budget=2))
        self.assertNotEqual(revision("leap.py", budget=1), revision("runs.py", budget=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.jsonl"
            self.assertEqual(finished(path, "a"), [])
            path.write_text(json.dumps({"revision": "a"}) + "\n")
            self.assertEqual(len(finished(path, "a")), 1)
            self.assertRaises(ValueError, finished, path, "b")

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
