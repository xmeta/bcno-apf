import math
import unittest
from pianomotion_rotation import rotation_distance


class RotationTests(unittest.TestCase):
    def test_known_angles(self):
        for angle in (0., 1e-12, .1, math.pi, 2*math.pi):
            with self.subTest(angle=angle):
                self.assertAlmostEqual(rotation_distance((0,0,0),(angle,0,0)),
                                       min(angle,2*math.pi-angle), places=12)

    def test_wrap(self):
        self.assertAlmostEqual(rotation_distance((math.pi-.01,0,0),(-math.pi+.01,0,0)), .02)

    def test_orthogonal_axes(self):
        a=(math.pi/2,0,0)
        b=(0,math.pi/2,0)
        self.assertAlmostEqual(rotation_distance(a,b),2*math.pi/3)
        self.assertAlmostEqual(rotation_distance(a,b),rotation_distance(b,a))

    def test_invalid(self):
        for v in ((1,2),(math.nan,0,0),(0,math.inf,0)):
            with self.subTest(v=v), self.assertRaises(ValueError):
                rotation_distance(v,(0,0,0))


if __name__ == "__main__":
    unittest.main()
