import unittest
from key_profile import Touchweight, touchweight_profile


class ProfileTests(unittest.TestCase):
    def test_sparse(self):
        a = Touchweight(21, 60, 20)
        b = Touchweight(108, 50, 30)
        profile = touchweight_profile([a, b])
        self.assertEqual(set(profile), {21, 108})
        self.assertIsNone(profile.get(60))
        self.assertAlmostEqual(profile[21].forces()[0], 0.392266)
        with self.assertRaises(TypeError):
            profile[60] = a
        self.assertEqual(len(touchweight_profile([])), 0)

    def test_invalid(self):
        for pitch in (20, 109, True, 60.0):
            with self.subTest(pitch=pitch), self.assertRaises(ValueError):
                Touchweight(pitch, 60, 20)
        with self.assertRaises(ValueError):
            Touchweight(60, 20, 60)
        with self.assertRaises(ValueError):
            touchweight_profile([Touchweight(60, 60, 20), Touchweight(60, 50, 20)])
        with self.assertRaises(ValueError):
            touchweight_profile([{}])
