import unittest
from key_mechanics import touchweight_components, reflected_mass


class KeyMechanicsTests(unittest.TestCase):
    def test_components(self):
        for down, up in ((60, 20), (50, 50), (0, 0), (50, 0)):
            balance, friction = touchweight_components(down, up)
            self.assertAlmostEqual(balance + friction, down * 0.00980665)
            self.assertAlmostEqual(balance - friction, up * 0.00980665)

    def test_lever(self):
        self.assertAlmostEqual(reflected_mass(0.002, 0.2), 0.05)
        self.assertAlmostEqual(reflected_mass(0.002, 0.1), 0.2)
        self.assertEqual(reflected_mass(0, 0.1), 0)

    def test_invalid(self):
        for x in (-1, float("nan"), float("inf"), True, "1"):
            with self.subTest(x=x):
                with self.assertRaises(ValueError):
                    touchweight_components(x, 0)
                with self.assertRaises(ValueError):
                    reflected_mass(1, x)
        with self.assertRaises(ValueError):
            touchweight_components(10, 20)
        with self.assertRaises(ValueError):
            reflected_mass(1, 0)
        with self.assertRaises(ValueError):
            reflected_mass(1, 1e-300)
