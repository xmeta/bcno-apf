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

    def test_numeric_range(self):
        for x in (10**1000, -1, float("nan"), float("inf")):
            with self.subTest(x=x):
                with self.assertRaises(ValueError):
                    touchweight_components(50, x)
                with self.assertRaises(ValueError):
                    reflected_mass(x, 1)
        with self.assertRaises(ValueError):
            touchweight_components(5e-324, 0)
        with self.assertRaises(ValueError):
            reflected_mass(1e-300, 1e300)
        self.assertAlmostEqual(reflected_mass(1e300, 1e300) / 1e-300, 1)
        self.assertAlmostEqual(reflected_mass(1e-300, 1e-300) / 1e300, 1)
        balance, friction = touchweight_components(60, 20)
        self.assertAlmostEqual(balance, 0.392266)
        self.assertAlmostEqual(friction, 0.196133)
