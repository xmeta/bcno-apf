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


class WorkTests(unittest.TestCase):
    def test_energy(self):
        from key_mechanics import downstroke_work
        r, k = downstroke_work(0.4, 0.2, 0.01, 0.05, 0.5)
        self.assertAlmostEqual(r, 0.006)
        self.assertAlmostEqual(k, 0.00625)
        self.assertEqual(downstroke_work(0, 0, 0, 0, 0), (0, 0))

    def test_scaling(self):
        from key_mechanics import downstroke_work
        r, k = downstroke_work(0.4, 0.2, 0.01, 0.05, 0.5)
        rr, kk = downstroke_work(0.4, 0.2, 0.02, 0.05, 1)
        self.assertAlmostEqual(rr, 2*r)
        self.assertAlmostEqual(kk, 4*k)

    def test_invalid_work(self):
        from key_mechanics import downstroke_work
        for args in ((1,1,0,1,1), (-1,1,1,1,1),
                     (1e308,1e308,10,1,1), (1,1,1,1e-300,1e-300)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                downstroke_work(*args)


class ReturnTests(unittest.TestCase):
    def test_kinematics(self):
        from key_mechanics import ideal_return_time
        t = ideal_return_time(0.005, 0.05, 0.2)
        self.assertAlmostEqual(t, 0.05)
        self.assertAlmostEqual(0.5 * (0.2 / 0.05) * t*t, 0.005)
        self.assertAlmostEqual(ideal_return_time(0.02, 0.05, 0.2), 2*t)
        self.assertAlmostEqual(ideal_return_time(0.005, 0.05, 0.8), t/2)

    def test_boundaries(self):
        from key_mechanics import ideal_return_time
        self.assertEqual(ideal_return_time(0, 1, 1), 0)
        for args in ((1,0,1), (1,1,0), (-1,1,1), (1,1,float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ideal_return_time(*args)
        self.assertAlmostEqual(ideal_return_time(1e300,1e300,1e300)/1e150, 2**0.5)
