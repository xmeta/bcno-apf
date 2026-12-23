import unittest
from pianomotion_density_sensitivity import compare


class SensitivityTests(unittest.TestCase):
    def test_matched(self):
        def source(scale, levels):
            return {"results": [{"record": ["a", "b"], "bins": [
                dict(low=k, left=k*scale, right=k*scale, paired=k*scale)
                for k in levels]}]}
        a, b, c = [source(s, (0, 1, 2, 4)) for s in (1, 2, 3)]
        result = compare([a, b, c])
        self.assertEqual(result["common_recordings"], 1)
        self.assertEqual([r["mean"] for r in result["contrasts"][:3]], [1, 2, 3])
        with self.assertRaises(ValueError):
            compare([a, b, source(3, (0, 1))])
        with self.assertRaises(ValueError):
            compare([a, b, {"results": []}])
