import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import field
import passing


class FieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hand = field.Hand()
        low, high = cls.hand.ranges.T
        cls.angles = np.random.default_rng(0).uniform(low, high, (150, 20))

    def test_a_finger_has_its_four_joints(self):
        names = [[self.hand.model.joint(int(j)).name[:3] for j in joints] for joints in self.hand.joints]
        self.assertEqual(names[0], ["ip_", "mp_", "cmc", "cmc"])
        self.assertEqual(names[1:], [[f"md{f}", f"pm{f}", "mcp", "mcp"] for f in range(2, 6)])

    def test_known_distances(self):
        one = lambda *x: np.array([x], float)
        far, s, t = field.segments(one(0, 0, 0), one(1, 0, 0), np.ones(1), one(0, 0, 2), one(0, 1, 0), np.ones(1))      # crossing
        self.assertEqual((far[0], s[0], t[0]), (2, 0, 0))
        self.assertAlmostEqual(field.segments(one(0, 0, 0), one(1, 0, 0), np.ones(1), one(4, 0, 0), one(1, 0, 0), np.ones(1))[0][0], 2)  # in a line
        off, near = field.to_ellipsoid(np.array([[5.0, 0, 0], [0, 0, 0.5], [0, -4, 0]]), (3, 2, 1))
        np.testing.assert_allclose(off, [2, -0.5, 2], atol=1e-6)
        np.testing.assert_allclose(near, [[3, 0, 0], [0, 0, 1], [0, -2, 0]], atol=1e-5)
        same = np.eye(3)[None]
        for apart in (6.0, 4.5):                                    # 1 apart, and 0.5 into each other
            self.assertAlmostEqual(field.ellipsoids(one(0, 0, 0), same, (3, 2, 1), one(apart, 0, 0), same, (2, 3, 1))[0], apart - 5, 9)
        found = field.capsule_ellipsoid(one(0, 0, 4), one(1, 0, 0), np.ones(1), 0.5, one(0, 0, 0), same, (3, 2, 1))
        self.assertAlmostEqual(found[0], 2.5, 6)

    def test_the_search_of_mujoco_finds_the_exact_distance(self):
        exact, searched = self.hand.exact(self.angles), self.hand.searched(self.angles)
        use = exact > -field.DEEP
        self.assertGreater((use & (exact < 0)).sum(), 5)
        self.assertLess(np.abs(exact - searched)[use].max(), 1e-8)
        few = self.angles[:4]
        use = np.abs(exact[:4]) > 1e-4
        np.testing.assert_allclose(field.slopes(self.hand.searched, few)[use], field.slopes(self.hand.exact, few)[use], atol=1e-5)

    def test_points_on_the_thumb_in_exact_fields_of_the_links(self):
        exact = self.hand.exact(self.angles)
        found = field.by_points(self.hand, lambda g, x: field.to_link(self.hand, g, x), self.angles)
        use = exact > 0
        self.assertGreater((found - exact)[use].min(), -1e-9)      # points can only miss the nearest place
        self.assertLess((found - exact)[use].max(), 1.5e-3)

    def test_polynomials_follow_a_link(self):
        rng = np.random.default_rng(0)
        links, g = field.Links(self.hand, 7, rng, count=6000), self.hand.fingers[0][0]
        x = rng.uniform(-links.half[g], links.half[g], (2000, 3))
        true = field.to_link(self.hand, g, x)
        near = np.abs(true) < 0.003
        self.assertLess(np.median(np.abs(links(g, x) - true)[near]), 1e-3)
        out = np.array([[0, 0, links.half[g][2] + 0.01]])           # 1 cm outside the box, 3 cm from the link
        self.assertAlmostEqual(links(g, out)[0], 0.03, delta=2e-3)

    def test_mistakes_about_touching_are_counted_by_kind(self):
        true = np.array([[-0.001, -0.001, 0.001, 0.001], [0.0030, 0.0036, 0.1, -0.02]])
        found = np.array([[0.0005, -0.002, -0.001, 0.002], [0.0041, 0.0041, 0.2, 0.0]])
        row = field.judged(found, true)
        self.assertEqual((row["touching"], row["missed"], row["apart"], row["invented"], row["taken_for_planned_room"]), (3, 2, 5, 1, 1))
        self.assertEqual(row["pairs"], 6)                           # neither the far one nor the deep one
        self.assertAlmostEqual(row["error_mm"][3], 2.0)

    def test_a_field_that_gives_no_number_is_refused(self):
        true = np.array([[-0.001, 0.001, 0.002, 0.003]])
        steep = np.ones((1, 4, 20))
        field.judged(true, true, steep, steep)
        for bad in (np.nan, np.inf, -np.inf):
            for place in range(4):
                found, turned = true.copy(), steep.copy()
                found[0, place] = turned[0, place, 3] = bad
                for given in ((found, true), (true, found), (true, true, turned, steep), (true, true, steep, turned)):
                    with self.assertRaises(ValueError):
                        field.judged(*given)
        for given in ((true[:, :3], true), (true[0], true), (true, true, steep[:, :2], steep), (true, true, steep)):
            with self.assertRaises(ValueError):
                field.judged(*given)

    def test_every_posture_is_measured_once(self):
        angles = np.arange(700.0).reshape(-1, 1) * np.ones(20)
        for count in (0, 200, 700, 900):
            mixed = field.sampled_first(angles, count, np.random.default_rng(0))
            self.assertEqual(mixed.shape, angles.shape)
            np.testing.assert_array_equal(np.sort(mixed[:, 0]), angles[:, 0])
        self.assertGreater(field.sampled_first(angles, 200, np.random.default_rng(0))[:200, 0].max(), 500)      # from everywhere

    def test_hands_to_measure_on_are_not_fitted_to(self):
        with tempfile.TemporaryDirectory() as folder:
            for case, (name, _) in enumerate(passing.CASES):
                for draw in range(passing.DRAWS):
                    mark = 100 * case + draw
                    np.savez(Path(folder) / f"{case:02}_{draw}.npz", revision=passing.REVISION, first=np.full((1, 20), mark), plan=np.full((1, 20), mark + 0.5))
            found = {name: {int(x) for x in rows[:, 0]} for name, rows in field.postures(folder).items()}
            self.assertEqual(found["before"], found["after"])
            self.assertFalse(found["fit"] & found["after"])
            self.assertEqual(len(found["fit"]) + len(found["after"]), 96)
            for mark in found["fit"]:
                self.assertNotIn(mark % 100, field.UNSEEN)
                self.assertNotEqual(passing.CASES[mark // 100][0], field.HELD_OUT)
            np.savez(Path(folder) / "00_0.npz", revision="x", first=np.zeros((1, 20)), plan=np.zeros((1, 20)))
            with self.assertRaises(ValueError):
                field.postures(folder)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "the networks need torch, which nothing else here does")
    def test_networks_learn(self):
        with mock.patch.object(field, "drawn", side_effect=lambda hand, plans, count, rng: np.repeat(self.angles, 4, 0)):
            for kind in ("joints", "chain", "pair"):
                weights, steps = field.fit(kind, 0, None, 10, 64)
                net = field.Networks(self.hand, kind, [weights] * 4, 64)
                true = self.hand.exact(self.angles)[:, 0]
                off = np.abs(net(self.angles)[:, 0] - true)
                self.assertLess(np.median(off), 0.3 * np.std(true), kind)


    @unittest.skipUnless(importlib.util.find_spec("torch"), "the networks need torch, which nothing else here does")
    def test_kept_networks_are_used_only_if_they_would_be_made_the_same_way(self):
        plans, weights = self.angles, {"0.weight": np.ones((2, 3), np.float32)}
        calls = []

        class Here:                                                 # does at once what a pool of processes would
            def __init__(self, workers):
                pass

            __enter__ = lambda self: self
            __exit__ = lambda self, *error: None

            def submit(self, f, *args):
                calls.append(args)
                return mock.Mock(result=lambda: (weights, 7))

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(field, "ProcessPoolExecutor", Here):
            first = field.fitted(folder, plans, 5, 16)
            again = field.fitted(folder, plans, 5, 16)
            self.assertEqual(len(calls), 12)                        # three kinds, four fingers, once
            self.assertEqual(first[1:], again[1:])
            self.assertEqual(again[1]["pair"], [7] * 4)
            np.testing.assert_array_equal(again[0]["chain"][3]["0.weight"], weights["0.weight"])
            moved = plans.copy()
            moved[3, 5] += 1e-9
            with self.assertRaisesRegex(ValueError, "other postures_sha256"):
                field.fitted(folder, moved, 5, 16)
            for name, value, word in (("SEED", 1, "seed"), ("LOOSE", 0.2, "code_sha256"), ("network", lambda *args: None, "code_sha256")):
                with mock.patch.object(field, name, value), self.assertRaisesRegex(ValueError, f"other {word}"):
                    field.fitted(folder, plans, 5, 16)
            with mock.patch.object(passing, "REVISION", "x"), self.assertRaisesRegex(ValueError, "other model_revision"):
                field.fitted(folder, plans, 5, 16)
            path = Path(folder) / "networks_5_16.npz"
            (Path(folder) / "networks_6_16.npz").write_bytes(path.read_bytes())         # under the name of another
            with self.assertRaisesRegex(ValueError, "other seconds"):
                field.fitted(folder, plans, 6, 16)
            with np.load(path) as saved:
                arrays = {name: saved[name] for name in saved.files}
            np.savez(path, **{**arrays, "pair/2/0.weight": 2 * arrays["pair/2/0.weight"]})
            with self.assertRaisesRegex(ValueError, "not those that were kept"):
                field.fitted(folder, plans, 5, 16)
            np.savez(path, **{name: x for name, x in arrays.items() if name != "made"})         # as they were kept before
            with self.assertRaisesRegex(ValueError, "made with other"):
                field.fitted(folder, plans, 5, 16)
            self.assertEqual(len(calls), 12)


if __name__ == "__main__":
    unittest.main()
