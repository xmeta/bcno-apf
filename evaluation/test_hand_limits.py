import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import hand_limits
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    hand_limits = None


def hands(count, side, seed=0):
    """Right or left hands with gently bent fingers, somewhere over the keys."""
    rng = np.random.default_rng(seed)
    out = np.zeros((count, 21, 3))
    base = np.array([[0, 0, 0], [-30, 30, -5], [-25, 90, 0], [0, 95, 3], [20, 90, 2], [40, 80, -2]], float)
    base[:, 0] *= 1 if side else -1
    out[:, hand_limits.PALM] = base
    axes = hand_limits.palm(out, side)
    for f in range(5):
        middle = np.radians([[15, -25, 10, 20], [5, 0, 35, 15], [0, 5, 35, 15], [5, 10, 35, 15], [0, 20, 30, 20]][f])
        angle = middle + np.radians(rng.uniform(-8, 8, (count, 4)))
        length = np.broadcast_to([40., 25, 18], (count, 3))
        out[:, 1 + 4*f:5 + 4*f] = hand_limits.build(out[:, 1 + 4*f], axes, angle, length, f)
    return out + rng.uniform(-300, 300, (count, 1, 3))


@unittest.skipUnless(hand_limits, "needs numpy")
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cache = Path(self.tmp.name)
        y = np.concatenate([hands(400, 0), hands(400, 1), np.zeros((400, 9, 3))], 1)
        np.savez(cache/"sky_a.npz", y=y, about=json.dumps(dict(split="train")))
        # Recordings set apart must not widen the ranges.
        np.savez(cache/"sky_b.npz", y=y*np.array([1, -1, 5]), about=json.dumps(dict(split="player")))
        self.limits = hand_limits.learn(cache)

    def test_observed_hands_are_inside_and_stay_put(self):
        for side in (0, 1):
            hand = hands(50, side, 1)
            self.assertFalse(hand_limits.outside(hand, side, self.limits).any())
            kept, left = hand_limits.project(hand, side, self.limits)
            self.assertLess(np.abs(kept - hand).max(), 3)
            self.assertLess(left.max(), 2)

    def test_a_finger_bent_backwards_is_found_and_mended(self):
        for side in (0, 1):
            hand = hands(50, side, 2)
            _, _, back = np.moveaxis(hand_limits.palm(hand, side), 1, 0)
            broken = hand.copy()
            broken[:, 7] += 30*back
            broken[:, 8] += 70*back
            self.assertEqual(hand_limits.outside(broken, side, self.limits).any(0).tolist(),
                             [False, True, False, False, False, False])
            kept, _ = hand_limits.project(broken, side, self.limits)
            self.assertFalse(hand_limits.outside(kept, side, self.limits).any())

    def test_a_reachable_key_is_held(self):
        hand = hands(20, 1, 3)
        goal = np.full((20, 5, 3), np.nan)
        goal[:, 2] = hands(20, 1, 4)[:, 12] - hands(20, 1, 4)[:, 0] + hand[:, 0]
        kept, left = hand_limits.project(hand, 1, self.limits, goal)
        self.assertLess(left[:, 2].max(), 3)
        self.assertTrue(np.isnan(left[:, 0]).all())
        self.assertFalse(hand_limits.outside(kept, 1, self.limits).any())

    def test_a_wrong_bone_length_is_found(self):
        hand = hands(5, 0, 5)
        hand[2, 20] += .5*(hand[2, 20] - hand[2, 19])
        self.assertEqual(hand_limits.outside(hand, 0, self.limits)[:, 4].tolist(), [False, False, True, False, False])
        hand = hands(5, 0, 5)
        hand[:, 20] += .8*(hand[:, 20] - hand[:, 19])
        self.assertTrue(hand_limits.outside(hand, 0, self.limits)[:, 4].all())

    def test_a_small_hand_is_not_a_broken_one(self):
        hand = hands(50, 1, 6)*.8
        self.assertFalse(hand_limits.outside(hand, 1, self.limits).any())
        kept, _ = hand_limits.project(hand, 1, self.limits)
        self.assertLess(np.abs(kept - hand).max(), 3)


if __name__ == "__main__":
    unittest.main()
