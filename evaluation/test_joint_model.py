import json
import tempfile
import types
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import joint_model
except ImportError:
    joint_model = None
try:
    import motion_model
except ImportError:
    motion_model = None


def piece(size, seed=0):
    rng = np.random.default_rng(seed)
    on = np.cumsum(rng.choice([0, .1, .25], size)) + 1
    left = rng.integers(2, size=size)
    pitch = np.where(left, rng.integers(40, 58, size), rng.integers(62, 80, size))
    return [(float(a), float(a) + .2, int(p), int(h), int(f)) for a, p, h, f in zip(
        on, pitch, left, rng.integers(0, 6, size))]


@unittest.skipUnless(joint_model, "needs numpy and torch")
class Joint(unittest.TestCase):
    def test_mirror_swaps_hands_and_keeps_fingers(self):
        rows = piece(40)
        plain, turned = (joint_model.ordered(rows, 0, m) for m in (False, True))
        for a, b in ((plain, turned),):
            first, second = ({int(row): (int(p), int(h), int(f)) for row, _, _, p, h, f in zip(*v)}
                             for v in (a, b))
            for row, (p, h, f) in first.items():
                self.assertEqual(second[row], (124 - p, 1 - h, f))

    def test_padding_does_not_change_a_chunk(self):
        torch.manual_seed(0)
        model = joint_model.Joint(32, 1, 4, 16).eval()
        short, long = (tuple(v[:n] for v in joint_model.prepare(piece(50, n), 0, False)) for n in (20, 50))
        with torch.no_grad():
            alone = model.encode(*joint_model.collate([short]))[0]
            padded = model.encode(*joint_model.collate([short, long]))[0, :20]
        self.assertLess(float((alone - padded).abs().max()), 1e-5)

    def test_wrong_hands_teach_no_finger(self):
        item = tuple(joint_model.prepare(piece(60), 0, False))
        torch.manual_seed(0)
        model = joint_model.Joint(32, 1, 4, 16).eval()
        state = model.encode(*joint_model.collate([item]))
        wrong = item[6].copy()
        wrong[:10] = 1 - wrong[:10]
        hidden = item[7].copy()
        hidden[:10] = -1
        with torch.no_grad():
            a = joint_model.finger_loss(model, state, [item], [wrong])
            b = joint_model.finger_loss(model, state, [(*item[:7], hidden)], [wrong])
        self.assertAlmostEqual(float(a), float(b), places=5)

    def test_training_predicts_every_row(self):
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=2, rate=1e-3)
        rows = piece(150)
        model = joint_model.train([rows], options)
        left, own, given = joint_model.predict(model, rows)
        self.assertEqual((left.shape, own.shape, given.shape), ((150,), (150, 5), (150, 5)))
        np.testing.assert_allclose(own.sum(1), 1, atol=1e-4)

    @unittest.skipUnless(joint_model and torch.cuda.is_available(), "needs a GPU")
    def test_gpu_gives_the_same_answers(self):
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=2, rate=1e-3, device="cuda")
        rows = piece(150)
        model = joint_model.train([rows], options)
        found = joint_model.predict(model, rows)
        for a, b in zip(found, joint_model.predict(model.cpu(), rows)):
            np.testing.assert_allclose(a, b, atol=1e-3)


@unittest.skipUnless(joint_model and motion_model, "needs numpy, pandas, scipy and torch")
class Motion(unittest.TestCase):
    def test_keys_are_symmetric_about_d(self):
        for p in range(21, 104):
            self.assertAlmostEqual(motion_model.key_x(p) + motion_model.key_x(124 - p), 2*motion_model.MIDDLE)

    def test_mirroring_twice_changes_nothing(self):
        rows = np.array([[*r, 64] for r in piece(20)], float)
        for kind, size in motion_model.POINTS.items():
            y = np.random.default_rng(0).normal(size=(5, size, 3))
            back = motion_model.mirrored(*motion_model.mirrored(rows, y, kind), kind)
            np.testing.assert_allclose(back[0], rows)
            np.testing.assert_allclose(back[1], y)

    def test_barred_works_are_never_read(self):
        row = dict(participant_id="7", piece_id="chopin_nocturne_op9_no2")
        self.assertEqual(motion_model.role(row), "barred")
        self.assertEqual(motion_model.role(row | dict(piece_id="mozart_k545_1")), "player")
        self.assertEqual(motion_model.role(dict(participant_id="3", piece_id="bach_minuet_g")), "piece")

    def test_fit_and_restore(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save(joint_model.Joint().state_dict(), tmp/"trunk.pt")
            (tmp/"cache").mkdir()
            rows = np.array([[*r, 64] for r in piece(30)], float)
            for split in ("train", "watch"):
                np.savez(tmp/"cache"/f"{split}.npz", rows=rows, y=np.random.default_rng(0).normal(
                    size=(200, 51, 3)).astype("f4")*50, about=json.dumps(dict(kind="sky", split=split)))
            options = types.SimpleNamespace(
                seed=0, device="cpu", cache=tmp/"cache", trunk=tmp/"trunk.pt", out=tmp/"out.pt", jobs=1,
                kinds=["sky"], width=16, rate=1e-3, steps=2, every=2)
            motion_model.fit(options)
            model, trunk = motion_model.restore(tmp/"out.pt", "cpu")
            self.assertIn("hand.weight", trunk)
            data = motion_model.gather(tmp/"cache", tmp/"trunk.pt", ("watch",), jobs=1)
            self.assertEqual(set(motion_model.errors(model, data, "cpu")), set(motion_model.GROUPS))


if __name__ == "__main__":
    unittest.main()
