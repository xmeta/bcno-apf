import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error
import elise_sensitivity_driver as driver


class DriverTests(unittest.TestCase):
    def test_piece(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "0.npz"
            np.savez(source, midi=np.array([1, 2], dtype=np.uint8))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            tips = np.zeros((10, 2, 5, 3), dtype=np.int16)
            valid = np.ones((10, 2, 5), dtype=bool)
            down = np.zeros((10, 88), dtype=bool)
            with patch.object(driver.elise_labels, "load", return_value=(tips, valid, down)), \
                 patch.object(driver.for_elise, "label_piece", return_value=(0, [(0.0, 0.1, 60, False, 1)])), \
                 patch.object(driver.elise_labels, "label", return_value=[{"key":39,"frame":0}]):
                number, rows = driver.piece((root, 0, None, digest))
            self.assertEqual(number, 0)
            self.assertEqual([r["matched"] for r in rows], [1]*4)
            self.assertEqual([r["optimal_offset_us"] for r in rows], [0]*4)
            with self.assertRaisesRegex(ValueError, "input changed"):
                driver.piece((root, 0, None, "bad digest"))
