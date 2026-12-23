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

    def test_limits_and_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.write_bytes(b"abc")
            self.assertEqual(driver.digest(source, 3), hashlib.sha256(b"abc").hexdigest())
            with self.assertRaisesRegex(ValueError, "size limit"):
                driver.digest(source, 2)
            with patch.object(driver, "MAX_METADATA", 2):
                with self.assertRaisesRegex(ValueError, "metadata size"):
                    driver.metadata(source)
            out = root / "result.json"
            driver.publish(out, {"ok": True})
            original = out.read_bytes()
            with self.assertRaises(FileExistsError):
                driver.publish(out, {"ok": False})
            self.assertEqual(out.read_bytes(), original)
            failed = root / "failed.json"
            with self.assertRaises(TypeError):
                driver.publish(failed, {"bad": object()})
            self.assertFalse(failed.exists())
            self.assertEqual(set(root.iterdir()), {source, out})

    def test_expanded_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "0.npz"
            np.savez(source, midi=np.zeros(100, dtype=np.uint8))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(driver, "MAX_EXPANDED", 10):
                with self.assertRaisesRegex(ValueError, "expanded input"):
                    driver.piece((root, 0, None, digest))

    def test_main_aggregation_and_failure(self):
        import json
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.json"
            manifest = {"source":"rcwang/for_elise", "revision":driver.for_elise.REVISION,
                        "pieces":[{"piece_id":i,"sha256":"mock"} for i in range(2)]}
            index.write_text(json.dumps(manifest), encoding="utf-8")
            (root / "key_bounds.json").write_text('{"keys": []}', encoding="utf-8")
            out = root / "out.json"
            def run(mode):
                def results(*args):
                    yield 0, [{"tolerance_us":10000,"matched":2}]
                    if mode == "failure":
                        raise RuntimeError("worker failed")
                    if mode == "mutation":
                        index.write_text("{}", encoding="utf-8")
                    yield 1, [{"tolerance_us":10000,"matched":3}]
                with patch.object(sys, "argv", ["driver", str(root), str(out)]), \
                     patch.object(driver.for_elise, "PIECES", 2), \
                     patch.object(driver, "ProcessPoolExecutor") as pool:
                    pool.return_value.__enter__.return_value.map.side_effect = results
                    driver.main()
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                run("failure")
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "metadata changed"):
                run("mutation")
            self.assertFalse(out.exists())
            index.write_text(json.dumps(manifest), encoding="utf-8")
            run("ok")
            self.assertEqual(json.loads(out.read_bytes())["totals"], {"10000":{"matched":5}})
            with self.assertRaises(SystemExit):
                run("ok")
            out.unlink()
            manifest["revision"] = "wrong"
            index.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "revision"):
                run("ok")
            self.assertFalse(out.exists())
