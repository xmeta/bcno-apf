import hashlib
import io
import warnings
import zipfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error
import elise_sensitivity_driver as driver


def compact_fixture(path, **overrides):
    # Metadata-only/dummy arrays. The midi member is deliberately not a score.
    fields = dict(midi=np.array([1, 2], dtype=np.uint8),
                  tips=np.zeros((10, 2, 5, 3), np.int16),
                  dips=np.zeros((10, 2, 5, 3), np.int16),
                  valid=np.ones((10, 2), bool), keys=np.zeros((11, 11), np.uint8),
                  out_of_range=np.zeros(2, np.int64), frames=np.array(10, np.int64))
    fields.update(overrides)
    np.savez(path, **fields)


def replace_member(source, dest, name, content):
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(dest, "w") as new:
        for entry in old.infolist():
            new.writestr(entry.filename, content if entry.filename == name else old.read(entry))


def header_only(shape, dtype, version=1):
    out = io.BytesIO()
    write = (np.lib.format.write_array_header_1_0 if version == 1
             else np.lib.format.write_array_header_2_0)
    write(out, {"descr": np.dtype(dtype).str, "fortran_order": False, "shape": shape})
    return out.getvalue()


class DriverTests(unittest.TestCase):
    def test_piece(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "0.npz"
            compact_fixture(source, keys=np.zeros((10, 11), np.uint8))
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

    def test_valid_compact_header_and_real_numpy_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.npz"
            compact_fixture(source)
            with patch.object(driver.np, "load", side_effect=AssertionError("array allocated")):
                driver.validate_archive(source)
            # This is the actual existing compact-array loader, not mock data
            # from a real corpus. Keys may have one more frame than tips.
            tips, valid, down = driver.elise_labels.load(source)
            self.assertEqual(tips.shape, (10, 2, 5, 3))
            self.assertEqual(valid.shape, (10, 2))
            self.assertEqual(down.shape, (11, 88))

    def test_npy_header_rejection_precedes_payload_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.npz"
            compact_fixture(source)
            cases = [
                ("tips.npy", header_only((driver.MAX_FRAMES + 1, 2, 5, 3), np.int16), "invalid array dimensions"),
                ("tips.npy", header_only((10, 2, 5, 3), np.int16), "array payload size mismatch"),
                ("tips.npy", header_only((10, 2, 5, 3), np.float32), "invalid array dtype"),
                ("tips.npy", header_only((10, 2, 5, 3), np.int16, 2), "unsupported NPY version"),
                ("valid.npy", header_only((10, 2, 5), np.bool_), "invalid array dimensions"),
                ("frames.npy", header_only((1,), np.int64), "invalid metadata array dimensions"),
                ("out_of_range.npy", header_only((3,), np.int64), "invalid metadata array dimensions"),
                ("midi.npy", header_only((2, 1), np.uint8), "invalid array dimensions"),
            ]
            for i, (name, payload, reason) in enumerate(cases):
                bad = root / f"{i}.npz"
                replace_member(source, bad, name, payload)
                expected = driver.digest(bad, driver.MAX_FILE)
                with self.subTest(name=name, reason=reason), \
                     patch.object(driver.elise_labels, "load") as load, \
                     patch.object(driver.for_elise, "label_piece") as label, \
                     patch.object(driver.np, "load", side_effect=AssertionError("array allocated")):
                    with self.assertRaisesRegex(ValueError, reason):
                        driver.piece((root, i, None, expected))
                    load.assert_not_called()
                    label.assert_not_called()

    def test_archive_member_set_rejects_missing_extra_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.npz"
            compact_fixture(source)
            with zipfile.ZipFile(source) as old:
                members = [(entry.filename, old.read(entry)) for entry in old.infolist()]
            for i, entries in enumerate([members[:-1], members + [("extra.npy", b"")],
                                           members[:-1] + [members[0]]]):
                candidate = root / f"{i}.npz"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)  # intentional duplicate
                    with zipfile.ZipFile(candidate, "w") as archive:
                        for name, payload in entries:
                            archive.writestr(name, payload)
                with self.subTest(i=i), self.assertRaisesRegex(ValueError, "unexpected archive members|expanded input size"):
                    driver.validate_archive(candidate)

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
