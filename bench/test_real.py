"""Tests for the real-piece benchmark harness checks."""
import csv
import io
from types import SimpleNamespace
import hashlib
import tempfile
from unittest.mock import Mock, patch
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import real


def ok_result(cost0=10, cost1=20, path0="0123", path1="432"):
    return {
        "status": "ok",
        "cost_hand0": cost0,
        "cost_hand1": cost1,
        "path_hand0": path0,
        "path_hand1": path1,
    }


def error_result(hand=0, reason="no_feasible", tick=38, detail="detail"):
    return {
        "status": "error",
        "hand": hand,
        "reason": reason,
        "tick": tick,
        "detail": detail,
    }


class PreflightTests(unittest.TestCase):
    def test_matching_error_preflight(self):
        preflight = {
            "bem": error_result(),
            "bem2": error_result(detail="different wording"),
        }
        self.assertEqual(real.check_preflight("piece", preflight), "error")

    def test_mismatched_error_reason(self):
        preflight = {
            "bem": error_result(reason="no_feasible"),
            "bem2": error_result(reason="state_limit"),
        }
        with self.assertRaisesRegex(RuntimeError, "failure mismatch"):
            real.check_preflight("piece", preflight)

    def test_mismatched_error_tick(self):
        preflight = {
            "bem": error_result(tick=38),
            "bem2": error_result(tick=39),
        }
        with self.assertRaisesRegex(RuntimeError, "failure mismatch"):
            real.check_preflight("piece", preflight)

    def test_mismatched_error_hand(self):
        preflight = {
            "bem": error_result(hand=0),
            "bem2": error_result(hand=1),
        }
        with self.assertRaisesRegex(RuntimeError, "failure mismatch"):
            real.check_preflight("piece", preflight)

    def test_mixed_error_status(self):
        preflight = {"bem": error_result(), "bem2": ok_result()}
        with self.assertRaisesRegex(RuntimeError, "mixed preflight status"):
            real.check_preflight("piece", preflight)

    def test_exact_per_hand_parity(self):
        preflight = {"bem": ok_result(), "bem2": ok_result()}
        self.assertEqual(real.check_preflight("piece", preflight), "ok")

    def test_path_mismatch_is_rejected(self):
        preflight = {"bem": ok_result(), "bem2": ok_result(path0="0124")}
        with self.assertRaisesRegex(RuntimeError, "path_hand0"):
            real.check_preflight("piece", preflight)

    def test_per_hand_cost_mismatch_is_rejected(self):
        preflight = {"bem": ok_result(), "bem2": ok_result(cost1=21)}
        with self.assertRaisesRegex(RuntimeError, "cost_hand1"):
            real.check_preflight("piece", preflight)


class InputSnapshotTests(unittest.TestCase):
    def test_snapshot_bytes_and_extension(self):
        original = b"prefix" * (1 << 18) + b"tail"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in (".xml", ".mxl", ".mid", ".midi"):
                source = root / ("original" + suffix)
                snapshot = root / ("snapshot" + suffix)
                source.write_bytes(original)
                digest, size = real.snapshot_input(source, snapshot)
                source.write_bytes(b"modified")
                self.assertEqual(snapshot.suffix, source.suffix)
                self.assertEqual(snapshot.read_bytes(), original)
                self.assertEqual((digest, size),
                                 (hashlib.sha256(original).hexdigest(), len(original)))
                with self.assertRaises(FileExistsError):
                    real.snapshot_input(source, snapshot)

    def test_main_binds_hash_to_prepare_input_and_cleans_up(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "toy.mxl"
                source.write_bytes(b"original")
                out = root / "report.csv"
                prepared = []

                def prepare(exe, snapshot, data, mode, timeout):
                    prepared.append(snapshot)
                    self.assertNotEqual(snapshot, source)
                    self.assertEqual(snapshot.name, source.name)
                    source.write_bytes(b"modified")
                    self.assertEqual(snapshot.read_bytes(), b"original")
                    if fail:
                        raise RuntimeError("prepare failure")
                    return 1, 1

                with patch.object(real, "PIECES", [("toy", "toy.mxl", "staff")]), \
                     patch.object(real, "environment", return_value={}), \
                     patch.object(real, "build", return_value=(Path("mock"), "revision")), \
                     patch.object(real, "prepare", side_effect=prepare), \
                     patch.object(real, "sample", return_value=error_result()), \
                     patch.object(real, "summarize"), \
                     patch.object(sys, "argv", ["real.py", "--examples", str(root),
                                                "--output", str(out)]):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "prepare failure"):
                            real.main()
                        self.assertFalse(out.exists())
                    else:
                        real.main()
                        with out.open(newline="") as stream:
                            rows = list(csv.DictReader(stream))
                        self.assertEqual(len(rows), 2)
                        for row in rows:
                            self.assertEqual(row["input_file"], "toy.mxl")
                            self.assertEqual(row["input_bytes"], "8")
                            self.assertEqual(row["input_sha256"],
                                             hashlib.sha256(b"original").hexdigest())
                self.assertEqual(len(prepared), 1)
                self.assertFalse(prepared[0].exists())
                self.assertEqual(source.read_bytes(), b"modified")


class SampleDependencyTests(unittest.TestCase):
    def test_missing_psutil_fails_before_starting_solver(self):
        with patch.dict(sys.modules, {"psutil": None}), patch.object(real.sp, "Popen") as popen:
            with self.assertRaises(ModuleNotFoundError):
                real.sample(Path("mock"), Path("input.bin"), "bem", 1)
            popen.assert_not_called()

    def test_real_sample_uses_psutil_and_protocol(self):
        process = Mock()
        process.pid = 10
        process.stdout = io.StringIO("READY\nSOLVED\nok\t12\t10\t20\t0123\t432\n")
        process.stderr = io.StringIO("")
        process.stdin = io.StringIO()
        process.poll.return_value = 0
        process.returncode = 0
        info = Mock(side_effect=[SimpleNamespace(peak_wset=100),
                                 SimpleNamespace(peak_wset=150)])
        psutil = SimpleNamespace(Process=Mock(return_value=SimpleNamespace(memory_info=info)))
        with patch.dict(sys.modules, {"psutil": psutil}), \
             patch.object(real.sp, "Popen", return_value=process):
            result = real.sample(Path("mock"), Path("input.bin"), "bem", 1)
        self.assertEqual(result["us"], 12)
        self.assertEqual(result["path_hand0"], "0123")
        self.assertEqual(result["peak_wset_before_bytes"], 100)
        self.assertEqual(result["peak_wset_after_bytes"], 150)
        self.assertEqual(result["peak_wset_growth_bytes"], 50)
        self.assertEqual(info.call_count, 2)
        psutil.Process.assert_called_with(10)


class DeadlineTests(unittest.TestCase):
    def test_read_line_enforces_deadline(self):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            with self.assertRaises(TimeoutError):
                real.read_line(process.stdout, time.monotonic() + 0.2, "probe")
        finally:
            process.kill()
            process.wait(timeout=5)
            process.stdout.close()
            process.stderr.close()


if __name__ == "__main__":
    unittest.main()
