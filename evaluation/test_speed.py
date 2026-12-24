"""Exercise speed.py's comparison contract with opaque ASCII output only."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import speed


class SpeedComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/"input.txt"
        self.source.write_bytes(b"opaque input")
        self.binaries = [self.root/"baseline", self.root/"candidate"]

    def test_every_repetition_and_sample_order(self):
        order, count = [], {}
        def measure(phase, command):
            binary, source, output, *extra = command
            self.assertEqual(source.read_bytes(), b"opaque input")
            self.assertEqual(extra, ["--strict"])
            i = self.binaries.index(binary)
            order.append((phase, i))
            count[phase, i] = count.get((phase, i), 0) + 1
            output.write_bytes(b"opaque output")
            return count[phase, i] + 100*i
        with patch.object(speed, "cpu_ms", side_effect=lambda c, timeout: measure("cpu", c)), \
             patch.object(speed, "peak_kib", side_effect=lambda c, timeout: measure("mem", c)):
            rows = speed.compare(self.binaries, self.source, ["--strict"], 20,
                                 self.root, memory_runs=3)
        expected = [(phase, i) for phase, n in (("cpu", 20), ("mem", 3))
                    for k in range(n) for i in ((0, 1) if k % 2 else (1, 0))]
        self.assertEqual(order, expected)
        for i, row in enumerate(rows):
            self.assertEqual(row["cpu_ms"], 10.5 + 100*i)
            self.assertEqual(row["cpu_p95_ms"], 19 + 100*i)
            self.assertEqual(row["cpu_samples_ms"], [n + 100*i for n in range(1, 21)])
            self.assertEqual(row["sampled_peak_kib"], 3 + 100*i)
            self.assertEqual(row["sampled_peak_samples_kib"], [n + 100*i for n in range(1, 4)])
            self.assertEqual(row["input_sha256"], hashlib.sha256(b"opaque input").hexdigest())
            self.assertEqual(row["output_sha256"], hashlib.sha256(b"opaque output").hexdigest())
        self.assertFalse((self.root/"0.xml").exists())
        self.assertFalse((self.root/"1.xml").exists())

    def test_reject_changed_output_in_cpu_or_memory_pairs(self):
        def exercise(phase, defect, trial):
            root = self.root/(phase + defect)
            root.mkdir()
            calls = {}
            def measure(current, command):
                binary, _, output, *_ = command
                i = self.binaries.index(binary)
                calls[current, i] = calls.get((current, i), 0) + 1
                change = current == phase and calls[current, i] == trial
                if defect == "one":
                    change = change and i == 1
                output.write_bytes(b"changed" if change else b"same")
                return 1
            with patch.object(speed, "cpu_ms", side_effect=lambda c, timeout: measure("cpu", c)), \
                 patch.object(speed, "peak_kib", side_effect=lambda c, timeout: measure("mem", c)):
                with self.assertRaisesRegex(ValueError, "outputs differ"):
                    speed.compare(self.binaries, self.source, [], 2, root, memory_runs=2)
        exercise("cpu", "one", 1)
        exercise("cpu", "both", 2)
        exercise("mem", "one", 1)
        exercise("mem", "both", 2)

    def test_stale_missing_and_changed_input_rejected(self):
        stale = self.root/"0.xml"
        stale.write_bytes(b"leave alone")
        with patch.object(speed, "cpu_ms") as measure:
            with self.assertRaisesRegex(ValueError, "stale benchmark output"):
                speed.compare(self.binaries, self.source, [], 1, self.root)
            measure.assert_not_called()
        self.assertEqual(stale.read_bytes(), b"leave alone")
        stale.unlink()
        with patch.object(speed, "cpu_ms", return_value=1):
            with self.assertRaises(FileNotFoundError):
                speed.compare(self.binaries, self.source, [], 1, self.root)
        def change(command, timeout):
            command[1].write_bytes(b"changed input")
            command[2].write_bytes(b"opaque output")
            return 1
        with patch.object(speed, "cpu_ms", side_effect=change):
            with self.assertRaisesRegex(ValueError, "benchmark input changed"):
                speed.compare(self.binaries, self.source, [], 1, self.root)
        self.assertEqual(self.source.read_bytes(), b"changed input")

    def test_direct_child_timeout_reaps_without_a_sample(self):
        command = [str(Path(sys.executable).resolve()), "-c", "import time; time.sleep(5)"]
        real_popen = subprocess.Popen
        for method in (speed.cpu_ms, speed.peak_kib):
            children = []
            def tracked(*args, **kwargs):
                child = real_popen(*args, **kwargs)
                children.append(child)
                return child
            with self.subTest(method=method.__name__), patch.object(speed.subprocess, "Popen", side_effect=tracked):
                with self.assertRaises(subprocess.TimeoutExpired):
                    method(command, .05)
            self.assertEqual(len(children), 1)
            child = children[0]
            self.assertIsNotNone(child.returncode)
            with self.assertRaises(ChildProcessError):
                os.waitpid(child.pid, os.WNOHANG)

    def test_successful_real_measurements_and_nonzero_failure(self):
        command = [str(Path(sys.executable).resolve()), "-c", "import time; time.sleep(.3)"]
        self.assertGreaterEqual(speed.cpu_ms(command, 5), 0)
        self.assertGreater(speed.peak_kib(command, 5), 0)
        failure = command[:2] + ["raise SystemExit(7)"]
        for method in (speed.cpu_ms, speed.peak_kib):
            with self.assertRaises(subprocess.CalledProcessError) as err:
                method(failure, 5)
            self.assertEqual(err.exception.returncode, 7)
        for timeout in (0, -1, float("nan"), float("inf")):
            for method in (speed.cpu_ms, speed.peak_kib):
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    method(command, timeout)

    def test_timed_out_comparison_never_publishes(self):
        for binary in self.binaries:
            binary.write_bytes(b"opaque binary")
        dest = self.root/"report.json"
        argv = ["speed.py", *map(str, self.binaries), str(dest),
                "--runs", "2", "--memory-runs", "3", "--timeout", ".1"]
        # The main entry path, but no scores, real binary or real data.
        with patch("sys.argv", argv), patch.object(speed, "chords", return_value=[]), \
             patch.object(speed, "line", return_value=[]), \
             patch.object(speed, "score", return_value=b"opaque input"), \
             patch.object(speed, "cpu_ms", side_effect=subprocess.TimeoutExpired("opaque", .1)), \
             patch.object(speed, "peak_kib") as mem:
            with self.assertRaises(subprocess.TimeoutExpired):
                speed.main()
            mem.assert_not_called()
        self.assertFalse(dest.exists())

    def test_report_v3_and_memory_runs(self):
        for binary in self.binaries:
            binary.write_bytes(b"not an executable")
        dest = self.root/"report.json"
        def measure(command, timeout):
            command[2].write_bytes(b"opaque output")
            return 1
        argv = ["speed.py", *map(str, self.binaries), str(dest),
                "--runs", "2", "--memory-runs", "3", "--timeout", "11"]
        # Never create notation, execute a binary, or measure real CPU/RSS.
        with patch("sys.argv", argv), patch.object(speed, "chords", return_value=[]), \
             patch.object(speed, "line", return_value=[]), \
             patch.object(speed, "score", return_value=b"opaque input"), \
             patch.object(speed, "cpu_ms", side_effect=measure) as cpu, \
             patch.object(speed, "peak_kib", side_effect=measure) as mem, \
             patch.object(speed, "cpu_model", return_value="mock CPU"), redirect_stdout(io.StringIO()):
            speed.main()
        obj = json.loads(dest.read_text())
        self.assertEqual((obj["protocol"], obj["runs"], obj["memory_runs"], obj["outputs_identical"]),
                         ("bcno-speed-v3", 2, 3, True))
        self.assertEqual((cpu.call_count, mem.call_count), (8, 12))
        self.assertEqual(obj["trial_timeout_seconds"], 11)
        self.assertTrue(all(c.args[1] == 11 for c in cpu.call_args_list + mem.call_args_list))
        self.assertEqual(len(obj["rows"]), 2)
        self.assertTrue(all(len(r["baseline"]["cpu_samples_ms"]) == 2 and
                            len(r["candidate"]["sampled_peak_samples_kib"]) == 3
                            for r in obj["rows"]))


if __name__ == "__main__":
    unittest.main()
