"""Exercise speed.py's comparison contract with opaque ASCII output only."""
import hashlib
import io
import json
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
        with patch.object(speed, "cpu_ms", side_effect=lambda c: measure("cpu", c)), \
             patch.object(speed, "peak_kib", side_effect=lambda c: measure("mem", c)):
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
            with patch.object(speed, "cpu_ms", side_effect=lambda c: measure("cpu", c)), \
                 patch.object(speed, "peak_kib", side_effect=lambda c: measure("mem", c)):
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
        def change(command):
            command[1].write_bytes(b"changed input")
            command[2].write_bytes(b"opaque output")
            return 1
        with patch.object(speed, "cpu_ms", side_effect=change):
            with self.assertRaisesRegex(ValueError, "benchmark input changed"):
                speed.compare(self.binaries, self.source, [], 1, self.root)
        self.assertEqual(self.source.read_bytes(), b"changed input")

    def test_report_v3_and_memory_runs(self):
        for binary in self.binaries:
            binary.write_bytes(b"not an executable")
        dest = self.root/"report.json"
        def measure(command):
            command[2].write_bytes(b"opaque output")
            return 1
        argv = ["speed.py", *map(str, self.binaries), str(dest),
                "--runs", "2", "--memory-runs", "3"]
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
        self.assertEqual(len(obj["rows"]), 2)
        self.assertTrue(all(len(r["baseline"]["cpu_samples_ms"]) == 2 and
                            len(r["candidate"]["sampled_peak_samples_kib"]) == 3
                            for r in obj["rows"]))


if __name__ == "__main__":
    unittest.main()
