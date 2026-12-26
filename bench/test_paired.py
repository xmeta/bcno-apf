"""ASCII-only protocol and paired evidence publication regressions."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import paired


DRIVER = b"abstract-driver\n"
DRIVER_SHA = hashlib.sha256(DRIVER).hexdigest()


class ProtocolTests(unittest.TestCase):
    def call(self, code, timeout=3.0, peak=None):
        real_popen = subprocess.Popen
        processes = []
        def launch(*args, **kwargs):
            p = real_popen(*args, **kwargs)
            processes.append(p)
            return p
        def read_peak(pid):
            return 1234 if peak is None else peak(pid)
        with patch.object(paired.sp, "Popen", side_effect=launch):
            try:
                return paired.protocol([sys.executable, "-u", "-c", code], 2,
                                       timeout, read_peak)
            finally:
                self.assertEqual(len(processes), 1)
                p = processes[0]
                self.assertIsNotNone(p.poll(), "driver leaked after return/failure")
                self.assertTrue(p.stdin.closed)
                self.assertTrue(p.stdout.closed)

    def test_success_preserves_path_bytes_and_peak(self):
        code = "import sys; print('11 7', flush=True); sys.stdin.readline(); print('[1, 3]')"
        us, peak, cost, raw = self.call(code)
        self.assertEqual((us, peak, cost), (11, 1234, 7))
        self.assertIn(raw, [b"[1, 3]\n", b"[1, 3]\r\n"])

    def test_silent_header_timeout_kills_child(self):
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.call("import time; time.sleep(10)", timeout=0.3)
        self.assertLess(time.monotonic() - start, 8.0)

    def test_late_exit_shares_deadline_and_kills_child(self):
        calls = []
        code = ("import time,sys; print('1 2',flush=True); "
                "sys.stdin.readline(); print('[1, 3]',flush=True); time.sleep(10)")
        def sample(pid):
            calls.append(pid)
            return 12
        with self.assertRaises(subprocess.TimeoutExpired):
            self.call(code, timeout=1.5, peak=sample)
        self.assertEqual(len(calls), 1)

    def test_bad_protocol_and_nonzero_exit(self):
        tail = "import sys; print('1 2',flush=True); sys.stdin.readline(); "
        for code in [
            "print('bad header')",
            "print('-1 4')",
            tail + "print('[1, 3]'); sys.exit(7)",
            tail + "print('[1]')",
            tail + "print('[1, 5]')",
            tail + "print('[True, 1]')",
            tail + "print('not a path')",
        ]:
            with self.subTest(code=code), self.assertRaises(RuntimeError):
                self.call(code)

    def test_peak_exception_kills_waiting_child(self):
        code = "import sys; print('1 2',flush=True); sys.stdin.readline()"
        def fail(pid):
            raise ValueError("unavailable peak")
        with self.assertRaisesRegex(ValueError, "unavailable peak"):
            self.call(code, peak=fail)

    def test_invalid_timeout_does_not_start_process(self):
        with patch.object(paired.sp, "Popen") as popen:
            for value in (0, -1, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    paired.protocol(["unused"], 0, value, lambda pid: 1)
            popen.assert_not_called()


class EvidenceTests(unittest.TestCase):
    def test_success_exact_order_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            path.write_bytes(b"old complete evidence")
            calls = []
            def sampler(exe, model, kind, n, timeout):
                calls.append((exe, model, kind, n, timeout))
                return 1, 2, 3, b"opaque path"
            paired.write_results([("a", "left"), ("b", "right")], path, 3, sampler, driver_sha256=DRIVER_SHA)
            with path.open(newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], paired.FIELDS)
            self.assertEqual(len(rows), 241)
            expected = []
            for model in ("bem", "classic"):
                for kind in range(6):
                    for n in (1000, 10000):
                        for trial in range(5):
                            roles = (("a", "base"), ("b", "candidate"))
                            for sha, role in (roles if trial % 2 == 0 else roles[::-1]):
                                expected.append([sha, model, str(kind), str(n), str(trial),
                                                 "1", "2", "3", hashlib.sha256(b"opaque path").hexdigest(),
                                                 role, DRIVER_SHA])
            self.assertEqual(rows[1:], expected)
            self.assertEqual(len(calls), 240)
            self.assertTrue(all(call[-1] == 3 for call in calls))
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_equal_revision_roles_and_v1_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = [("same", "left"), ("same", "right")]
            def sampler(exe, model, kind, n, timeout):
                return (1 if exe == "left" else 2), 3, 4, b"opaque"
            rows = {}
            for fmt in ("v1", "v2"):
                path = root / fmt
                paired.write_results(builds, path, 3, sampler,
                                     driver_sha256=DRIVER_SHA, csv_format=fmt)
                with path.open(newline="") as file:
                    rows[fmt] = list(csv.reader(file))
            self.assertEqual(rows["v1"], [r[:9] for r in rows["v2"]])
            self.assertEqual(rows["v1"][0], paired.FIELDS_V1)
            self.assertEqual(rows["v2"][0], paired.FIELDS)
            self.assertTrue(all(r[-1] == DRIVER_SHA for r in rows["v2"][1:]))
            self.assertEqual([r[-2] for r in rows["v2"][1:5]],
                             ["base", "candidate", "candidate", "base"])
            for row in rows["v2"][1:]:
                self.assertEqual(row[5], "1" if row[-2] == "base" else "2")

    def test_driver_bytes_match_previous_text_writer(self):
        # Non-musical text; exercise LF/CRLF translation without a build.
        source = "source\n"
        driver = "driver Ω\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for newline in ("\n", "\r\n"):
                with self.subTest(newline=newline), patch.object(paired.os, "linesep", newline):
                    old = root / "old.txt"
                    old.write_text(source + driver, encoding="utf8", newline=newline)
                    suffix = paired.native_text_bytes(driver)
                    new = root / "new.txt"
                    new.write_bytes(paired.native_text_bytes(source) + suffix)
                    self.assertEqual(old.read_bytes(), new.read_bytes())
                    self.assertTrue(new.read_bytes().endswith(suffix))
                    self.assertEqual(hashlib.sha256(suffix).hexdigest(),
                                     hashlib.sha256(new.read_bytes()[-len(suffix):]).hexdigest())

    def test_fail_before_publish_preserves_previous_file(self):
        for reason in ("mismatch_cost", "mismatch_path", "timeout", "replace_failure"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "results.csv"
                before = b"previous-complete-evidence\n"
                output.write_bytes(before)
                calls = []
                def sampler(exe, *args):
                    calls.append(exe)
                    if len(calls) == 2:
                        if reason == "mismatch_cost":
                            return 1, 2, 4, b"path"
                        if reason == "mismatch_path":
                            return 1, 2, 3, b"other path"
                        if reason == "timeout":
                            raise TimeoutError("mock")
                    return 1, 2, 3, b"path"
                if reason == "replace_failure":
                    with patch.object(paired.os, "replace", side_effect=OSError("locked")):
                        with self.assertRaises(OSError):
                            paired.write_results([("a", 1), ("b", 2)], output, 1, sampler, driver_sha256=DRIVER_SHA)
                else:
                    with self.assertRaises((RuntimeError, TimeoutError)):
                        paired.write_results([("a", 1), ("b", 2)], output, 1, sampler, driver_sha256=DRIVER_SHA)
                self.assertEqual(output.read_bytes(), before)
                self.assertEqual(list(Path(tmp).iterdir()), [output])

    def test_failed_new_report_and_invalid_build_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.csv"
            with self.assertRaises(ValueError):
                paired.write_results([("a", 1)], path, 1, driver_sha256=DRIVER_SHA)
            def fail(*args):
                raise RuntimeError("driver")
            with self.assertRaises(RuntimeError):
                paired.write_results([("a", 1), ("b", 2)], path, 1, fail, driver_sha256=DRIVER_SHA)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_revision_build_inputs_and_commit_env(self):
        sha = "b" * 40
        tracked = {
            "Cargo.toml": b"manifest",
            "Cargo.lock": b"lock",
            "build.rs": b"build metadata",
            "rust-toolchain.toml": b"toolchain",
            ".cargo/config.toml": b"config",
            "src/main.rs": b"fn main() { }",
            "src/module.rs": b"source",
            "README.md": b"not a build input",
        }
        requested = []
        def git(args, **kwargs):
            if args[1] == "ls-tree":
                return "\n".join(tracked) + "\n"
            rev, name = args[-1].split(":", 1)
            self.assertEqual(rev, sha)
            requested.append(name)
            return tracked[name]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "build"
            with patch.object(paired.sp, "check_output", side_effect=git), \
                 patch.object(paired.sp, "run") as cargo:
                exe = paired.build(root, sha, b"fn main() {}")
            self.assertEqual(set(requested), set(tracked) - {"README.md"})
            self.assertEqual((root / "build.rs").read_bytes(), tracked["build.rs"])
            self.assertEqual((root / ".cargo/config.toml").read_bytes(), tracked[".cargo/config.toml"])
            self.assertEqual((root / "src/main.rs").read_text(), "fn cli() { }fn main() {}")
            self.assertEqual(exe, root / "target/release/bcno-apf.exe")
            self.assertEqual(cargo.call_args.kwargs["env"]["BCNO_GIT_COMMIT"], sha)
            self.assertEqual(cargo.call_args.kwargs["cwd"], root)
            self.assertTrue(cargo.call_args.kwargs["check"])
            self.assertIn("--offline", cargo.call_args.args[0])

    def test_equal_revision_distinct_builds_and_single_driver_snapshot(self):
        built = []
        def build(root, sha, driver):
            built.append((root, sha, driver))
            return root / "exe"
        with patch.object(sys, "argv", ["paired.py", "HEAD", "HEAD"]), \
             patch.object(paired.sp, "check_output", return_value="a" * 40 + "\n"), \
             patch.object(paired.Path, "read_text", return_value="one fixed driver") as read, \
             patch.object(paired, "build", side_effect=build), \
             patch.object(paired, "write_results") as write:
            paired.main()
        self.assertEqual(len(built), 2)
        self.assertNotEqual(built[0][0], built[1][0])
        self.assertEqual(built[0][1:], built[1][1:])
        read.assert_called_once()
        self.assertEqual(write.call_args.args[0][0][0], write.call_args.args[0][1][0])
        self.assertEqual(built[0][2], b"one fixed driver")
        self.assertEqual(write.call_args.kwargs["driver_sha256"],
                         hashlib.sha256(built[0][2]).hexdigest())
        self.assertEqual(write.call_args.kwargs["csv_format"], "v2")


if __name__ == "__main__":
    unittest.main()
