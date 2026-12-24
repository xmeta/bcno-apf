"""Regression: resolving rustc must retain the proxy's invoked name."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_native_replay import compiler_command


class CompilerCommandTests(unittest.TestCase):
    def test_proxy_symlink_name_is_preserved(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "rustup"
            target.touch()
            proxy = root / "rustc"
            try:
                proxy.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("symbolic links unavailable")
            with patch("run_native_replay.shutil.which", return_value=str(proxy)):
                result = compiler_command("rustc")
            self.assertEqual(result, os.path.abspath(proxy))
            self.assertNotEqual(result, str(target.resolve()))

    def test_relative_compiler_is_absolute_without_name_change(self):
        with patch("run_native_replay.shutil.which", return_value=os.path.join("tools", "rustc")):
            self.assertEqual(compiler_command("rustc"), os.path.abspath(os.path.join("tools", "rustc")))

    def test_missing_compiler_is_rejected(self):
        with patch("run_native_replay.shutil.which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "Rust compiler not found"):
                compiler_command("rustc")


if __name__ == "__main__":
    unittest.main()
