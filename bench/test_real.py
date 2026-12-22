"""Tests for the real-piece benchmark harness checks."""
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
