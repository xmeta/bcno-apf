import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

import pianokpm
from cycles import BINS, envelope, fundamental, measure, smoothing_delay, strokes


def pressed(length, times, descent=40, hold=60):
    """Key depth with straight descents that pass half depth at the given times (ms)."""
    time, depth = np.arange(length), np.zeros(length)
    for t in times:
        shape = np.interp(time, [t - descent / 2, t + descent / 2, t + hold, t + hold + 40], [0, 1, 1, 0])
        depth = np.maximum(depth, shape)
    return depth


class StrokeTests(unittest.TestCase):
    def test_time_and_speed(self):
        found = strokes(pressed(600, [100, 400.5]), 3)
        np.testing.assert_allclose([s.time for s in found], [100, 400.5], atol=1e-9)
        np.testing.assert_allclose([s.speed for s in found], 25, atol=1e-9)

    def test_bounce_is_not_a_second_stroke(self):
        depth = pressed(600, [100], hold=200)
        depth[180:200] = 0.4
        self.assertEqual(len(strokes(depth, 3)), 1)
        depth[180:200] = 0.2
        self.assertEqual(len(strokes(depth, 3)), 2)

    def test_descent_that_pauses_or_wavers_keeps_its_speed(self):
        for pause in ([0.6] * 5, [0.62, 0.6, 0.58, 0.61, 0.63]):
            depth = np.concatenate([np.zeros(10), np.linspace(0, 0.6, 13), pause, np.linspace(0.65, 1, 8), np.ones(20), np.zeros(10)])
            found = strokes(depth, 3)
            self.assertEqual(len(found), 1)
            self.assertAlmostEqual(found[0].speed, 500 / (30 - 15), delta=0.5)
        # Released before three quarters, then struck fully: two strokes, only the second has a speed.
        two = strokes(np.concatenate([[0, 0.3, 0.6, 0.3, 0.1], np.linspace(0.2, 1, 9)]), 3)
        self.assertEqual([np.isfinite(s.speed) for s in two], [False, True])

    def test_key_down_at_the_start_and_shallow_press(self):
        self.assertEqual(strokes(np.ones(50), 3), [])
        shallow = strokes(pressed(300, [100]) * 0.6, 3)
        self.assertEqual(len(shallow), 1)
        self.assertTrue(np.isnan(shallow[0].speed))


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.first, self.second = np.arange(200, 2300, 300), np.arange(350, 2300, 300)
        self.depths = {3: pressed(2600, self.first), 5: pressed(2600, self.second)}

    def test_finds_which_finger_a_muscle_follows(self):
        time = np.arange(2600)
        one = 0.4 + 0.1 * np.cos(2 * np.pi * (time - 200) / 300)
        other = 0.2 + 0.05 * np.cos(2 * np.pi * (time - 350 - 30) / 300)
        found = measure(np.column_stack([one, other]), self.depths, (3, 5))
        self.assertEqual(found["cycles"], 6)
        self.assertAlmostEqual(found["period"], 300)
        np.testing.assert_allclose(found["stroke_shares"], [0, 0.5])
        wave = fundamental(found["activity"])
        np.testing.assert_allclose(abs(wave), [0.1, 0.05], rtol=1e-3)
        np.testing.assert_allclose(np.angle(wave) / (2 * np.pi) % 1, [0, 0.6], atol=1e-3)

    def test_wrong_order_breaks_the_run(self):
        depths = dict(self.depths)
        depths[5] = pressed(2600, np.delete(self.second, 3))
        self.assertEqual(measure(np.zeros((2600, 1)), depths, (3, 5))["cycles"], 5)
        self.assertIsNone(measure(np.zeros((2600, 1)), {3: self.depths[3], 5: np.zeros(2600)}, (3, 5)))

    def test_simultaneous_strokes_and_bad_input(self):
        same = {3: self.depths[3], 5: self.depths[3]}
        self.assertIsNone(measure(np.zeros((2600, 1)), same, (3, 5)))
        with self.assertRaisesRegex(ValueError, "same length"):
            measure(np.zeros((2500, 1)), self.depths, (3, 5))
        with self.assertRaisesRegex(ValueError, "each finger"):
            measure(np.zeros((2600, 1)), {3: self.depths[3]}, (3, 5))
        with self.assertRaisesRegex(ValueError, "finite"):
            measure(np.full((2600, 1), np.nan), self.depths, (3, 5))

    def test_smoothing_delay_depends_on_the_period(self):
        for period in (1300, 330, 120):
            time = np.arange(20 * period)
            wave = np.cos(2 * np.pi * time / period)
            tail = envelope(wave)[10 * period:]
            angle = np.angle(np.mean(tail * np.exp(2j * np.pi * time[10 * period:] / period)))
            self.assertAlmostEqual(angle / (2 * np.pi) * period, smoothing_delay(period), delta=0.2)
        self.assertGreater(smoothing_delay(120), smoothing_delay(1300) + 1)

    def test_envelope_delays_slow_signals_and_keeps_their_level(self):
        time = np.arange(6000)
        wave = 0.5 + 0.1 * np.cos(2 * np.pi * 2 * time / 1000)
        out = envelope(np.column_stack([wave, np.full(6000, 0.3)]))
        late = np.argmax(out[3000:3500, 0]) - np.argmax(wave[3000:3500])
        self.assertAlmostEqual(late % 500, 43, delta=2)
        np.testing.assert_allclose(out[:, 1], 0.3)


class ReadingTests(unittest.TestCase):
    def test_pickle_that_runs_code_is_refused(self):
        class Bad:
            def __reduce__(self):
                return os.getcwd, ()
        with self.assertRaises(pickle.UnpicklingError):
            pianokpm.ArraysOnly(io.BytesIO(pickle.dumps(Bad()))).load()

    def test_unexpected_contents_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name, value in {"list": [1.0], "shape": np.zeros((5, 3)), "integers": np.zeros((5, 6), int),
                                    "objects": np.full((5, 6), None), "gap": np.full((5, 6), np.nan),
                                    "good": np.zeros((5, 6))}.items():
                    archive.writestr(name, pickle.dumps(value))
            with zipfile.ZipFile(path) as archive:
                for name in ("list", "shape", "integers", "objects", "gap"):
                    with self.subTest(name), self.assertRaises((ValueError, pickle.UnpicklingError)):
                        pianokpm.read(archive, name, 6)
                self.assertEqual(pianokpm.read(archive, "good", 6).shape, (5, 6))
                with mock.patch.object(pianokpm, "LARGEST", 10), self.assertRaisesRegex(ValueError, "larger"):
                    pianokpm.read(archive, "good", 6)

    def test_rank_correlation_with_ties(self):
        self.assertTrue(np.isnan(pianokpm.rank_correlation([1, 1, 1], [1, 1, 1])))
        self.assertTrue(np.isnan(pianokpm.rank_correlation([1, 2, 3], [4, 4, 4])))
        a, b = np.array([1, 1, 2, 3, 3, 4]), np.array([2, 5, 5, 1, 7, 7])
        ranks = np.array([1.5, 1.5, 3, 4.5, 4.5, 6]), np.array([2, 3.5, 3.5, 1, 5.5, 5.5])
        expected = np.corrcoef(*ranks)[0, 1]
        for order in np.random.default_rng(0).permuted(np.tile(np.arange(6), (20, 1)), axis=1):
            self.assertAlmostEqual(pianokpm.rank_correlation(a[order], b[order]), expected)

    def test_flat_muscle_and_absent_rhythm_have_no_peak_time(self):
        time = np.arange(BINS) / BINS
        activity = np.zeros((BINS, 6))
        activity[:, 1] = 0.3 * np.cos(4 * np.pi * time)        # twice per cycle only
        activity[:, 2] = 0.3 * np.cos(2 * np.pi * (time - 0.25))
        row = {"activity": activity, "period": 300.0, "cycles": 5, "stroke_shares": np.array([0, 0.5]), "speed": 20.0}
        takes = {(p, n): {"trill_3_5": dict(row, speed=20.0 + n)} for p in range(1, 5) for n in range(1, 21)}
        ranges = {p: np.array([0, 1, 1, 1, 1, 1.0]) for p in range(1, 5)}
        report = pianokpm.summarise(takes, ranges)["trill_3_5"]
        json.dumps(report, allow_nan=False)
        muscles = report["styles"]["dynamics"]["muscles"]
        self.assertEqual(muscles["ADM"]["swing"], {"median": None, "quartiles": [None, None], "pianists": 0})
        for name in ("ADM", "APB", "2DI"):
            self.assertEqual(muscles[name]["pianists_with_clear_swing"], 0)
            self.assertIsNone(muscles[name]["peak_share_of_cycle"])
            self.assertIsNone(muscles[name]["agreement"])
            self.assertIsNone(report["with_key_speed"][name]["swing_ratio"]["median"])
        self.assertEqual(muscles["1DI"]["peak_share_of_cycle"], 0.25)
        self.assertEqual(report["with_key_speed"]["1DI"]["swing_ratio"]["median"], 1)

    def test_ratio_needs_a_clear_soft_swing(self):
        wave = np.cos(2 * np.pi * np.arange(BINS) / BINS)
        for soft, expected in ((0.0, None), (1e-17, None), (0.02, None), (0.1, 3.0)):
            takes = {(1, n): {"trill_3_5": {
                "activity": np.outer(0.5 + (soft if n <= 10 else 0.3) * wave, np.ones(6)), "period": 300.0, "cycles": 5,
                "stroke_shares": np.array([0, 0.5]), "speed": 20.0 + n}} for n in range(1, 21)}
            report = pianokpm.summarise(takes, {1: np.ones(6)})
            with self.subTest(soft):
                self.assertEqual(report["trill_3_5"]["with_key_speed"]["1DI"]["swing_ratio"]["median"], expected)

    def test_cancelling_peak_times_have_no_common_time(self):
        time = np.arange(BINS) / BINS
        for shifts, expected in (((0, 0.5, 0, 0.5), None), ((0, 0.25, 0.5, 0.75), None), ((0.2, 0.2, 0.3, 0.3), 0.25)):
            takes = {(p, n): {"trill_3_5": {
                "activity": np.outer(np.cos(2 * np.pi * (time - shift)), np.ones(6)), "period": 300.0, "cycles": 5,
                "stroke_shares": np.array([0, 0.5]), "speed": 20.0}} for p, shift in enumerate(shifts, 1) for n in range(1, 21)}
            report = pianokpm.summarise(takes, {p: np.ones(6) for p in range(1, 5)})
            muscle = report["trill_3_5"]["styles"]["dynamics"]["muscles"]["1DI"]
            with self.subTest(shifts):
                self.assertEqual(muscle["peak_share_of_cycle"], expected)
                self.assertEqual(muscle["pianists_with_clear_swing"], 4)

    def test_take_and_summary_from_made_up_recordings(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with zipfile.ZipFile(folder / "emg_data.zip", "w") as emg, zipfile.ZipFile(folder / "keystroke_data.zip", "w") as keys:
                for pianist in (1, 2, 3, 4):
                    for number in range(1, 21):
                        depth = np.zeros((2600, 88))
                        depth[:, 52 - 21] = pressed(2600, np.arange(200, 2300, 300), descent=60 - 2 * number)
                        depth[:, 48 - 21] = pressed(2600, np.arange(350, 2300, 300), descent=60 - 2 * number)
                        muscle = rng.normal(0, 1e-4, (2600, 6)) - 0.8
                        muscle[:, 3] += number / 100 * np.cos(2 * np.pi * (np.arange(2600) - 230) / 300)
                        emg.writestr(f"emg_data/t7_p{pianist}_{number}.pkl", pickle.dumps(muscle))
                        keys.writestr(f"keystroke_data/t7_p{pianist}_{number}.pkl", pickle.dumps(depth * 2 - 1))
            found = [pianokpm.take((folder, 7, p, n)) for p in range(1, 5) for n in range(1, 21)]
        report = pianokpm.summarise({(p, n): r for p, n, r, _ in found}, {p: np.ones(6) for p in range(1, 5)})
        json.dumps(report, allow_nan=False)
        trill = report["trill_3_5"]
        muscle = trill["styles"]["dynamics"]["muscles"]["2DI"]
        self.assertEqual(muscle["swing"]["pianists"], 4)
        self.assertAlmostEqual(muscle["swing"]["median"], 0.21, places=2)
        self.assertAlmostEqual(muscle["peak_share_of_cycle"], 0.1, places=2)
        self.assertGreater(trill["with_key_speed"]["2DI"]["swing"]["median"], 0.99)
        self.assertNotIn("legato", trill["styles"])


if __name__ == "__main__":
    unittest.main()
