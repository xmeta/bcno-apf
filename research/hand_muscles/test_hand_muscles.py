import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

import pianokpm
from cycles import envelope, fundamental, measure, strokes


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

    def test_take_and_summary_from_made_up_recordings(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with zipfile.ZipFile(folder / "emg_data.zip", "w") as emg, zipfile.ZipFile(folder / "keystroke_data.zip", "w") as keys:
                for pianist in (1, 2):
                    for number in range(1, 21):
                        depth = np.zeros((2600, 88))
                        depth[:, 52 - 21] = pressed(2600, np.arange(200, 2300, 300), descent=60 - 2 * number)
                        depth[:, 48 - 21] = pressed(2600, np.arange(350, 2300, 300), descent=60 - 2 * number)
                        muscle = rng.normal(0, 1e-4, (2600, 6)) - 0.8
                        muscle[:, 3] += number / 100 * np.cos(2 * np.pi * (np.arange(2600) - 230) / 300)
                        emg.writestr(f"emg_data/t7_p{pianist}_{number}.pkl", pickle.dumps(muscle))
                        keys.writestr(f"keystroke_data/t7_p{pianist}_{number}.pkl", pickle.dumps(depth * 2 - 1))
            found = [pianokpm.take((folder, 7, p, n)) for p in (1, 2) for n in range(1, 21)]
        report = pianokpm.summarise({(p, n): r for p, n, r, _ in found}, {1: np.ones(6), 2: np.ones(6)})
        json.dumps(report, allow_nan=False)
        trill = report["trill_3_5"]
        muscle = trill["styles"]["dynamics"]["muscles"]["2DI"]
        self.assertEqual(muscle["swing"]["pianists"], 2)
        self.assertAlmostEqual(muscle["swing"]["median"], 0.21, places=2)
        self.assertAlmostEqual(muscle["peak_share_of_cycle"], 0.1, places=2)
        self.assertGreater(trill["with_key_speed"]["2DI"]["swing"]["median"], 0.99)
        self.assertNotIn("legato", trill["styles"])


if __name__ == "__main__":
    unittest.main()
