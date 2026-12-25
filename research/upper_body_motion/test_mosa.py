import tempfile
import unittest
from pathlib import Path

import numpy as np

import mosa_checks
from angles import THORAX, angles
from mosa import combine, find_takes
from mosa_markers import (
    LINKED,
    LINKS,
    MARKERS,
    RATE,
    ROSTER,
    TAKE_NAME,
    lost_frames,
    prepare,
    read_motion,
    without_padding,
)
from test_upper_body_motion import body


def playing(frames=400):
    """Recorded markers in mm of a player whose every joint moves widely."""
    time = np.arange(frames) / RATE

    def swing(middle, size, hertz):
        return middle + size * np.sin(2 * np.pi * hertz * time)

    moves = {
        "flexion": swing(10, 25, 0.4),
        "lean": swing(0, 20, 0.7),
        "axial": swing(0, 15, 0.9),
        "elevation": swing(60, 40, 0.8),
        "plane": swing(50, 45, 1.1),
        "elbow": swing(75, 65, 1.3),
    }
    single = [body(**{name: values[i] for name, values in moves.items()}) for i in range(frames)]
    markers = {name: 1000 * np.concatenate([one[name] for one in single]) for name in single[0]}
    for letter in "LR":
        # The two wrist markers sit across the forearm, which rolls as well.
        wrist = markers.pop(letter + "WRI")
        along = wrist - markers[letter + "ELB"]
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        one = np.cross(along, [0.0, 1.0, 0.0])
        one /= np.linalg.norm(one, axis=1, keepdims=True)
        roll = np.radians(swing(0, 80, 1.7))[:, None]
        across = 38 * (np.cos(roll) * one + np.sin(roll) * np.cross(along, one))
        markers[letter + "WRA"], markers[letter + "WRB"] = wrist + across, wrist - across
    return {name: markers[name] for name in MARKERS}


class ReadingTests(unittest.TestCase):
    def test_reads_by_name_and_turns_axes(self):
        names = ["RKNE", *reversed(MARKERS)]
        header = ",".join(f"{name}_{axis}" for name in names for axis in "XYZ")
        first = np.arange(1, 3 * len(names) + 1)
        second = first.copy()
        at = 3 * names.index("C7")
        second[at : at + 3] = 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "take.csv")
            rows = [",".join(map(str, row)) for row in (first, second)]
            path.write_text("\n".join([header, *rows]) + "\n")
            markers = read_motion(path)
        x, y, z = first[at : at + 3]
        np.testing.assert_array_equal(markers["C7"][0], [y, -x, z])
        self.assertTrue(np.isnan(markers["C7"][1]).all())
        self.assertFalse(np.isnan(markers["T10"]).any())

    def test_takes_only_raw_piano_motion(self):
        self.assertTrue(TAKE_NAME.fullmatch("ba1_yp01_t1_motion.csv"))
        self.assertFalse(TAKE_NAME.fullmatch("ba1_yp01_t1_motion_norm.csv"))
        self.assertFalse(TAKE_NAME.fullmatch("ba1_yv01_t1_motion.csv"))

    def test_wants_exactly_the_roster(self):
        self.assertEqual(len(ROSTER), 272)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for take in ROSTER:
                (folder / f"{take}_motion.csv").touch()
            (folder / "ba1_yp01_t1_motion_norm.csv").touch()
            self.assertEqual(list(find_takes(folder)), sorted(ROSTER))
            (folder / "copy").mkdir()
            (folder / "copy" / "ba1_yp01_t1_motion.csv").touch()
            with self.assertRaisesRegex(ValueError, "twice"):
                find_takes(folder)
            (folder / "copy" / "ba1_yp01_t1_motion.csv").rename(folder / "ba1_yp09_t1_motion.csv")
            (folder / "tc1_yp08_t3_motion.csv").unlink()
            with self.assertRaisesRegex(ValueError, "tc1_yp08_t3.*ba1_yp09_t1"):
                find_takes(folder)


class RepairTests(unittest.TestCase):
    def lost(self, markers):
        return {name for name, lost in lost_frames(markers).items() if lost.any()}

    def test_drops_only_the_repeated_end(self):
        still = {
            name: np.concatenate([track[:50], track[49:50].repeat(30, 0), track[50:], track[-1:]])
            for name, track in playing().items()
        }
        self.assertEqual(len(without_padding(still)["C7"]), 430)

    def test_wide_joint_motion_is_kept(self):
        markers = playing()
        moved = angles(prepare("ba1_yp01_t1", markers))
        self.assertGreater(np.ptp(moved["left_elbow_flexion"]), 120)
        self.assertGreater(np.ptp(moved["left_arm_elevation"]), 70)
        self.assertEqual(self.lost(markers), set())
        for track in prepare("ba1_yp01_t1", markers).values():
            self.assertFalse(np.isnan(track).any())

    def test_girdle_motion_is_kept(self):
        markers = playing()
        lift = 25 * np.sin(np.arange(400) / 20)[:, None] * [0.5, 0, 1]
        for name in ("LSHO", "LELB", "LWRA", "LWRB"):
            markers[name] = markers[name] + lift
        self.assertEqual(self.lost(markers), set())

    def test_finds_one_lost_marker_and_no_other(self):
        for name in LINKED:
            markers = playing()
            markers[name][200:210] = [900, 900, 900]
            lost = lost_frames(markers)
            for other in LINKED:
                expected = np.arange(200, 210) if other == name else []
                np.testing.assert_array_equal(np.flatnonzero(lost[other]), expected)

    def test_blanks_a_margin_around_the_loss(self):
        markers = playing()
        markers["C7"][200:210] = [900, 900, 900]
        ready = prepare("ba1_yp01_t1", markers)
        blank = np.flatnonzero(np.isnan(ready["C7"][:, 0]))
        np.testing.assert_array_equal(blank, np.arange(170, 240))
        self.assertFalse(np.isnan(ready["T10"]).any())

    def test_finds_markers_lost_together(self):
        for names in (("C7", "STRN"), ("C7", "STRN", "LWRA"), ("RSHO", "LWRB"), ("LELB", "RELB")):
            markers = playing()
            for i, name in enumerate(names):
                markers[name][200:210] = [900 + 300 * i, 900, -900 * i]
            self.assertEqual(self.lost(markers), set(names))

    def test_markers_displaced_together_never_pass(self):
        # Both wrist markers keep their distance here, so the elbow is dropped
        # too; what matters is that no wrong distance is left.
        for names in (("LWRA", "LWRB"), ("C7", "T10"), ("LSHO", "LELB")):
            markers = playing()
            for name in names:
                markers[name][200:210] += [500, 500, 0]
            lost = lost_frames(markers)
            for a, b in LINKS:
                length = np.linalg.norm(markers[a] - markers[b], axis=1)
                wrong = np.abs(length - np.median(length)) > 60
                self.assertFalse((wrong & ~lost[a] & ~lost[b]).any(), (names, a, b))
            self.assertTrue(lost[names[0]][200:210].all() or lost["LELB"][200:210].all())

    def test_short_takes_keep_their_length(self):
        for frames in (9, 30, 61):
            markers = playing(frames)
            markers["C7"][2] = [900, 900, 900]
            for name, track in prepare("ba1_yp01_t1", markers).items():
                self.assertEqual(len(track), frames, name)
                self.assertEqual(np.isnan(track[:, 0]).sum(), min(33, frames) * (name == "C7"))

    def test_puts_exchanged_names_back(self):
        markers = playing()
        wrong = {**markers, "T10": markers["CLAV"], "CLAV": markers["T10"]}
        result = prepare("mo1_yp03_t2", wrong)
        for name in THORAX:
            np.testing.assert_array_equal(result[name], markers[name])

    def test_distance_errors_show_an_exchange(self):
        markers = playing()
        wrong = {**markers, "T10": markers["CLAV"], "CLAV": markers["T10"]}
        shapes = {
            take: mosa_checks.shape(take, wrong if take == "mo1_yp03_t2" else markers)
            for take in ("mo1_yp03_t1", "mo1_yp03_t2", "mo1_yp03_t3")
        }
        errors = mosa_checks.distance_errors(shapes)
        self.assertGreater(errors["mo1_yp03_t2"][0], 60)
        self.assertLess(errors["mo1_yp03_t2"][1], 1e-6)


class CombineTests(unittest.TestCase):
    def test_each_piece_and_pianist_counts_once(self):
        result = combine({"x_a_1": 1.0, "x_a_2": 3.0, "y_a_1": 6.0, "x_b_1": 10.0})
        self.assertEqual(result["pianists"], {"min": 4.0, "median": 7.0, "max": 10.0})
        self.assertAlmostEqual(result["between_pianists_sd"], 18**0.5)
        self.assertAlmostEqual(result["between_takes_of_a_piece_sd"], 2**0.5)
        self.assertEqual(result["piece_medians"], {"x": 6.0, "y": 6.0})
        self.assertEqual(result["median_when_one_is_left_out"]["pianist"], [4.0, 10.0])
        self.assertEqual(result["median_when_one_is_left_out"]["piece"], [6.0, 6.0])

    def test_circular_means_do_not_cancel(self):
        values = {"x_a_1": 170.0, "x_b_1": -178.0, "x_c_1": -175.0}
        result = combine(values, circular=True)
        for name, value in (("min", 170), ("median", -178), ("max", -175)):
            self.assertAlmostEqual(result["pianists"][name], value)
        self.assertAlmostEqual(result["between_pianists_sd"], np.std([-10, 2, 5], ddof=1))

    def test_circular_equals_linear_away_from_the_branch(self):
        values = {f"{q}_{p}_{t}": 3.0 * len(p) + t for q in "xy" for p in ("a", "bb") for t in (1, 2)}
        plain, circular = combine(values), combine(values, circular=True)
        for name in ("min", "median", "max"):
            self.assertAlmostEqual(plain["pianists"][name], circular["pianists"][name])

    def test_counts_what_is_not_finite(self):
        result = combine({"x_a_1": 1.0, "x_a_2": np.nan, "x_b_1": 3.0, "x_b_2": np.inf})
        self.assertEqual(result["takes_not_finite"], 2)
        self.assertEqual(result["pianists"]["median"], 2.0)
        with self.assertRaisesRegex(ValueError, "no finite value"):
            combine({"x_a_1": 1.0, "x_b_1": np.nan})


if __name__ == "__main__":
    unittest.main()
