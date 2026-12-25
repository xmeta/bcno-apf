import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosa import MARKERS, NEIGHBOURS, TAKE_NAME, combine, prepare, read_motion, without_padding

SPOTS = {
    "C7": (-70, 0, 500),
    "T10": (-100, 0, 270),
    "CLAV": (70, 0, 420),
    "STRN": (100, 0, 230),
    "LSHO": (0, 180, 460),
    "RSHO": (0, -180, 460),
    "LELB": (80, 250, 180),
    "RELB": (80, -250, 180),
    "LWRA": (320, 200, 200),
    "LWRB": (320, 270, 200),
    "RWRA": (320, -200, 200),
    "RWRB": (320, -270, 200),
    "LPSI": (-120, 45, 0),
    "RPSI": (-120, -45, 0),
}


def take(frames=400):
    """A body that sways as one piece."""
    sway = 40 * np.sin(np.arange(frames) / 30)[:, None] * [1, 0.5, 0]
    return {name: np.array(SPOTS[name], float) + sway for name in MARKERS}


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


class RepairTests(unittest.TestCase):
    def test_drops_only_the_repeated_end(self):
        markers = take()
        still = {
            name: np.concatenate([track[:50], track[50:51].repeat(30, 0), track[50:], track[-1:]])
            for name, track in markers.items()
        }
        self.assertEqual(len(without_padding(still)["C7"]), 430)

    def test_a_sound_take_is_unchanged(self):
        markers = take()
        result = prepare("ba1_yp01_t1", markers)
        for name in ("C7", "LELB", "RPSI"):
            np.testing.assert_array_equal(result[name], markers[name])
        np.testing.assert_allclose(
            result["LWRI"][0], np.mean([SPOTS["LWRA"], SPOTS["LWRB"]], axis=0)
        )

    def test_blanks_the_lost_marker_and_no_other(self):
        for name in NEIGHBOURS:
            markers = take()
            markers[name][200:210] = [900, 900, 900]
            result = prepare("ba1_yp01_t1", markers)
            shown = name[:-1] + "I" if "WR" in name else name
            for other, track in result.items():
                blank = np.flatnonzero(np.isnan(track[:, 0]))
                expected = np.arange(170, 240) if other == shown else []
                np.testing.assert_array_equal(blank, expected, err_msg=f"{name} {other}")

    def test_puts_exchanged_names_back(self):
        markers = take()
        wrong = {**markers, "T10": markers["CLAV"], "CLAV": markers["T10"]}
        result = prepare("mo1_yp03_t2", wrong)
        np.testing.assert_array_equal(result["T10"], markers["T10"])
        np.testing.assert_array_equal(result["CLAV"], markers["CLAV"])


class CombineTests(unittest.TestCase):
    def test_each_piece_and_pianist_counts_once(self):
        rows = [
            ("a", "x", 1.0),
            ("a", "x", 3.0),
            ("a", "y", 6.0),
            ("b", "x", 10.0),
        ]
        takes = [{"pianist": p, "piece": q, "v": v} for p, q, v in rows]
        result = combine(takes, lambda take: take["v"])
        self.assertEqual(result["pianists"], {"min": 4.0, "median": 7.0, "max": 10.0})
        self.assertAlmostEqual(result["between_pianists_sd"], 18**0.5)
        self.assertAlmostEqual(result["between_takes_of_a_piece_sd"], 2**0.5)
        self.assertEqual(result["piece_medians"], {"x": 6.0, "y": 6.0})


if __name__ == "__main__":
    unittest.main()
