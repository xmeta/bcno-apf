import unittest

import numpy as np

from angles import angles
from westney import fill_short_gaps, read_tsv, smooth, speed, spread, thorax_deformation

THORAX_SHAPE = {
    "C7": (-0.07, 0.0, 0.50),
    "T10": (-0.10, 0.0, 0.20),
    "CLAV": (0.07, 0.0, 0.42),
    "STRN": (0.10, 0.0, 0.28),
}


def turn(axis, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def body(flexion=0, lean=0, axial=0, heading=0, elevation=40, plane=60, elbow=80):
    """Markers of one frame, placed directly from the wanted angles."""
    pelvis = turn("z", heading)
    thorax = pelvis @ turn("y", flexion) @ turn("x", lean) @ turn("z", axial)
    # The frame is built from the markers, so first find how it sits in the shape.
    up = np.add(THORAX_SHAPE["C7"], THORAX_SHAPE["CLAV"]) - np.add(
        THORAX_SHAPE["T10"], THORAX_SHAPE["STRN"]
    )
    tilt = np.degrees(np.arctan2(up[0], up[2]))
    shape = {name: turn("y", -tilt) @ np.array(point) for name, point in THORAX_SHAPE.items()}
    local = dict(shape)
    e, p, b = np.radians([elevation, plane, elbow])
    for letter, outward in (("L", 1), ("R", -1)):
        direction = np.array([np.sin(e) * np.sin(p), outward * np.sin(e) * np.cos(p), -np.cos(e)])
        side = np.array([np.cos(e) * np.sin(p), outward * np.cos(e) * np.cos(p), np.sin(e)])
        shoulder = shape["CLAV"] + 0.2 * np.array(
            [
                -np.cos(np.radians(15)) * np.sin(np.radians(20)),
                outward * np.cos(np.radians(15)) * np.cos(np.radians(20)),
                np.sin(np.radians(15)),
            ]
        )
        local[letter + "SHO"] = shoulder
        local[letter + "ELB"] = shoulder + 0.3 * direction
        local[letter + "WRI"] = local[letter + "ELB"] + 0.25 * (
            np.cos(b) * direction + np.sin(b) * side
        )
    markers = {name: (thorax @ point)[None] for name, point in local.items()}
    markers["LPSI"] = (pelvis @ [-0.1, 0.08, 0.0])[None]
    markers["RPSI"] = (pelvis @ [-0.1, -0.08, 0.0])[None]
    return markers


class AngleTests(unittest.TestCase):
    def check(self, markers, **expected):
        result = angles(markers)
        for name, value in expected.items():
            self.assertAlmostEqual(float(result[name][0]), value, places=6, msg=name)

    def test_recovers_known_angles_in_any_heading(self):
        for heading in (0, 35, -170):
            self.check(
                body(flexion=20, lean=-12, axial=8, heading=heading),
                trunk_flexion=20,
                trunk_lean_right=-12,
                trunk_turn_left=8,
                left_girdle_elevation=15,
                right_girdle_elevation=15,
                left_girdle_protraction=-20,
                right_girdle_protraction=-20,
                left_arm_elevation=40,
                right_arm_elevation=40,
                left_arm_plane=60,
                right_arm_plane=60,
                left_elbow_flexion=80,
                right_elbow_flexion=80,
            )

    def test_signs_follow_the_body(self):
        upright, forward = body(), body(flexion=10)
        self.assertGreater(forward["C7"][0, 0], upright["C7"][0, 0])
        rightward = body(lean=10)
        self.assertLess(rightward["C7"][0, 1], upright["C7"][0, 1])
        leftward = body(axial=10)
        self.assertGreater(leftward["CLAV"][0, 1], upright["CLAV"][0, 1])

    def test_ignores_position_and_unit(self):
        markers = body(flexion=5, lean=3, axial=-4)
        moved = {name: 1000 * track + [10.0, -400.0, 90.0] for name, track in markers.items()}
        for name, values in angles(markers).items():
            np.testing.assert_allclose(angles(moved)[name], values, atol=1e-9)

    def test_plane_is_undefined_near_both_poles(self):
        for elevation, undefined in (
            (0, True),
            (14, True),
            (16, False),
            (164, False),
            (166, True),
            (180, True),
        ):
            result = angles(body(elevation=elevation))
            for side in ("left", "right"):
                self.assertEqual(np.isnan(result[f"{side}_arm_plane"][0]), undefined, elevation)
                self.assertAlmostEqual(result[f"{side}_arm_elevation"][0], elevation, places=5)

    def test_missing_markers(self):
        markers = body()
        del markers["LWRI"]
        result = angles(markers)
        self.assertNotIn("left_elbow_flexion", result)
        self.assertIn("left_arm_elevation", result)
        markers["C7"] = markers["C7"] * np.nan
        self.assertTrue(np.isnan(angles(markers)["trunk_flexion"][0]))


class SummaryTests(unittest.TestCase):
    def test_crossing_the_branch_changes_nothing_but_the_mean(self):
        plain = 20 * np.sin(np.arange(500) / 40) + np.arange(500) / 100
        crossing = (plain + 178 + 180) % 360 - 180
        self.assertGreater(np.abs(np.diff(crossing)).max(), 300)
        expected, found = spread(plain), spread(crossing)
        for name in ("p5_from_mean", "p95_from_mean", "range_5_95"):
            self.assertAlmostEqual(found[name], expected[name], places=9)
        self.assertAlmostEqual((found["mean"] - expected["mean"] - 178) % 360, 0, places=9)
        np.testing.assert_allclose(speed(crossing, 100), speed(plain, 100), atol=1e-8)

    def test_two_frames_across_the_branch(self):
        np.testing.assert_allclose(speed(np.array([179.0, -179.0]), 100), [200, 200])
        self.assertAlmostEqual(abs(spread(np.array([179.0, -179.0]))["mean"]), 180)

    def test_matches_ordinary_statistics_away_from_the_branch(self):
        values = np.random.default_rng(1).normal(40, 15, 300)
        result = spread(values)
        self.assertAlmostEqual(result["mean"], values.mean())
        self.assertAlmostEqual(result["range_5_95"], np.subtract(*np.percentile(values, [95, 5])))
        np.testing.assert_allclose(speed(values, 100), np.abs(np.gradient(values)) * 100)

    def test_no_speed_is_made_up_across_a_gap(self):
        values = np.array([178.0, 179.0, np.nan, np.nan, -179.0, -178.0, -177.0])
        result = speed(values, 100)
        np.testing.assert_allclose(result[[0, 5, 6]], 100)
        self.assertTrue(np.isnan(result[1:5]).all())
        self.assertAlmostEqual(abs(spread(values)["mean"]), 180, delta=1)


class RecordingTests(unittest.TestCase):
    TEXT = (
        "NO_OF_FRAMES\t2\nNO_OF_MARKERS\t2\nFREQUENCY\t100\n"
        "MARKER_NAMES\tB\tA\n1\t2\t3\t4\t5\t6\n0\t0\t0\t7\t8\t9\n"
    )

    def test_reads_by_name_and_turns_axes(self):
        rate, markers = read_tsv(self.TEXT)
        self.assertEqual(rate, 100)
        np.testing.assert_array_equal(markers["A"], [[-5, 4, 6], [-8, 7, 9]])
        np.testing.assert_array_equal(markers["B"][0], [-2, 1, 3])
        self.assertTrue(np.isnan(markers["B"][1]).all())

    def test_rejects_a_cut_file(self):
        with self.assertRaises(ValueError):
            read_tsv(self.TEXT.replace("NO_OF_FRAMES\t2", "NO_OF_FRAMES\t3"))

    def test_fills_only_short_inner_gaps(self):
        track = np.arange(12.0)[:, None] * [1, 2, 3]
        broken = track.copy()
        broken[[0, 3, 4, 7, 8, 9]] = np.nan
        filled = fill_short_gaps(broken, 2)
        np.testing.assert_allclose(filled[1:7], track[1:7])
        self.assertTrue(np.isnan(filled[[0, 7, 8, 9]]).all())

    def test_smoothing_keeps_slow_motion_and_gaps(self):
        time = np.arange(400) / 100
        track = np.sin(2 * np.pi * 0.5 * time)[:, None] * np.ones(3)
        track[200:240] = np.nan
        result = smooth(track, 100)
        self.assertTrue(np.isnan(result[200:240]).all())
        np.testing.assert_allclose(result[30:170], track[30:170], atol=0.01)

    def test_rigid_thorax_has_no_deformation(self):
        frames = [body(flexion=f, lean=f / 2, axial=-f) for f in np.linspace(-20, 20, 15)]
        markers = {name: 1000 * np.concatenate([f[name] for f in frames]) for name in frames[0]}
        result = thorax_deformation(markers)
        self.assertLess(result["marker_residual_rms_mm"], 1e-6)
        self.assertLess(result["worst_three_marker_rms_deg"], 1e-3)


if __name__ == "__main__":
    unittest.main()
