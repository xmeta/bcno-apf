#!/usr/bin/env python3
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motion_eval as me  # noqa: E402
import numpy as np


def test_white_key_spacing_equal():
    # Adjacent white keys (C4=60, D4=62) must be 23.58 mm apart.
    x_c = me.key_center_x_white(60, (-13.61923, 878.7629))
    x_d = me.key_center_x_white(62, (-13.61923, 878.7629))
    assert abs(abs(x_d - x_c) - 23.58) < 1e-6, (x_d - x_c)


def test_align_detects_time_shift():
    # Same length, but gt times shifted -> low coverage.
    pred_times = np.arange(0, 10) / 120.0
    gt_times = (np.arange(0, 10) + 10.7) / 120.0  # non-integer shift, never aligns
    mp, mg, pcov, gcov = me.align_frames(pred_times, gt_times)
    assert pcov < 0.9 and gcov < 0.9
    assert len(mp) == 0 or len(mp) < 5


def test_align_accepts_matching():
    t = np.arange(0, 10) / 120.0
    mp, mg, pcov, gcov = me.align_frames(t, t)
    assert pcov == 1.0 and gcov == 1.0
    assert len(mp) == 10


def test_validate_time_series_rejects_nonmonotonic():
    try:
        me.validate_time_series([0.0, 0.1, 0.05])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_validate_time_series_rejects_nonfinite():
    try:
        me.validate_time_series([0.0, float("nan")])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_require_columns():
    import pandas as pd

    df = pd.DataFrame({"a": [1], "b": [2]})
    try:
        me.require_columns(df, ["a", "c"], "x")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_half_width_black_white():
    assert me.half_width(61) == 6.0  # black
    assert me.half_width(60) == 11.25  # white


def test_gt_times_prefers_time_over_frame():
    import pandas as pd

    df = pd.DataFrame({"frame": [0, 1, 2], "time_s": [10.0, 10.1, 10.2]})
    t = me.gt_times_for(df)
    assert list(t) == [10.0, 10.1, 10.2]


def test_gt_times_uses_frame_when_no_time():
    import pandas as pd

    df = pd.DataFrame({"frame": [0, 120, 240]})
    t = me.gt_times_for(df)
    assert list(t) == [0.0, 1.0, 2.0]


def test_gt_times_fallback_arange():
    import pandas as pd

    df = pd.DataFrame({"x": [1, 2, 3]})
    t = me.gt_times_for(df)
    assert list(t) == [0.0, 1 / 120.0, 2 / 120.0]


if __name__ == "__main__":
    test_white_key_spacing_equal()
    test_align_detects_time_shift()
    test_align_accepts_matching()
    test_validate_time_series_rejects_nonmonotonic()
    test_validate_time_series_rejects_nonfinite()
    test_require_columns()
    test_half_width_black_white()
    test_gt_times_prefers_time_over_frame()
    test_gt_times_uses_frame_when_no_time()
    test_gt_times_fallback_arange()
    print("TESTS: PASS")
