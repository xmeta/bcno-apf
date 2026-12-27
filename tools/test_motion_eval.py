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


def test_gt_times_duplicate_normalized_rejected():
    import pandas as pd

    df = pd.DataFrame({"time": [1.0, 2.0], "Time": [3.0, 4.0]})
    try:
        me.gt_times_for(df)
    except ValueError:
        return
    raise AssertionError("expected ValueError for duplicate normalized name")


def test_gt_times_bad_value_rejected():
    import pandas as pd

    df = pd.DataFrame({"time_s": ["a", "b"]})
    try:
        me.gt_times_for(df)
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-numeric time")


def test_select_contact_frame_basic():
    ptimes = [0.0, 0.008333, 0.016667, 0.025, 0.033333]
    # review example: onset=.001, offset=.05, target=.026 -> nearest .025 (index 3), not .033333
    k = me.select_contact_frame(ptimes, 0.001, 0.05, 0.026)
    assert k == 3, k


def test_select_contact_frame_empty_interval():
    ptimes = [0.0, 0.008333, 0.016667]
    assert me.select_contact_frame(ptimes, 0.005, 0.006) is None


def test_select_contact_frame_tie_lower_index():
    ptimes = [0.0, 0.01, 0.02]
    # target exactly between 0.01 and 0.02? use target 0.015 -> equidistant? diff .005 both
    k = me.select_contact_frame(ptimes, 0.0, 0.03, 0.015)
    assert k in (1, 2)
    # tie goes lower index
    ptimes2 = [0.0, 0.01, 0.02]
    k2 = me.select_contact_frame(ptimes2, 0.0, 0.03, 0.015)
    # both .005 away -> lower index 1
    assert k2 == 1


def test_select_contact_frame_irregular():
    ptimes = [0.0, 0.005, 0.02, 0.021, 0.04]
    k = me.select_contact_frame(ptimes, 0.01, 0.03, 0.0205)
    assert k in (2, 3)  # nearest to 0.0205


def test_align_frames_max_cardinality():
    # pred=[.004,.006], gt=[0,.005], tol=.004 -> 2 matches possible
    pred = [0.004, 0.006]
    gt = [0.0, 0.005]
    mp, mg, pcov, gcov = me.align_frames(pred, gt, tol=0.004)
    assert len(mp) == 2, (len(mp), list(mp), list(mg))


def test_summarize_contact_empty():
    s = me.summarize_contact([])
    assert s["total"] == 0
    assert s["white_rate"] is None
    assert s["black_rate"] is None
    assert s["overall_rate"] is None


def test_summarize_contact_white_only():
    contact = [(1, True, False), (2, False, False)]
    s = me.summarize_contact(contact)
    assert s["white_count"] == 2
    assert s["black_count"] == 0
    assert s["black_rate"] is None
    assert s["white_rate"] == 50.0
    assert s["overall_rate"] == 50.0


def test_summarize_contact_mixed():
    contact = [(1, True, False), (2, False, False), (3, True, True), (4, False, True)]
    s = me.summarize_contact(contact)
    assert s["white_rate"] == 50.0
    assert s["black_rate"] == 50.0
    assert s["overall_rate"] == 50.0


def test_summarize_contact_all_fail():
    contact = [(1, False, False), (2, False, True)]
    s = me.summarize_contact(contact)
    assert s["white_rate"] == 0.0
    assert s["black_rate"] == 0.0
    assert s["overall_rate"] == 0.0


def test_summarize_contact_all_success():
    contact = [(1, True, False), (2, True, True)]
    s = me.summarize_contact(contact)
    assert s["white_rate"] == 100.0
    assert s["black_rate"] == 100.0
    assert s["overall_rate"] == 100.0


def test_summarize_contact_unbalanced():
    # 2 white (1 success) + 1 black (1 success) -> overall 2/3
    contact = [(1, True, False), (2, False, False), (3, True, True)]
    s = me.summarize_contact(contact)
    assert s["white_rate"] == 50.0
    assert s["black_rate"] == 100.0
    assert abs(s["overall_rate"] - (200.0 / 3.0)) < 1e-9


def test_summarize_contact_black_only():
    contact = [(1, True, True)]
    s = me.summarize_contact(contact)
    assert s["black_count"] == 1
    assert s["white_count"] == 0
    assert s["white_rate"] is None


def test_select_contact_frame_short_note_no_frame():
    ptimes = [0.0, 0.033333]
    assert me.select_contact_frame(ptimes, 0.001, 0.002) is None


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
    test_gt_times_duplicate_normalized_rejected()
    test_gt_times_bad_value_rejected()
    test_select_contact_frame_basic()
    test_select_contact_frame_empty_interval()
    test_select_contact_frame_tie_lower_index()
    test_select_contact_frame_irregular()
    test_select_contact_frame_short_note_no_frame()
    test_align_frames_max_cardinality()
    test_summarize_contact_empty()
    test_summarize_contact_white_only()
    test_summarize_contact_black_only()
    test_summarize_contact_mixed()
    test_summarize_contact_all_fail()
    test_summarize_contact_all_success()
    test_summarize_contact_unbalanced()
    print("TESTS: PASS")
