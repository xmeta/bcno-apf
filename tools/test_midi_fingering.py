#!/usr/bin/env python3
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import midi_fingering as mf  # noqa: E402


def test_validate_rejects_duplicate():
    rows = [
        {"onset": 0.0, "offset": 1.0, "hand": "L", "finger": 1},
        {"onset": 0.0, "offset": 1.0, "hand": "L", "finger": 1},
    ]
    try:
        mf.validate_fingering(rows)
    except ValueError:
        return
    raise AssertionError("expected ValueError for duplicate finger")


def test_validate_rejects_overlap():
    rows = [
        {"onset": 0.0, "offset": 1.0, "hand": "L", "finger": 1},
        {"onset": 0.5, "offset": 0.8, "hand": "L", "finger": 1},
    ]
    try:
        mf.validate_fingering(rows)
    except ValueError:
        return
    raise AssertionError("expected ValueError for overlapping interval")


def test_validate_accepts_unique():
    rows = [
        {"onset": 0.0, "offset": 1.0, "hand": "L", "finger": 1},
        {"onset": 0.0, "offset": 1.0, "hand": "L", "finger": 2},
    ]
    mf.validate_fingering(rows)


def test_validate_rejects_nonpositive():
    for rows in (
        [{"onset": 0.0, "offset": 0.0, "hand": "L", "finger": 1}],
        [{"onset": 1.0, "offset": 0.5, "hand": "L", "finger": 1}],
    ):
        try:
            mf.validate_fingering(rows)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for non-positive interval")


def test_validate_rejects_nonfinite():
    rows = [{"onset": 0.0, "offset": float("inf"), "hand": "L", "finger": 1}]
    try:
        mf.validate_fingering(rows)
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-finite interval")


if __name__ == "__main__":
    test_validate_rejects_duplicate()
    test_validate_rejects_overlap()
    test_validate_accepts_unique()
    test_validate_rejects_nonpositive()
    test_validate_rejects_nonfinite()
    print("TESTS: PASS")
