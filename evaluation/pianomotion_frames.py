"""Frame indexing primitives for overlapping motion segments."""

def uncovered_ranges(start, end, covered):
    """Return uncovered half-open intervals; covered must be sorted/disjoint."""
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("invalid frame interval")
    cursor = start
    result = []
    previous = 0
    for lo, hi in covered:
        if type(lo) is not int or type(hi) is not int or not previous <= lo < hi:
            raise ValueError("invalid covered intervals")
        previous = hi
        if hi <= cursor or lo >= end:
            continue
        if lo > cursor:
            result.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < end:
        result.append((cursor, end))
    return result


def validated_interval(start, end, total, left_count, right_count):
    """Validate half-open interval, allowing a clipped recording tail only."""
    if any(type(x) is not int for x in (start, end, total, left_count, right_count)):
        raise ValueError("noninteger frame metadata")
    if not 0 <= start < total or end <= start:
        raise ValueError("invalid frame bounds")
    actual_end = min(end, total)
    if left_count != actual_end - start or right_count != left_count:
        raise ValueError("frame count mismatch")
    return start, actual_end
