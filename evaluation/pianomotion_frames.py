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
