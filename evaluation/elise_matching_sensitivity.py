"""Synthetic/research sensitivity on sorted integer microseconds, one pitch."""
from elise_matching import optimal_match


def greedy_match(left, right, tolerance):
    i = j = 0
    pairs = []
    while i < len(left) and j < len(right):
        if abs(left[i] - right[j]) < tolerance:
            pairs.append((i, j))
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return pairs


def sensitivity(left, right, tolerances=(10000, 20000, 30000, 50000)):
    rows = []
    for tolerance in tolerances:
        optimal, count = optimal_match(left, right, tolerance, audit=True)
        greedy = greedy_match(left, right, tolerance)
        def offset(pairs):
            return sum(abs(left[i]-right[j]) for i,j in pairs)
        if len(greedy) != len(optimal) or offset(greedy) < offset(optimal):
            raise AssertionError("matching objective inconsistency")
        rows.append(dict(tolerance_us=tolerance, matched=len(optimal),
                         greedy_offset_us=offset(greedy), optimal_offset_us=offset(optimal),
                         changed_pairs=len(set(greedy)^set(optimal)),
                         optimal_count=count))
    return rows
