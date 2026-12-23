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


def aggregate_sensitivity(left, right, tolerances=(10000, 20000, 30000, 50000)):
    """Aggregate pitch groups; input rows are (MIDI pitch, integer microseconds).

    Ambiguous groups count pitch groups with multiple optimal assignments,
    not ambiguous individual notes. Changed pairs is symmetric difference.
    """
    from collections import defaultdict
    groups = [defaultdict(list), defaultdict(list)]
    for rows, group in zip((left, right), groups):
        for pitch, time in rows:
            if type(pitch) is not int or not 21 <= pitch <= 108:
                raise ValueError("invalid piano pitch")
            if type(time) is not int or time < 0:
                raise ValueError("invalid timestamp")
            group[pitch].append(time)
    tolerances = tuple(tolerances)
    totals = [dict(tolerance_us=t, matched=0, greedy_offset_us=0,
                   optimal_offset_us=0, changed_pairs=0, ambiguous_groups=0,
                   pitch_groups=0, left_notes=len(left), right_notes=len(right))
              for t in tolerances]
    for pitch in sorted(groups[0].keys() | groups[1].keys()):
        a, b = (sorted(group[pitch]) for group in groups)
        for total, row in zip(totals, sensitivity(a, b, tolerances)):
            for key in ("matched", "greedy_offset_us", "optimal_offset_us", "changed_pairs"):
                total[key] += row[key]
            total["ambiguous_groups"] += row["optimal_count"] > 1
            total["pitch_groups"] += 1
    return totals
