"""Research-only contact assignment; coordinates must share a calibrated frame."""
from math import isfinite
from functools import lru_cache


def assign(costs, abstain):
    """Minimize additive chord cost with unique fingers and optional abstention.

    Rows are distinct keys; columns are the ten fingers in fixed order.
    None excludes a candidate. Ties prefer lexicographically smaller assignments
    (abstention sorts after fingers). Costs are nonnegative integer units.
    With n keys and F=10 fingers: O(n F 2**F) transitions; cached
    path tuples require O(n**2 2**F) storage in the worst case.
    """
    if type(abstain) is not int or abstain < 0:
        raise ValueError("invalid abstention cost")
    if len(costs) > 88:
        raise ValueError("too many keys")
    rows = tuple(tuple(row) for row in costs)
    if any(len(row) != 10 or any(c is not None and
           (type(c) is not int or c < 0) for c in row) for row in rows):
        raise ValueError("invalid candidate costs")

    @lru_cache(None)
    def solve(i, used):
        if i == len(rows):
            return 0, ()
        cost, tail = solve(i + 1, used)
        best = (cost + abstain, (10,) + tail)
        for f, c in enumerate(rows[i]):
            if c is None or used & (1 << f):
                continue
            cost, tail = solve(i + 1, used | (1 << f))
            best = min(best, (cost + c, (f,) + tail))
        return best

    total, path = solve(0, 0)
    return total, tuple(None if f == 10 else f for f in path)


def contact_distance(point, bounds):
    """Euclidean distance to a rectangular key surface, in input units.

    Bounds: xmin, xmax, ymin, ymax, surface_z. No physical contact claim.
    """
    from math import hypot
    x, y, z = point
    a, b, c, d, h = bounds
    if not all(isfinite(v) for v in (x, y, z, a, b, c, d, h)):
        raise ValueError("nonfinite geometry")
    if not a < b or not c < d:
        raise ValueError("degenerate key")
    distance = hypot(max(a-x, 0, x-b), max(c-y, 0, y-d), z-h)
    if not isfinite(distance):
        raise ValueError("nonfinite distance")
    return distance
