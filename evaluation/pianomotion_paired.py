"""Paired motion summaries on common valid observations."""
import math
from fractions import Fraction


def paired_motion_summary(left, right):
    """Pairs of nonnegative speeds; None denotes missing observations.

    Return count and medians on identical support, or None if no pairs.
    Invalid observed values are rejected even if the other side is missing.
    """
    if len(left) != len(right):
        raise ValueError("length mismatch")
    lvalues, rvalues = [], []
    for l, r in zip(left, right):
        for value in (l, r):
            if value is not None:
                if type(value) not in (float, int):
                    raise ValueError("invalid speed")
                try:
                    valid = math.isfinite(value) and value >= 0
                except OverflowError:
                    valid = False
                if not valid:
                    raise ValueError("invalid speed")
        if l is not None and r is not None:
            lvalues.append(float(l))
            rvalues.append(float(r))
    if not lvalues:
        return None
    def midpoint_median(values):
        values = sorted(values)
        n = len(values)
        if n % 2:
            return values[n // 2]
        a, b = values[n // 2 - 1:n // 2 + 1]
        return float((Fraction(a) + Fraction(b)) / 2)
    return (len(lvalues), midpoint_median(lvalues), midpoint_median(rvalues),
            midpoint_median([l-r for l, r in zip(lvalues, rvalues)]))
