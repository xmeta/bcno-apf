"""Idealized key mechanics in SI units; not a calibrated piano model."""
import math

GRAM_FORCE_N = 0.00980665


def _nonnegative(value):
    if type(value) not in (int, float):
        raise ValueError("expected finite nonnegative scalar")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("scalar outside float range") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("expected finite nonnegative scalar")
    return value


def touchweight_components(down_g, up_g):
    """Return (balance, friction) in N assuming symmetric quasi-static friction."""
    down, up = _nonnegative(down_g), _nonnegative(up_g)
    if up > down:
        raise ValueError("upweight exceeds downweight")
    balance = (down / 2 + up / 2) * GRAM_FORCE_N
    friction = (down - up) / 2 * GRAM_FORCE_N
    if (down > 0 and balance == 0) or (down > up and friction == 0):
        raise ValueError("touchweight underflow")
    return balance, friction


def reflected_mass(inertia_kg_m2, lever_m):
    """Ideal rigid lever, perpendicular force, fixed pivot; return kg."""
    inertia, lever = _nonnegative(inertia_kg_m2), _nonnegative(lever_m)
    if lever == 0:
        raise ValueError("zero lever arm")
    if inertia == 0:
        return 0.0
    # Separate binary exponents to avoid intermediate overflow/underflow.
    im, ie = math.frexp(inertia)
    lm, le = math.frexp(lever)
    try:
        mass = math.ldexp(im / (lm * lm), ie - 2 * le)
    except OverflowError as exc:
        raise ValueError("reflected mass overflow") from exc
    if not math.isfinite(mass):
        raise ValueError("reflected mass overflow")
    if mass == 0:
        raise ValueError("reflected mass underflow")
    return mass


def downstroke_work(balance_n, friction_n, travel_m, mass_kg, speed_m_s):
    """Ideal monotonic stroke from rest, constant resistance, no damping.

    Return (resistance work, final kinetic energy) in joules.
    Not total metabolic effort or a force-time prediction.
    """
    b, f, d, m, v = map(_nonnegative,
                        (balance_n, friction_n, travel_m, mass_kg, speed_m_s))
    if d == 0 and v != 0:
        raise ValueError("nonzero final speed with zero travel")
    resistance = b * d + f * d
    kinetic = (m / 2 * v) * v
    if not all(map(math.isfinite, (resistance, kinetic))):
        raise ValueError("work overflow")
    if (d > 0 and (b > 0 or f > 0) and resistance == 0
            or m > 0 and v > 0 and kinetic == 0):
        raise ValueError("work underflow")
    return resistance, kinetic


def ideal_return_time(travel_m, mass_kg, return_n):
    """Seconds for constant positive net return force from rest.

    Positive mass and force required. Not a repetition-rate prediction.
    """
    d, m, f = map(_nonnegative, (travel_m, mass_kg, return_n))
    if m == 0 or f == 0:
        raise ValueError("positive mass and return force required")
    if d == 0:
        return 0.0
    dm, de = math.frexp(d)
    mm, me = math.frexp(m)
    fm, fe = math.frexp(f)
    exponent = de + me - fe + 1
    half, odd = divmod(exponent, 2)
    try:
        result = math.ldexp(math.sqrt(dm * mm / fm * (2 if odd else 1)), half)
    except OverflowError as exc:
        raise ValueError("return time overflow") from exc
    if result == 0 or not math.isfinite(result):
        raise ValueError("return time outside float range")
    return result
