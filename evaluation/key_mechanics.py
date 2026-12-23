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
