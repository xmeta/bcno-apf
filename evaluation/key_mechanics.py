"""Idealized key mechanics in SI units; not a calibrated piano model."""
import math

GRAM_FORCE_N = 0.00980665


def _nonnegative(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected finite nonnegative scalar")
    return value


def touchweight_components(down_g, up_g):
    """Return (balance, friction) in N from nonnegative gram-force readings."""
    down, up = _nonnegative(down_g), _nonnegative(up_g)
    if up > down:
        raise ValueError("upweight exceeds downweight")
    return ((down / 2 + up / 2) * GRAM_FORCE_N,
            (down - up) / 2 * GRAM_FORCE_N)


def reflected_mass(inertia_kg_m2, lever_m):
    """Ideal rigid lever, perpendicular force, fixed pivot; return kg."""
    inertia, lever = _nonnegative(inertia_kg_m2), _nonnegative(lever_m)
    if lever == 0:
        raise ValueError("zero lever arm")
    mass = inertia / lever / lever
    if not math.isfinite(mass):
        raise ValueError("reflected mass overflow")
    return mass
