"""SO(3) distance for axis-angle pose parameters, in radians."""
import math


def quaternion(v):
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError("invalid rotation vector")
    angle = math.hypot(*v)
    if not math.isfinite(angle):
        raise ValueError("rotation norm overflow")
    if angle == 0:
        return (1., 0., 0., 0.)
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), *(s * (x / angle) for x in v))


def rotation_distance(a, b):
    """Shortest geodesic distance, invariant under quaternion sign."""
    q, r = quaternion(a), quaternion(b)
    minus = math.hypot(*(x-y for x,y in zip(q,r)))
    plus = math.hypot(*(x+y for x,y in zip(q,r)))
    return 4 * math.atan2(min(minus,plus), max(minus,plus))
