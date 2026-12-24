"""Trunk, shoulder-girdle and arm angles from surface marker positions.

The same function is meant for recorded markers and for virtual markers on a
simulated body, so that neither side needs the other's joint definitions.

Axes are x forward, y to the player's left, z up. Positions share one length
unit, and all angles are in degrees. Missing markers are NaN and give NaN angles.
The plane of arm elevation is also NaN while the arm points almost straight down or up.
"""

import numpy as np

THORAX = ("C7", "T10", "CLAV", "STRN")
PELVIS = ("LPSI", "RPSI")
SIDES = {"left": "L", "right": "R"}
POLE_MARGIN = 15.0  # degrees; nearer to straight down or up, the plane is noise


def _unit(vector):
    with np.errstate(invalid="ignore", divide="ignore"):
        return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _into(frame, vector):
    """Components of vector along the axes stored in the columns of frame."""
    return np.einsum("...ij,...i->...j", frame, vector)


def thorax_frame(markers):
    """Axes of the thorax in the columns of a (frames, 3, 3) array."""
    c7, t10, notch, sternum = (markers[name] for name in THORAX)
    up = _unit((c7 + notch) / 2 - (t10 + sternum) / 2)
    left = _unit(np.cross(up, (notch + sternum) / 2 - (c7 + t10) / 2))
    return np.stack([np.cross(left, up), left, up], axis=-1)


def heading_frame(markers):
    """A frame with z vertical that faces where the rear pelvis line faces."""
    left = markers["LPSI"] - markers["RPSI"]
    left = _unit(left * [1, 1, 0])
    up = np.broadcast_to([0.0, 0.0, 1.0], left.shape)
    return np.stack([np.cross(left, up), left, up], axis=-1)


def trunk_angles(rotation):
    """Split rotation into flexion, then side lean, then axial turn."""
    return {
        "trunk_flexion": np.degrees(np.arctan2(rotation[..., 0, 2], rotation[..., 2, 2])),
        "trunk_lean_right": np.degrees(-np.arcsin(np.clip(rotation[..., 1, 2], -1, 1))),
        "trunk_turn_left": np.degrees(np.arctan2(rotation[..., 1, 0], rotation[..., 1, 1])),
    }


def angles(markers):
    """Every angle that the given markers allow, as name -> (frames,) array.

    markers maps a name to a (frames, 3) array. The arm angles of a side are
    left out when its elbow or wrist marker is not in the set.
    """
    thorax = thorax_frame(markers)
    heading = heading_frame(markers)
    result = trunk_angles(np.einsum("...ji,...jk->...ik", heading, thorax))
    for side, letter in SIDES.items():
        outward = 1 if side == "left" else -1
        shoulder = markers[letter + "SHO"]
        girdle = _unit(_into(thorax, shoulder - markers["CLAV"]))
        result[f"{side}_girdle_elevation"] = np.degrees(np.arcsin(np.clip(girdle[..., 2], -1, 1)))
        result[f"{side}_girdle_protraction"] = np.degrees(
            np.arctan2(girdle[..., 0], outward * girdle[..., 1])
        )
        if letter + "ELB" not in markers:
            continue
        upper = _unit(markers[letter + "ELB"] - shoulder)
        local = _into(thorax, upper)
        elevation = np.degrees(np.arccos(np.clip(-local[..., 2], -1, 1)))
        plane = np.degrees(np.arctan2(local[..., 0], outward * local[..., 1]))
        result[f"{side}_arm_elevation"] = elevation
        near_pole = np.minimum(elevation, 180 - elevation) < POLE_MARGIN
        result[f"{side}_arm_plane"] = np.where(near_pole, np.nan, plane)
        if letter + "WRI" not in markers:
            continue
        forearm = _unit(markers[letter + "WRI"] - markers[letter + "ELB"])
        result[f"{side}_elbow_flexion"] = np.degrees(
            np.arccos(np.clip((upper * forearm).sum(-1), -1, 1))
        )
    return result
