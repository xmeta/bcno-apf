"""Read the piano recordings of MOSA and remove the known faults of their markers."""

import itertools
import re

import numpy as np
from scipy.ndimage import binary_dilation

from westney import USED

RATE = 120.0
TAKE_NAME = re.compile(r"([a-z]{2}\d)_(yp\d\d)_(t\d)_motion\.csv")
PIANISTS = tuple(f"yp0{number}" for number in range(1, 9))
RECORDED_TAKES = {
    **dict.fromkeys(("ba1", "ba2", "be1", "br1", "ch1", "ch2", "de1", "mo1", "mo4", "tc1"), 3),
    **dict.fromkeys(("br2", "de2", "mo2", "mo3"), 1),
}
ROSTER = {
    f"{piece}_{pianist}_t{number}"
    for piece, count in RECORDED_TAKES.items()
    for pianist in PIANISTS
    for number in range(1, count + 1)
}
# In these takes the names T10 and CLAV are exchanged: all distances among the
# four thorax markers match the pianist's other takes once they are put back.
EXCHANGED = {"mo1_yp03_t2", "mo1_yp05_t1", "mo4_yp04_t1"}
# T10 lies at a wrong place all through this take, which leaves no usable thorax.
EXCLUDED = {"de1_yp01_t1"}
THORAX_PAIRS = tuple(itertools.combinations(("C7", "T10", "CLAV", "STRN"), 2))
# Joints turn about these markers, so that no posture changes a limb distance
# much. The shoulder pairs change by a few centimetres as the girdle moves.
LINKS = (
    *THORAX_PAIRS,
    *itertools.product(("C7", "CLAV"), ("LSHO", "RSHO")),
    ("LSHO", "LELB"),
    ("RSHO", "RELB"),
    *itertools.combinations(("LELB", "LWRA", "LWRB"), 2),
    *itertools.combinations(("RELB", "RWRA", "RWRB"), 2),
)
LINKED = tuple(dict.fromkeys(itertools.chain(*LINKS)))
MARKERS = (*LINKED, "LPSI", "RPSI")
LOST_MM = 60.0
LOST_MARGIN_S = 0.25


def read_motion(path):
    """Return the markers in mm with x forward, y left, z up."""
    with path.open(encoding="ascii") as file:
        columns = file.readline().strip().split(",")
        wanted = [columns.index(f"{name}_{axis}") for name in MARKERS for axis in "XYZ"]
        data = np.loadtxt(file, delimiter=",", usecols=wanted, ndmin=2)
    data = data.reshape(len(data), len(MARKERS), 3)
    data[(data == 0).all(axis=2)] = np.nan
    # The pianist faces the laboratory's +y axis, with +x to the right.
    data = np.stack([data[..., 1], -data[..., 0], data[..., 2]], axis=-1)
    return {name: data[:, i] for i, name in enumerate(MARKERS)}


def with_names_put_back(take, markers):
    if take not in EXCHANGED:
        return markers
    return {**markers, "T10": markers["CLAV"], "CLAV": markers["T10"]}


def without_padding(markers):
    """Drop the end of a take in which its last frame is only repeated."""
    data = np.nan_to_num(np.stack(list(markers.values()), axis=1))
    changes = np.flatnonzero((np.abs(np.diff(data, axis=0)) > 1e-3).any(axis=(1, 2)))
    end = changes[-1] + 2 if len(changes) else 1
    return {name: track[:end] for name, track in markers.items()}


def lost_frames(markers, threshold=LOST_MM):
    """Where each linked marker is lost, as name -> (frames,) booleans, no margin.

    A lost marker has some fixed or wandering position in the published files,
    so that its distances to the linked markers leave their medians by more than
    threshold. In each frame the marker with the most such distances is dropped,
    together with any tied with it, until none is left between the others. This
    needs a marker to be in place for over half of the take.
    """
    off = np.zeros((len(markers["C7"]), len(LINKED), len(LINKED)), bool)
    for a, b in LINKS:
        length = np.linalg.norm(markers[a] - markers[b], axis=1)
        i, j = LINKED.index(a), LINKED.index(b)
        off[:, i, j] = off[:, j, i] = np.abs(length - np.nanmedian(length)) > threshold
    lost = np.zeros(off.shape[:2], bool)
    while off.any():
        count = off.sum(axis=2)
        worst = (count > 0) & (count == count.max(axis=1, keepdims=True))
        lost |= worst
        off &= ~(worst[:, :, None] | worst[:, None, :])
    return dict(zip(LINKED, lost.T, strict=True))


def without_lost(markers, threshold=LOST_MM):
    """Blank the lost markers and LOST_MARGIN_S on both sides."""
    around = np.ones(2 * round(LOST_MARGIN_S * RATE) + 1, bool)
    result = dict(markers)
    for name, lost in lost_frames(markers, threshold).items():
        if lost.any():
            lost = binary_dilation(lost, around)
            result[name] = np.where(lost[:, None], np.nan, markers[name])
    return result


def for_angles(markers):
    """The markers that angles() needs, the wrist half-way between its two."""
    wrists = {
        letter + "WRI": (markers[letter + "WRA"] + markers[letter + "WRB"]) / 2 for letter in "LR"
    }
    markers = {**markers, **wrists}
    return {name: markers[name] for name in USED}


def prepare(take, markers, threshold=LOST_MM):
    markers = without_padding(with_names_put_back(take, markers))
    return for_angles(without_lost(markers, threshold))
