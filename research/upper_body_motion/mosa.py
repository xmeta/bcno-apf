"""Summarise the trunk and shoulder angles of the eight pianists in MOSA.

python mosa.py MOSA_dataset/yp --output mosa_aggregate.json

Only figures over all pianists are written, none for a single one.
"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from westney import (
    CUTOFF_HZ,
    DRAWS,
    LONGEST_FILL_S,
    PLACEMENT_SD_MM,
    USED,
    rounded,
    summarise,
)

RATE = 120.0
TAKE_NAME = re.compile(r"([a-z]{2}\d)_(yp\d\d)_(t\d)_motion\.csv")
TAKES = 272
# In these takes the names T10 and CLAV are exchanged: all distances among the
# four thorax markers match the pianist's other takes once they are put back.
EXCHANGED = {"mo1_yp03_t2", "mo1_yp05_t1", "mo4_yp04_t1"}
# T10 lies at a wrong place all through this take, which leaves no usable thorax.
EXCLUDED = {"de1_yp01_t1"}
NEIGHBOURS = {
    "C7": ("T10", "CLAV", "STRN"),
    "T10": ("C7", "CLAV", "STRN"),
    "CLAV": ("C7", "T10", "STRN"),
    "STRN": ("C7", "T10", "CLAV"),
    "LSHO": ("C7", "CLAV", "LELB"),
    "RSHO": ("C7", "CLAV", "RELB"),
    "LELB": ("LSHO", "LWRA", "LWRB"),
    "RELB": ("RSHO", "RWRA", "RWRB"),
    "LWRA": ("LELB", "LWRB"),
    "LWRB": ("LELB", "LWRA"),
    "RWRA": ("RELB", "RWRB"),
    "RWRB": ("RELB", "RWRA"),
}
MARKERS = (*NEIGHBOURS, "LPSI", "RPSI")
LOST_MM = 60.0
LOST_MARGIN_S = 0.25
PLACEMENT_STEP = 10
MEASURES = (
    "mean",
    "p5_from_mean",
    "p95_from_mean",
    "range_5_95",
    "speed_p95_deg_s",
    "placement_mean_sd",
    "placement_range_5_95_sd",
)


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


def without_padding(markers):
    """Drop the end of a take in which its last frame is only repeated."""
    data = np.stack(list(markers.values()), axis=1)
    changes = np.flatnonzero(np.nanmax(np.abs(np.diff(data, axis=0)), axis=(1, 2)) > 1e-3)
    end = changes[-1] + 2 if len(changes) else 1
    return {name: track[:end] for name, track in markers.items()}


def without_lost(markers, rate):
    """Blank a marker while it is far from its usual distance to its neighbours.

    The published files give a lost marker some fixed or wandering position. It
    is blanked where over half of its distances are LOST_MM off their median.
    """
    margin = round(LOST_MARGIN_S * rate)
    result = dict(markers)
    for name, neighbours in NEIGHBOURS.items():
        off = []
        for other in neighbours:
            length = np.linalg.norm(markers[name] - markers[other], axis=1)
            off.append(np.abs(length - np.nanmedian(length)) > LOST_MM)
        lost = np.mean(off, axis=0) > 0.5
        lost = np.convolve(lost, np.ones(2 * margin + 1), "same") > 0.5 if lost.any() else lost
        result[name] = np.where(lost[:, None], np.nan, markers[name])
    return result


def prepare(take, markers):
    """The markers that angles() needs, with the known faults of MOSA removed."""
    if take in EXCHANGED:
        markers = {**markers, "T10": markers["CLAV"], "CLAV": markers["T10"]}
    markers = without_lost(without_padding(markers), RATE)
    for letter in "LR":
        markers[letter + "WRI"] = (markers[letter + "WRA"] + markers[letter + "WRB"]) / 2
    return {name: markers[name] for name in USED}


def process(path):
    piece, pianist, number = TAKE_NAME.fullmatch(path.name).groups()
    take = f"{piece}_{pianist}_{number}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if take in EXCLUDED:
        return digest, None
    summary = summarise(
        RATE, prepare(take, read_motion(path)), np.random.default_rng(0), PLACEMENT_STEP
    )
    return digest, {"piece": piece, "pianist": pianist, **summary}


def combine(takes, value):
    """Figures over the pianists for one number per take, each pianist counting once.

    The takes of a piece are averaged first, then the pieces of a pianist.
    """
    cells = {}
    for take in takes:
        cells.setdefault((take["pianist"], take["piece"]), []).append(value(take))
    pianists, pieces, variances = {}, {}, []
    for (pianist, piece), values in cells.items():
        pianists.setdefault(pianist, []).append(np.mean(values))
        pieces.setdefault(piece, []).append(np.mean(values))
        if len(values) > 1:
            variances += [np.var(values, ddof=1)] * (len(values) - 1)
    levels = [np.mean(values) for values in pianists.values()]
    single = [value(take) for take in takes]
    return {
        "pianists": {"min": min(levels), "median": np.median(levels), "max": max(levels)},
        "takes": dict(zip(("p5", "median", "p95"), np.percentile(single, [5, 50, 95]))),
        "between_pianists_sd": np.std(levels, ddof=1) if len(levels) > 1 else None,
        "between_takes_of_a_piece_sd": np.sqrt(np.mean(variances)) if variances else None,
        "piece_medians": {piece: np.median(values) for piece, values in sorted(pieces.items())},
    }


def aggregate(takes):
    names = takes[0]["angles_deg"]
    return {
        "takes": len(takes),
        "pianists": len({take["pianist"] for take in takes}),
        "hours": sum(take["seconds"] for take in takes) / 3600,
        "angles_deg": {
            name: {
                "missing_fraction": np.mean(
                    [take["angles_deg"][name]["missing_fraction"] for take in takes]
                ),
                **{
                    measure: combine(takes, lambda take: take["angles_deg"][name][measure])
                    for measure in MEASURES
                },
            }
            for name in names
        },
        "thorax_rigidity": {
            name: combine(takes, lambda take: take["thorax_rigidity"][name])["pianists"]
            for name in takes[0]["thorax_rigidity"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the yp folder of zenodo.org/records/11393449")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    paths = sorted(
        (path for path in options.folder.rglob("*_motion.csv") if TAKE_NAME.fullmatch(path.name)),
        key=lambda path: path.name,
    )
    if len(paths) != TAKES or len({path.name for path in paths}) != TAKES:
        raise SystemExit(f"expected {TAKES} takes, found {len(paths)}")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(process, paths))
    listing = "".join(
        f"{digest}  {path.name}\n" for path, (digest, _) in zip(paths, results, strict=True)
    )
    report = {
        "source": "https://zenodo.org/records/11393449 (MOSA, CC BY 4.0)",
        "files_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        "settings": {
            "frames_per_second": RATE,
            "low_pass_hz": CUTOFF_HZ,
            "longest_filled_gap_s": LONGEST_FILL_S,
            "lost_marker_mm": LOST_MM,
            "lost_marker_margin_s": LOST_MARGIN_S,
            "excluded_takes": len(EXCLUDED),
            "takes_with_exchanged_names": len(EXCHANGED),
            "assumed_marker_placement_sd_mm": PLACEMENT_SD_MM,
            "placement_draws": DRAWS,
            "placement_frame_step": PLACEMENT_STEP,
        },
        **aggregate([summary for _, summary in results if summary]),
    }
    options.output.write_text(json.dumps(rounded(report), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
