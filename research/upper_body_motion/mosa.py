"""Summarise the trunk and shoulder angles of the eight pianists in MOSA.

python mosa.py MOSA_dataset/yp --output mosa_aggregate.json

Only figures over all pianists are written, none for a single one.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import mosa_checks
from mosa_markers import (
    EXCHANGED,
    EXCLUDED,
    LOST_MARGIN_S,
    LOST_MM,
    RATE,
    ROSTER,
    TAKE_NAME,
    prepare,
    read_motion,
)
from westney import CUTOFF_HZ, DRAWS, LONGEST_FILL_S, PLACEMENT_SD_MM, rounded, summarise, wrap

# Of the lines "<SHA-256>  <file name>\n" of all takes, sorted by file name.
FILES_SHA256 = "dd4094274287241cd2ae86c883870ff09bdd30bcbefb913f363e823620a88a79"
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


def find_takes(folder):
    """Map each take to its file, after checking that exactly ROSTER is there."""
    paths = {}
    for path in sorted(folder.rglob("*_motion.csv")):
        if TAKE_NAME.fullmatch(path.name):
            take = path.name.removesuffix("_motion.csv")
            if take in paths:
                raise ValueError(f"{take} is there twice")
            paths[take] = path
    if paths.keys() != ROSTER:
        raise ValueError(
            f"missing takes {sorted(ROSTER - paths.keys())}, "
            f"unknown takes {sorted(paths.keys() - ROSTER)}"
        )
    return dict(sorted(paths.items()))


def process(take, path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = read_motion(path)
    result = {"digest": digest, "shape": mosa_checks.shape(take, raw)}
    if take not in EXCLUDED:
        result["summary"] = summarise(
            RATE, prepare(take, raw), np.random.default_rng(0), PLACEMENT_STEP
        )
        result["checks"] = mosa_checks.check_take(take, raw, PLACEMENT_STEP)
    return result


def combine(values, circular=False):
    """Figures over the pianists from one number per take, each pianist counting once.

    values maps a take such as ba1_yp01_t1 to its number. The takes of a piece
    are averaged first, then the pieces of a pianist. Numbers that are not
    finite are left out and counted. Circular values are measured from their
    circular mean and must stay within half a turn of it.
    """
    finite = {take: value for take, value in values.items() if np.isfinite(value)}
    if {take.split("_")[1] for take in finite} != {take.split("_")[1] for take in values}:
        raise ValueError("a pianist has no finite value")
    centre = 0.0
    if circular:
        radians = np.radians(list(finite.values()))
        centre = np.degrees(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean()))
        finite = {take: wrap(value - centre) for take, value in finite.items()}
    cells = {}
    for take, value in finite.items():
        piece, pianist, _ = take.split("_")
        cells.setdefault((pianist, piece), []).append(value)
    pianists, pieces, squares, freedom = {}, {}, 0.0, 0
    for (pianist, piece), repeated in cells.items():
        pianists.setdefault(pianist, {})[piece] = np.mean(repeated)
        pieces.setdefault(piece, []).append(np.mean(repeated))
        squares += np.sum((repeated - np.mean(repeated)) ** 2)
        freedom += len(repeated) - 1
    levels = [np.mean(list(row.values())) for row in pianists.values()]

    def place(value):
        return wrap(centre + value) if circular else value

    without_pianist = [np.median(np.delete(levels, i)) for i in range(len(levels))]
    without_piece = [
        np.median(
            [
                np.mean([value for other, value in row.items() if other != piece])
                for row in pianists.values()
                if row.keys() != {piece}
            ]
        )
        for piece in pieces
        if len(pieces) > 1
    ]
    return {
        "pianists": {
            "min": place(min(levels)),
            "median": place(np.median(levels)),
            "max": place(max(levels)),
        },
        "takes": {
            f"p{share}" if share != 50 else "median": place(np.percentile(list(finite.values()), share))
            for share in (5, 50, 95)
        },
        "takes_not_finite": len(values) - len(finite),
        "between_pianists_sd": np.std(levels, ddof=1) if len(levels) > 1 else None,
        "between_takes_of_a_piece_sd": np.sqrt(squares / freedom) if freedom else None,
        "median_when_one_is_left_out": {
            name: [place(min(found)), place(max(found))] if len(found) > 1 else None
            for name, found in (("pianist", without_pianist), ("piece", without_piece))
        },
        "piece_medians": {
            piece: place(np.median(found)) for piece, found in sorted(pieces.items())
        },
    }


def aggregate(takes):
    names = next(iter(takes.values()))["angles_deg"]

    def column(name, measure):
        return {take: found["angles_deg"][name][measure] for take, found in takes.items()}

    return {
        "takes": len(takes),
        "pianists": len({take.split("_")[1] for take in takes}),
        "hours": sum(found["seconds"] for found in takes.values()) / 3600,
        "angles_deg": {
            name: {
                "missing_fraction": np.mean(list(column(name, "missing_fraction").values())),
                **{
                    measure: combine(column(name, measure), circular=measure == "mean")
                    for measure in MEASURES
                },
            }
            for name in names
        },
        "thorax_rigidity": {
            name: combine({take: found["thorax_rigidity"][name] for take, found in takes.items()})[
                "pianists"
            ]
            for name in ("marker_residual_rms_mm", "worst_three_marker_rms_deg")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the yp folder of zenodo.org/records/11393449")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    paths = find_takes(options.folder)
    with ProcessPoolExecutor() as pool:
        results = dict(zip(paths, pool.map(process, paths, paths.values()), strict=True))
    listing = "".join(f"{found['digest']}  {take}_motion.csv\n" for take, found in results.items())
    digest = hashlib.sha256(listing.encode()).hexdigest()
    if digest != FILES_SHA256:
        raise SystemExit(f"the files differ from the published version: SHA-256 {digest}")
    used = {take: found for take, found in results.items() if take not in EXCLUDED}
    report = {
        "source": "https://zenodo.org/records/11393449 (MOSA, CC BY 4.0)",
        "files_sha256": digest,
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
        **aggregate({take: found["summary"] for take, found in used.items()}),
        "checks": mosa_checks.summary(
            {take: found["shape"] for take, found in results.items()},
            {take: found["checks"] for take, found in used.items()},
            lambda by_take, name: combine({take: row[name] for take, row in by_take.items()}),
        ),
    }
    text = json.dumps(rounded(report), indent=1, allow_nan=False)
    options.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
