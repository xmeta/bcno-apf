"""Summarise the trunk and shoulder angles in the Westney 2010 recordings.

python westney.py experiment.zip --output westney_aggregate.json
"""

import argparse
import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from angles import PELVIS, THORAX, angles, heading_frame, thorax_frame

ARCHIVE_SHA256 = "dafc4823df549e8ce86d96c74a1468f2d9b75ccd5318c5d7593adffdd73d80d5"
USED = THORAX + PELVIS + ("LSHO", "RSHO", "LELB", "RELB", "LWRI", "RWRI")
CUTOFF_HZ = 6.0
LONGEST_FILL_S = 0.2
PLACEMENT_SD_MM = 10.0
DRAWS = 200


def read_tsv(text):
    """Return (frames per second, markers in mm) with x forward, y left, z up."""
    lines = text.splitlines()
    header = {}
    for start, line in enumerate(lines):
        key, *values = line.split("\t")
        header[key] = [value for value in values if value.strip()]
        if key == "MARKER_NAMES":
            break
    else:
        raise ValueError("no MARKER_NAMES line")
    names = header["MARKER_NAMES"]
    if len(names) != int(header["NO_OF_MARKERS"][0]) or len(set(names)) != len(names):
        raise ValueError("marker names do not match NO_OF_MARKERS")
    data = np.loadtxt(io.StringIO("\n".join(lines[start + 1 :])), ndmin=2)
    if data.shape != (int(header["NO_OF_FRAMES"][0]), 3 * len(names)):
        raise ValueError(f"unexpected data shape {data.shape}")
    data = data.reshape(len(data), len(names), 3)
    data[(data == 0).all(axis=2)] = np.nan  # Qualisys writes a gap as 0 0 0
    # The pianist faces the laboratory's -y axis, with +x to the left.
    data = np.stack([-data[..., 1], data[..., 0], data[..., 2]], axis=-1)
    return float(header["FREQUENCY"][0]), {name: data[:, i] for i, name in enumerate(names)}


def fill_short_gaps(track, longest):
    """Interpolate inner gaps of at most longest frames; leave the others NaN."""
    track = track.copy()
    missing = np.isnan(track[:, 0])
    good = np.flatnonzero(~missing)
    for before, after in itertools.pairwise(good):
        if 1 < after - before <= longest + 1:
            weight = np.linspace(0, 1, after - before + 1)[1:-1, None]
            track[before + 1 : after] = track[before] * (1 - weight) + track[after] * weight
    return track


def smooth(track, rate, cutoff=CUTOFF_HZ):
    """Zero-lag low-pass over each unbroken stretch; short stretches become NaN."""
    sos = butter(2, cutoff, fs=rate, output="sos")
    result = np.full_like(track, np.nan)
    present = np.flatnonzero(~np.isnan(track[:, 0]))
    for run in np.split(present, np.flatnonzero(np.diff(present) > 1) + 1):
        if len(run) > rate / 2:
            result[run] = sosfiltfilt(sos, track[run], axis=0)
    return result


def wrap(degrees):
    """The same angles between -180 and 180."""
    return (degrees + 180) % 360 - 180


def spread(values):
    """Mean and percentiles that do not depend on where the angle wraps.

    Values are measured from their circular mean, so they must stay within half
    a turn of it. Where they are, the mean is the ordinary one.
    """
    radians = np.radians(values)
    centre = np.degrees(np.arctan2(np.nanmean(np.sin(radians)), np.nanmean(np.cos(radians))))
    offsets = wrap(values - centre)
    low, high = np.nanpercentile(offsets, [5, 95])
    shift = np.nanmean(offsets)
    return {
        "mean": wrap(centre + shift),
        "p5_from_mean": low - shift,
        "p95_from_mean": high - shift,
        "range_5_95": high - low,
    }


def speed(values, rate):
    """Absolute angular speed in degrees per second, NaN beside a gap."""
    steps = wrap(np.diff(values))
    steps = np.concatenate([steps[:1], steps, steps[-1:]])
    return np.abs(steps[1:] + steps[:-1]) / 2 * rate


def fit_rotation(shape, frames):
    """Rotations that best carry shape (markers, 3) onto frames (n, markers, 3)."""
    a = shape - shape.mean(0)
    b = frames - frames.mean(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("mi,nmj->nij", a, b))
    sign = np.sign(np.linalg.det(np.einsum("nij,njk->nik", u, vt)))
    vt[:, 2] *= sign[:, None]
    return np.einsum("nij,njk->nik", u, vt).transpose(0, 2, 1)


def thorax_deformation(markers):
    """How far the four thorax markers are from moving as one rigid body."""
    points = np.stack([markers[name] for name in THORAX], axis=1)
    points = points[~np.isnan(points).any(axis=(1, 2))]
    shape = points[len(points) // 2]
    for _ in range(10):
        rotation = fit_rotation(shape, points)
        centred = points - points.mean(1, keepdims=True)
        shape = np.einsum("nji,nmj->nmi", rotation, centred).mean(0)
    fitted = np.einsum("nij,mj->nmi", rotation, shape)
    residual = np.sqrt(((centred - fitted) ** 2).sum(2).mean())
    worst = 0.0
    for three in itertools.combinations(range(4), 3):
        other = fit_rotation(shape[list(three)], points[:, three])
        cosine = (np.einsum("nij,nij->n", rotation, other) - 1) / 2
        turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        worst = max(worst, float(np.sqrt((turn**2).mean())))
    return {"marker_residual_rms_mm": residual, "worst_three_marker_rms_deg": worst}


def placement_sensitivity(markers, generator):
    """Spread of the results when every marker sits a fixed distance off its spot.

    This is an approximate sensitivity, not the full measurement uncertainty.

    The rear pelvis offsets turn with the pelvis heading. All others turn with
    the thorax, which is only an approximation for the elbow and the wrist.
    """
    thorax, heading = thorax_frame(markers), heading_frame(markers)
    means, ranges = {}, {}
    for _ in range(DRAWS):
        moved = {
            name: track
            + (heading if name in PELVIS else thorax) @ generator.normal(0, PLACEMENT_SD_MM, 3)
            for name, track in markers.items()
        }
        for name, values in angles(moved).items():
            summary = spread(values)
            means.setdefault(name, []).append(summary["mean"])
            ranges.setdefault(name, []).append(summary["range_5_95"])
    return {
        name: {
            "placement_mean_sd": np.std(wrap(np.subtract(means[name], means[name][0]))),
            "placement_range_5_95_sd": np.std(ranges[name]),
        }
        for name in means
    }


def summarise(rate, raw, generator, placement_step=1):
    """Statistics of one take from its raw markers (USED names, gaps as NaN).

    The placement sensitivity looks at every placement_step-th frame only.
    """
    raw = {name: raw[name] for name in USED if name in raw}
    filled = {
        name: fill_short_gaps(track, round(LONGEST_FILL_S * rate)) for name, track in raw.items()
    }
    markers = {name: smooth(track, rate) for name, track in filled.items()}
    if not np.nanmedian(markers["LSHO"][:, 1] - markers["RSHO"][:, 1]) > 0:
        raise ValueError("the left shoulder is not on the left")
    result = angles(markers)
    unsmoothed = angles(filled)
    sensitivity = placement_sensitivity(
        {name: track[::placement_step] for name, track in markers.items()}, generator
    )
    table = {}
    for name, values in result.items():
        table[name] = {
            **spread(values),
            "range_5_95_unsmoothed": spread(unsmoothed[name])["range_5_95"],
            "speed_p95_deg_s": np.nanpercentile(speed(values, rate), 95),
            "missing_fraction": np.isnan(values).mean(),
            **sensitivity[name],
        }
    lengths = {}
    for name, a, b in [
        ("left_upper_arm", "LSHO", "LELB"),
        ("right_upper_arm", "RSHO", "RELB"),
        ("left_forearm", "LELB", "LWRI"),
        ("right_forearm", "RELB", "RWRI"),
        ("rear_pelvis", "LPSI", "RPSI"),
    ]:
        if a in markers and b in markers:
            length = np.linalg.norm(markers[a] - markers[b], axis=1)
            lengths[name] = {"mean_mm": np.nanmean(length), "sd_mm": np.nanstd(length)}
    return {
        "seconds": len(raw["C7"]) / rate,
        "frames_per_second": rate,
        "missing_marker_frames": np.mean([np.isnan(track[:, 0]).mean() for track in raw.values()]),
        "angles_deg": table,
        "thorax_rigidity": thorax_deformation(markers),
        "marker_distances": lengths,
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return round(float(value), 4) if isinstance(value, (float, np.floating)) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path, help="experiment.zip of zenodo.org/records/22134130")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with options.archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"unexpected archive: SHA-256 {digest}")
    takes = {}
    with zipfile.ZipFile(options.archive) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".tsv") and "__MACOSX" not in name:
                text = archive.read(name).decode("latin-1")
                takes[Path(name).stem] = summarise(*read_tsv(text), np.random.default_rng(0))
    if len(takes) != 8:
        raise SystemExit(f"expected 8 takes, found {len(takes)}")
    report = {
        "source": "https://zenodo.org/records/22134130 (CC BY 4.0)",
        "archive_sha256": digest,
        "settings": {
            "low_pass_hz": CUTOFF_HZ,
            "longest_filled_gap_s": LONGEST_FILL_S,
            "assumed_marker_placement_sd_mm": PLACEMENT_SD_MM,
            "placement_draws": DRAWS,
        },
        "takes": takes,
    }
    text = json.dumps(rounded(report), indent=1, allow_nan=False)
    options.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
