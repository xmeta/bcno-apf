"""Checks of the MOSA summary: do the repairs and the settings matter?

Everything returned by summary() describes all takes together, never one pianist.
"""

import numpy as np

from angles import angles, heading_frame
from mosa_markers import (
    EXCHANGED,
    EXCLUDED,
    LOST_MM,
    RATE,
    THORAX_PAIRS,
    for_angles,
    prepare,
    with_names_put_back,
)
from westney import LONGEST_FILL_S, fill_short_gaps, placement_sensitivity, smooth, spread

THRESHOLDS_MM = (40.0, 50.0, 80.0, 100.0)
CUT_ENDS_S = 5.0
FULL_PLACEMENT_TAKES = "tc1_yp0"  # the first take of this piece, once per pianist


def smoothed(markers):
    longest = round(LONGEST_FILL_S * RATE)
    return {
        name: smooth(fill_short_gaps(track, longest), RATE) for name, track in markers.items()
    }


def ranges(result):
    return {name: spread(values)["range_5_95"] for name, values in result.items()}


def thorax_distances(markers):
    return [
        float(np.nanmedian(np.linalg.norm(markers[a] - markers[b], axis=1)))
        for a, b in THORAX_PAIRS
    ]


def correlation(a, b):
    present = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[present], b[present])[0, 1])


def shape(take, raw):
    """The thorax distances of a take before and after the names are put back."""
    return {
        "thorax_before": thorax_distances(raw),
        "thorax_after": thorax_distances(with_names_put_back(take, raw)),
    }


def check_take(take, raw, placement_step):
    ready = prepare(take, raw)
    markers = smoothed(ready)
    result = angles(markers)
    # The top of the thorax, seen from the pelvis, must go where the angles say.
    offset = markers["C7"] - (markers["LPSI"] + markers["RPSI"]) / 2
    offset = np.einsum("nji,nj->ni", heading_frame(markers), offset)
    cut = round(CUT_ENDS_S * RATE)
    checks = {
        "lean_against_c7": correlation(result["trunk_lean_right"], -offset[:, 1]),
        "flexion_against_c7": correlation(result["trunk_flexion"], offset[:, 0]),
        "range": ranges(result),
        "range_cut_ends": ranges({name: values[cut:-cut] for name, values in result.items()}),
        "range_unrepaired": ranges(angles(smoothed(for_angles(raw)))),
        "blank": blank(ready),
        "thresholds": {},
    }
    for threshold in THRESHOLDS_MM:
        other = prepare(take, raw, threshold)
        same = all(np.array_equal(other[name], ready[name], equal_nan=True) for name in ready)
        checks["thresholds"][threshold] = {
            "blank": blank(other),
            "range": checks["range"] if same else ranges(angles(smoothed(other))),
        }
    if take.startswith(FULL_PLACEMENT_TAKES) and take.endswith("_t1"):
        checks["placement"] = [
            placement_sensitivity(
                {name: track[::step] for name, track in markers.items()},
                np.random.default_rng(0),
            )
            for step in (1, placement_step)
        ]
    return checks


def blank(markers):
    """Fraction of frames with at least one blanked marker."""
    return float(np.any([np.isnan(track[:, 0]) for track in markers.values()], axis=0).mean())


def percentiles(values):
    low, middle, high = np.percentile(values, [5, 50, 95])
    return {"min": min(values), "p5": low, "median": middle, "p95": high, "max": max(values)}


def distance_errors(shapes):
    """Largest thorax distance error per take, before and after the repair.

    The reference is the median over the same pianist's takes after the repair.
    """
    errors = {}
    for take, found in shapes.items():
        pianist = take.split("_")[1]
        peers = [other["thorax_after"] for name, other in shapes.items() if pianist in name]
        reference = np.median(peers, axis=0)
        errors[take] = [
            float(np.abs(found[key] - reference).max()) for key in ("thorax_before", "thorax_after")
        ]
    return errors


def summary(shapes, checks, combined_range):
    """combined_range(ranges by take, angle) gives the figures over the pianists."""
    errors = distance_errors(shapes)
    sound = [errors[take][1] for take in errors if take not in EXCHANGED | EXCLUDED]
    names = next(iter(checks.values()))["range"]
    default = {take: found["range"] for take, found in checks.items()}

    def medians(by_take):
        return {name: combined_range(by_take, name)["pianists"]["median"] for name in names}

    def threshold_row(blanks, by_take):
        changes = [
            abs(by_take[take][name] - default[take][name]) for take in default for name in names
        ]
        return {
            "takes_with_blanks": sum(value > 0 for value in blanks),
            "blank_frame_fraction": np.mean(blanks),
            "largest_change_of_a_take_range_deg": max(changes),
            "largest_change_of_a_pianist_median_deg": max(
                abs(value - medians(default)[name]) for name, value in medians(by_take).items()
            ),
        }

    placement = [found["placement"] for found in checks.values() if "placement" in found]
    return {
        "thorax_distance_error_mm": {
            "note": "largest of six distances against the pianist's median over takes",
            "exchanged_takes_before": sorted(errors[take][0] for take in EXCHANGED),
            "exchanged_takes_after": sorted(errors[take][1] for take in EXCHANGED),
            "excluded_takes": sorted(errors[take][1] for take in EXCLUDED),
            "other_takes": percentiles(sound),
        },
        "correlation_with_c7_over_pelvis": {
            "trunk_lean_right": percentiles([c["lean_against_c7"] for c in checks.values()]),
            "trunk_flexion": percentiles([c["flexion_against_c7"] for c in checks.values()]),
        },
        "range_without_first_and_last_5_s_over_full": {
            name: percentiles(
                [found["range_cut_ends"][name] / found["range"][name] for found in checks.values()]
            )
            for name in names
        },
        "range_5_95_without_any_repair": {
            name: combined_range(
                {take: found["range_unrepaired"] for take, found in checks.items()}, name
            )["pianists"]
            for name in names
        },
        "lost_marker_threshold_mm": {
            str(LOST_MM): threshold_row([c["blank"] for c in checks.values()], default),
            **{
                str(threshold): threshold_row(
                    [c["thresholds"][threshold]["blank"] for c in checks.values()],
                    {take: c["thresholds"][threshold]["range"] for take, c in checks.items()},
                )
                for threshold in THRESHOLDS_MM
            },
        },
        "placement_frame_step": {
            "takes": len(placement),
            **{
                f"largest_difference_of_{measure}_deg": max(
                    abs(full[name][measure] - thinned[name][measure])
                    for full, thinned in placement
                    for name in names
                )
                for measure in ("placement_mean_sd", "placement_range_5_95_sd")
            },
        },
    }


