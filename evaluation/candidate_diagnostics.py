"""Offline MIDI diagnostics. Reference labels never enter candidate generation."""
import argparse
import csv
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path


def _match(group, onset, tolerance):
    """Find and consume nearest row; retain CSV-order greedy matching."""
    if isinstance(group, dict):
        # Legacy fallback for other numeric types and malformed direct calls.
        distance, idx = min(((abs(t - onset), i) for i, t in group.items()),
                            default=(math.inf, None))
        if distance <= tolerance:
            del group[idx]
            return idx
        return None
    k = bisect_left(group, (onset, -1))
    left, right = k - 1, k
    distance = min(abs(group[j][0] - onset)
                   for j in (left, right) if 0 <= j < len(group)) if group else math.inf
    if distance > tolerance:
        return None
    best = None
    # Equal rounded distances can span distinct timestamps as well as
    # duplicate onsets. Scan both equal-distance runs for the earliest row.
    while left >= 0 and abs(group[left][0] - onset) == distance:
        first = bisect_left(group, (group[left][0], -1), 0, left + 1)
        entry = (group[first][1], first)
        best = entry if best is None else min(best, entry)
        left = first - 1
    while right < len(group) and abs(group[right][0] - onset) == distance:
        entry = (group[right][1], right)
        best = entry if best is None else min(best, entry)
        right = bisect_right(group, (group[right][0], math.inf), right)
    idx, position = best
    group.pop(position)
    return idx


def _indexed(group):
    """Sort only ordinary finite JSON numbers; preserve other input semantics."""
    if all((type(t) is float and math.isfinite(t))
           or (type(t) is int and abs(t) <= 2**53) for t in group.values()):
        return sorted((t, i) for i, t in group.items())
    return group


def evaluate(result, timeline, references, tolerance_ms=10):
    if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("invalid tolerance")
    notes = result["notes"]
    events = timeline["notes"]
    keys = ("pitch", "onset_tick", "end_tick", "track", "channel", "velocity")
    if (result["ppqn"] != timeline["ppqn"] or len(notes) != len(events)
            or any(any(a[k] != b[k] for k in keys) for a, b in zip(notes, events))):
        raise ValueError("MIDI timeline and prediction differ")
    scores = result["hand_candidate_scores"]
    chosen = result["selected_hand_candidate"] - 1
    if not scores or chosen != scores.index(min(scores)):
        raise ValueError("invalid selected candidate")
    has_alternatives = any("alternative_fingers" in n for n in notes)
    by_pitch = {}
    for i, (n, e) in enumerate(zip(notes, events)):
        fs = n["candidate_fingers"]
        if (len(fs) != len(scores) or any(type(f) is not int or not 1 <= abs(f) <= 5 for f in fs)
                or fs[chosen] != {"left": -1, "right": 1}[n["hand"]] * n["finger"]):
            raise ValueError("invalid candidate fingers")
        if has_alternatives:
            alt = n.get("alternative_fingers", [])
            if len(alt) != len(fs) or any(type(a) is not int or abs(a) > 5 or a*f <= 0
                                         for a, f in zip(alt, fs)):
                raise ValueError("invalid alternative fingers")
        by_pitch.setdefault(n["pitch"], {})[i] = e["onset_seconds"]

    hits = [0] * len(scores)
    alt_hits = [0] * len(scores)
    extra = 0
    labelled = matched = available = any_hand = selected_hand = 0
    for r in references:
        onset = float(r["onset"])
        if not math.isfinite(onset):
            raise ValueError("invalid reference onset")
        pitch = int(r["pitch"])
        group = by_pitch.get(pitch, [])
        if isinstance(group, dict):
            group = _indexed(group)
            by_pitch[pitch] = group
        idx = _match(group, onset, tolerance_ms / 1000)
        found = idx is not None
        if not r["hand"] or not r["finger"]:
            continue
        truth = {"L": -1, "R": 1}[r["hand"]] * int(r["finger"])
        if not 1 <= int(r["finger"]) <= 5:
            raise ValueError("invalid reference finger")
        labelled += 1
        if not found:
            continue
        matched += 1
        fs = notes[idx]["candidate_fingers"]
        available += truth in fs
        if has_alternatives:
            alt = notes[idx]["alternative_fingers"]
            extra += truth not in fs and truth in alt
            for j, f in enumerate(alt):
                alt_hits[j] += f == truth
        any_hand += any(f * truth > 0 for f in fs)
        selected_hand += fs[chosen] * truth > 0
        for j, f in enumerate(fs):
            hits[j] += f == truth
    if not matched:
        raise ValueError("no matched labels")
    return dict(labelled=labelled, matched=matched, selected_hand=selected_hand,
                selected=hits[chosen], best_path=max(hits), any_path=available,
                ranking_gap=max(hits)-hits[chosen], combination_gap=available-max(hits),
                missing_hand=matched-any_hand, missing_finger=any_hand-available,
                candidate_hits=hits, selected_rank=chosen+1,
                extra_covered=extra if has_alternatives else None,
                best_alternative=max(alt_hits) if has_alternatives else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=10)
    args = parser.parse_args()
    with args.reference.open(encoding="utf-8-sig", newline="") as stream:
        print(json.dumps(evaluate(json.loads(args.prediction.read_bytes()),
                                  json.loads(args.timeline.read_bytes()),
                                  csv.DictReader(stream), args.tolerance_ms)))
