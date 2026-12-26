"""Export the pinned, reduced FürElise comparison archive without private rows.

The full input is a specific archived run, not an arbitrary new evaluation.
All exported metrics are allowlisted and checked; no rerun or tuning occurs.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

SOURCES = ("elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py")
COHORTS = ("all", "development", "second test")
COUNT_KEYS = (
    "absolute_offset_us", "added", "both", "labelled", "matched", "notes",
    "other_hand", "presses", "same", "sure", "sure_same", "unmatched",
    "unmatched_presses",
)
# Fields absent from collections.Counter serialization are zeros.
OPTIONAL_ZERO = frozenset(("added", "other_hand", "sure", "sure_same"))
RAW_KEYS = tuple(key for key in COUNT_KEYS if key != "unmatched_presses")
METHOD = "ordered maximum-cardinality per pitch; strict 50ms; regenerated proxies"
CORPUS_REVISION = "ea14b581cbc33d8f2d0aca8e609e3e5c62423e50"
ARCHIVED_SHA256 = "61d82344e95a5af52506d946c0b20754069f8e24e6f765a070c721a92990d255"
METADATA_SHA256 = "2bb65b24ec6dddd391333b14eb3e2a3203bd4d857d9a9f503e8188aec59feade"
HISTORICAL_DIFFERENCE = 58  # Fixed only for this archive; not newly measured.
LAST_PIECE = (14, 22, 29, 33, 35, 45, 67, 78, 95, 103, 104, 121, 132, 145, 152)
SECOND_TEST_PERFORMERS = (6, 12, 13, 14)
SECOND_TEST_EXCLUDED_PIECE = 46
HASH_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha256(value, label):
    if not isinstance(value, str) or HASH_PATTERN.fullmatch(value) is None:
        raise ValueError(f"invalid SHA-256: {label}")
    return value.lower()


def verify_source(path, expected):
    """Allow known line-ending variants; this does not prove byte-for-byte identity."""
    expected = sha256(expected, path.name)
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    variants = {digest(raw), digest(lf), digest(lf.replace(b"\n", b"\r\n"))}
    if expected not in variants:
        raise ValueError("execution source hash mismatch: " + path.name)


def require_object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def performer(piece):
    return next(i for i, last in enumerate(LAST_PIECE) if piece <= last)


def checked_counts(value, label):
    value = require_object(value, label)
    result = {}
    for key in RAW_KEYS:
        if key not in value and key not in OPTIONAL_ZERO:
            raise ValueError(f"missing required count: {label}.{key}")
        number = value.get(key, 0)
        if type(number) is not int or number < 0:
            raise ValueError(f"invalid count: {label}.{key}")
        result[key] = number
    if result["labelled"] > result["notes"]:
        raise ValueError(f"labelled exceeds notes: {label}")
    if result["matched"] > min(result["notes"], result["presses"]):
        raise ValueError(f"matched exceeds cohort size: {label}")
    if result["unmatched"] != result["notes"] - result["matched"]:
        raise ValueError(f"unmatched invariant failed: {label}")
    if not (result["same"] <= result["both"] <= min(result["matched"], result["labelled"])):
        raise ValueError(f"label agreement invariant failed: {label}")
    if result["other_hand"] > result["both"] - result["same"]:
        raise ValueError(f"other-hand count invariant failed: {label}")
    if not (result["sure_same"] <= result["sure"] <= result["both"]):
        raise ValueError(f"sure invariant failed: {label}")
    if result["sure"] - result["sure_same"] > result["both"] - result["same"]:
        raise ValueError(f"sure disagreement exceeds disagreement: {label}")
    if result["sure_same"] > result["same"]:
        raise ValueError(f"sure agreement exceeds agreement: {label}")
    if (result["added"] > result["matched"] - result["both"]
            or result["added"] > result["notes"] - result["labelled"]):
        raise ValueError(f"added count invariant failed: {label}")
    if not result["matched"] and result["absolute_offset_us"]:
        raise ValueError(f"nonzero offset without matches: {label}")
    if result["absolute_offset_us"] > result["matched"] * 50000:
        raise ValueError(f"offset exceeds strict 50ms window: {label}")
    if "unmatched_presses" in value and (
            type(value["unmatched_presses"]) is not int
            or value["unmatched_presses"] != result["presses"] - result["matched"]):
        raise ValueError(f"unmatched presses invariant failed: {label}")
    result["unmatched_presses"] = result["presses"] - result["matched"]
    return {key: result[key] for key in COUNT_KEYS}


def export(full, metadata, source):
    original_raw = full.read_bytes()
    if digest(original_raw) != ARCHIVED_SHA256:
        raise ValueError("unrecognized private archive digest")
    metadata_raw = metadata.read_bytes()
    if digest(metadata_raw) != METADATA_SHA256:
        raise ValueError("unrecognized metadata digest")
    return _export_verified_archive(original_raw, metadata, source, metadata_raw=metadata_raw)


def _export_verified_archive(original_raw, metadata, source, *, metadata_raw=None):
    """Internal verifier: synthetic tests may supply fixtures here, never CLI."""
    original = require_object(json.loads(original_raw), "full")
    if original.get("corpus_revision") != CORPUS_REVISION:
        raise ValueError("corpus revision mismatch")

    hashes = require_object(original.get("sha256"), "sha256")
    for name in SOURCES:
        verify_source(source / name, hashes.get(name))
    public_hashes = {
        name: sha256(hashes.get(name), name)
        for name in ("key_bounds", "index", *SOURCES)
    }

    if metadata_raw is None:
        metadata_raw = metadata.read_bytes()
    rows = json.loads(metadata_raw)
    if not isinstance(rows, list) or len(rows) != 153:
        raise ValueError("metadata must contain exactly 153 rows")
    mapping = defaultdict(set)
    seen = set()
    for row in rows:
        row = require_object(row, "metadata row")
        piece_id = row.get("piece_id")
        subject_id = row.get("subject_id")
        if type(piece_id) is not int or not 0 <= piece_id < 153 or piece_id in seen:
            raise ValueError("metadata membership mismatch")
        if type(subject_id) is not int or subject_id < 0:
            raise ValueError("invalid metadata subject")
        seen.add(piece_id)
        mapping[performer(piece_id)].add(subject_id)
    if seen != set(range(153)):
        raise ValueError("metadata membership mismatch")
    if (len(mapping) != 15 or any(len(group) != 1 for group in mapping.values())
            or len(set.union(*mapping.values())) != 15):
        raise ValueError("pianist mapping mismatch")

    private_counts = require_object(original.get("counts"), "counts")
    raw_verified = {
        label: checked_counts(data, label)
        for label, data in private_counts.items()
        if label in COHORTS or label in (f"pianist {i}" for i in range(15))
    }
    expected_labels = set(COHORTS) | {f"pianist {i}" for i in range(15)}
    if set(raw_verified) != expected_labels:
        raise ValueError("missing pianist or cohort counts")

    # The partition is exact: 15 performers cover all 153 pieces once.
    for key in COUNT_KEYS:
        if sum(raw_verified[f"pianist {i}"][key] for i in range(15)) != raw_verified["all"][key]:
            raise ValueError(f"per-pianist sum mismatch: {key}")
    for cohort in COHORTS[1:]:
        for key in COUNT_KEYS:
            if raw_verified[cohort][key] > raw_verified["all"][key]:
                raise ValueError(f"cohort exceeds all: {cohort}.{key}")

    # Four held-out performers minus excluded piece 46: only an upper bound
    # can be derived from performer totals; do not pretend to reconstruct #46.
    for key in COUNT_KEYS:
        upper = sum(raw_verified[f"pianist {i}"][key] for i in SECOND_TEST_PERFORMERS)
        if raw_verified["second test"][key] > upper:
            raise ValueError(f"second test performer-bound mismatch: {key}")

    return {
        "corpus_revision": CORPUS_REVISION,
        "sha256": public_hashes,
        "counts": {cohort: raw_verified[cohort] for cohort in COHORTS},
        "method": METHOD,
        "metadata_mapping_audit": {
            "groups": 15, "one_to_one": True, "metadata_sha256": digest(metadata_raw)
        },
        "historical_label_count_difference": HISTORICAL_DIFFERENCE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = export(args.full, args.metadata, Path(__file__).parent)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
