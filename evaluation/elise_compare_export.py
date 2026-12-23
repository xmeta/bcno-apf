"""Export allowlisted, reproducible aggregates from private FürElise comparison.

This only republishes aggregate counts; it never reruns evaluation. Private
per-pianist counts, subject identities, and unknown fields are never emitted.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from elise_compare import pianist

SOURCES = ("elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py")
COHORTS = ("all", "development", "second test")
COUNT_KEYS = (
    "absolute_offset_us", "added", "both", "labelled", "matched", "notes",
    "other_hand", "presses", "same", "sure", "sure_same", "unmatched",
    "unmatched_presses",
)
METHOD = "ordered maximum-cardinality per pitch; strict 50ms; regenerated proxies"
REVISION_LENGTH = 40


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha256(value, label):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"invalid SHA-256: {label}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"invalid SHA-256: {label}") from exc
    return value.lower()


def verify_source(path, expected):
    expected = sha256(expected, path.name)
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    if expected not in {digest(raw), digest(lf), digest(lf.replace(b"\n", b"\r\n"))}:
        raise ValueError("execution source hash mismatch: " + path.name)


def require_object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def checked_counts(value, label):
    value = require_object(value, label)
    result = {}
    for key in COUNT_KEYS:
        if key == "unmatched_presses":
            continue
        number = value.get(key, 0)
        if type(number) is not int or number < 0:
            raise ValueError(f"invalid count: {label}.{key}")
        result[key] = number
    if result["matched"] > min(result["notes"], result["presses"]):
        raise ValueError(f"matched exceeds cohort size: {label}")
    if result["unmatched"] != result["notes"] - result["matched"]:
        raise ValueError(f"unmatched invariant failed: {label}")
    if not (result["same"] <= result["both"] <= min(result["matched"], result["labelled"])):
        raise ValueError(f"label agreement invariant failed: {label}")
    if not (result["sure_same"] <= result["sure"] <= result["both"]):
        raise ValueError(f"sure invariant failed: {label}")
    if result["sure_same"] > result["same"]:
        raise ValueError(f"sure agreement exceeds agreement: {label}")
    if result["other_hand"] > result["both"] or result["added"] > result["matched"] - result["both"]:
        raise ValueError(f"finger count invariant failed: {label}")
    if "unmatched_presses" in value and (
        type(value["unmatched_presses"]) is not int
        or value["unmatched_presses"] != result["presses"] - result["matched"]
    ):
        raise ValueError(f"unmatched presses invariant failed: {label}")
    result["unmatched_presses"] = result["presses"] - result["matched"]
    return {key: result[key] for key in COUNT_KEYS}


def export(full, metadata, source):
    original = require_object(json.loads(full.read_bytes()), "full")
    revision = original.get("corpus_revision")
    if (not isinstance(revision, str) or len(revision) != REVISION_LENGTH
            or any(ch not in "0123456789abcdefABCDEF" for ch in revision)):
        raise ValueError("invalid corpus revision")

    hashes = require_object(original.get("sha256"), "sha256")
    for name in SOURCES:
        verify_source(source / name, hashes.get(name))
    public_hashes = {
        name: sha256(hashes.get(name), name)
        for name in ("key_bounds", "index", *SOURCES)
    }

    rows_raw = metadata.read_bytes()
    rows = json.loads(rows_raw)
    if not isinstance(rows, list) or len(rows) != 153:
        raise ValueError("metadata must contain exactly 153 rows")
    groups = defaultdict(set)
    seen = set()
    for row in rows:
        row = require_object(row, "metadata row")
        piece_id = row.get("piece_id")
        subject_id = row.get("subject_id")
        if type(piece_id) is not int or not 0 <= piece_id < 153 or piece_id in seen:
            raise ValueError("metadata membership mismatch")
        if not isinstance(subject_id, str) or not subject_id:
            raise ValueError("invalid metadata subject")
        seen.add(piece_id)
        groups[pianist(piece_id)].add(subject_id)
    if seen != set(range(153)):
        raise ValueError("metadata membership mismatch")
    if (len(groups) != 15 or any(len(group) != 1 for group in groups.values())
            or len(set.union(*groups.values())) != 15):
        raise ValueError("pianist mapping mismatch")

    raw_counts = require_object(original.get("counts"), "counts")
    counts = {cohort: checked_counts(raw_counts.get(cohort), cohort) for cohort in COHORTS}
    for cohort in COHORTS[1:]:
        for key in COUNT_KEYS:
            if counts[cohort][key] > counts["all"][key]:
                raise ValueError(f"cohort exceeds all: {cohort}.{key}")

    return {
        "corpus_revision": revision.lower(),
        "sha256": public_hashes,
        "counts": counts,
        "method": METHOD,
        "metadata_mapping_audit": {
            "groups": 15, "one_to_one": True, "metadata_sha256": digest(rows_raw)
        },
        "historical_label_count_difference": 58,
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
