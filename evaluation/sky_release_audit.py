"""Audit SKY-Piano release metadata and pseudo-label inventory without exporting notes.

Usage: python evaluation/sky_release_audit.py SKY_ROOT
The human-labelled pieces are development references, not an untouched test.
Counts of overlapping source intervals are warnings, not duplicate-note counts.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def interval_overlaps(rows):
    """Count later intervals overlapping any earlier interval by >1 ms."""
    groups = defaultdict(list)
    for row in rows:
        if row["start"] is not None:
            groups[row["source"]].append((row["start"], row["end"]))
    overlapping = sources = 0
    for intervals in groups.values():
        end = -math.inf
        count = 0
        for start, stop in sorted(intervals):
            if min(stop, end) - start > .001:
                count += 1
            end = max(end, stop)
        overlapping += count
        sources += bool(count)
    return overlapping, sources


def audit(root):
    rows = []
    paths = set()
    human_people, human_pieces, human_paths = set(), set(), set()
    for meta in read_csv(root / "metadata" / "performances.csv"):
        path = Path(meta["path"])
        if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("data",):
            raise ValueError("unsafe metadata path")
        if path in paths:
            raise ValueError("duplicate metadata path")
        paths.add(path)
        labels = root / path / "fingering_imputed.csv.gz"
        if (labels.parent / "fingering_human.csv.gz").is_file():
            if not meta["participant_id"] or not meta["piece_id"]:
                raise ValueError("human reference without participant/piece ID")
            human_people.add(meta["participant_id"])
            human_pieces.add(meta["piece_id"])
            human_paths.add(path)
        if not labels.is_file():
            continue
        participant, source = meta["participant_id"], meta["source_take"]
        if not participant or not source:
            raise ValueError("missing participant/source")
        raw = "takes" in path.parts
        start, end = meta["take_start_sec"], meta["take_end_sec"]
        if start and end:
            start, end = float(start), float(end)
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError("invalid source interval")
        elif not start and not end and raw:
            start = end = None
        else:
            raise ValueError("missing source interval")
        notes = read_csv(labels)
        tiers = Counter(x["tier"] for x in notes)
        if set(tiers) - {"A", "B", "C"}:
            raise ValueError("unknown tier")
        if len({x["note_idx"] for x in notes}) != len(notes):
            raise ValueError("duplicate note index")
        if any(x["hand"] not in ("L", "R") or x["finger"] not in "12345"
               or len(x["finger"]) != 1 for x in notes):
            raise ValueError("invalid pseudo-label")
        rows.append(dict(participant=participant, source=source, piece=meta["piece_id"],
                         task=meta["task"], start=start, end=end, raw=raw,
                         tiers=tiers, human=(labels.parent / "fingering_human.csv.gz").is_file()))
    inventory = {p.parent.relative_to(root) for p in
                 (root / "data").rglob("fingering_imputed.csv.gz")}
    if inventory - paths:
        raise ValueError("label files absent from performance metadata")
    owners = defaultdict(set)
    for row in rows:
        owners[row["source"]].add(row["participant"])
    if any(len(v) != 1 for v in owners.values()):
        raise ValueError("source reused across participants")
    human_inventory = {p.parent.relative_to(root) for p in
                       (root / "data").rglob("fingering_human.csv.gz")}
    if human_inventory != human_paths:
        raise ValueError("human label files absent from performance metadata")

    def totals(group):
        by_task = defaultdict(Counter)
        for row in group:
            by_task[row["task"]].update(row["tiers"])
        return {task: dict(sorted(counts.items())) for task, counts in sorted(by_task.items())}

    clipped = [r for r in rows if not r["raw"]]
    overlap, overlap_sources = interval_overlaps(clipped)
    return {
        "manifest_sha256": hashlib.sha256((root / "download_manifest.json").read_bytes()).hexdigest(),
        "label_files": len(rows), "source_takes": len(owners),
        "participants": len({r["participant"] for r in rows}),
        "human_files": len(human_paths),
        "human_participants": len(human_people), "human_piece_ids": len(human_pieces),
        "raw_files": len(rows) - len(clipped),
        "raw_clipped_source_overlap": len({r["source"] for r in rows if r["raw"]} &
                                          {r["source"] for r in clipped}),
        "clipped_overlapping_intervals": overlap,
        "clipped_sources_with_overlap": overlap_sources,
        "missing_piece_id": sum(not r["piece"] for r in rows),
        "tiers_by_task": totals(rows),
        "candidate_pool_excluding_human_people_and_exact_pieces": totals(
            r for r in rows if r["participant"] not in human_people and
            r["piece"] and r["piece"] not in human_pieces),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, sort_keys=True))
