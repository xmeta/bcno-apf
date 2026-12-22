"""Audit pinned PianoVAM v1.2 note annotations without redistributing data."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

REVISION = "bf69587774aa67d034664eed8f27fde33d7943ac"
FIELDS = ("onset", "key_offset", "frame_offset", "note", "velocity")


def read(path, labelled):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        header[0] = header[0].lstrip("# ")
        if tuple(header) != FIELDS + (("hand", "finger") if labelled else ()):
            raise ValueError("unexpected header")
        for row in reader:
            if len(row) != len(header):
                raise ValueError("unexpected row width")
            a, b, c = map(Decimal, row[:3])
            n, v = map(int, row[3:5])
            if not all(x.is_finite() for x in (a,b,c)) or not 0 <= a < b <= c or not 21 <= n <= 108 or not 0 <= v <= 127:
                raise ValueError("invalid note")
            label = None
            if labelled:
                h, finger = row[5:]
                if h in ("L", "R") and finger in ("1","2","3","4","5"):
                    label = int(finger) * (-1 if h == "L" else 1)
                elif (h, finger) != ("Noinfo", "Noinfo"):
                    raise ValueError("invalid annotation")
            rows.append(((a,b,c,n,v), label))
    if not rows:
        raise ValueError("empty recording")
    return rows


def align(notes, labels, subset=False):
    index = {}
    for key, _ in notes:
        if key in index:
            raise ValueError("ambiguous note identity")
        index[key] = None
    seen = set()
    for key, label in labels:
        if key not in index or key in seen:
            raise ValueError("unaligned or duplicate annotation")
        seen.add(key)
        index[key] = label
    if not subset and len(seen) != len(index):
        raise ValueError("incomplete alignment")
    return [(key, index[key]) for key, _ in notes]


def audit(root):
    metadata = json.loads((root/"metadata.json").read_text(encoding="utf-8"))
    records = {}
    for r in metadata.values():
        k = r["record_time"]
        if k in records or r["split"] not in ("train", "valid", "test", "ext-train", "special(blurry)", "special(4hands)"):
            raise ValueError("duplicate recording or invalid split")
        if not all(isinstance(r[x], str) and r[x].strip() for x in ("record_time", "composer", "piece", "performance_method")):
            raise ValueError("invalid metadata")
        records[k] = r
    source_ids = {p.stem for p in (root/"TSV").glob("*.tsv")}
    auto_ids = {p.stem for p in (root/"Fingering").glob("*.tsv")}
    if not auto_ids or source_ids != set(records) or not auto_ids <= source_ids:
        raise ValueError("invalid or incomplete source inventory")
    if len(source_ids) != 107 or len(auto_ids) != 106:
        raise ValueError("unexpected release inventory")
    def composition(r):
        return tuple(" ".join(r[k].casefold().split()) for k in ("composer","piece"))
    gt = {p.stem for p in (root/"Fingering_GT").glob("*.tsv")}
    if len(gt) != 11 or not gt <= auto_ids:
        raise ValueError("invalid human annotation inventory")
    held = {composition(records[k]) for k in gt}
    held.update(composition(r) for r in records.values() if r["split"] != "train")
    counts = Counter()
    splits = {}
    files = {}
    for k in sorted(source_ids-auto_ids):
        splits[k] = {"official": records[k]["split"], "role": "missing_auto"}
        f = root/"TSV"/(k+".tsv")
        read(f, False)
        files[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    for p in sorted((root/"Fingering").glob("*.tsv")):
        r = records[p.stem]
        source = root/"TSV"/p.name
        notes = read(source, False)
        aligned = align(notes, read(p, True))
        split = "train" if r["split"] == "train" and composition(r) not in held and r["performance_method"] == "Solo" else "excluded"
        splits[p.stem] = {"official": r["split"], "role": split, "human": p.stem in gt, "notes": len(aligned), "labelled": sum(v is not None for _,v in aligned)}
        counts[split+"_recordings"] += 1
        counts[split+"_notes"] += len(aligned)
        counts[split+"_labelled"] += sum(v is not None for _,v in aligned)
        for f in (source,p):
            files[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
        if p.stem in gt:
            f = root/"Fingering_GT"/p.name
            human = read(f, True)
            align(notes, human, subset=True)
            auto = dict(aligned)
            counts["human_labelled"] += sum(v is not None for _,v in human)
            counts["human_auto_covered"] += sum(v is not None and auto[k] is not None for k,v in human)
            counts["human_auto_correct"] += sum(v is not None and auto[k] == v for k,v in human)
            files[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    files["metadata.json"] = hashlib.sha256((root/"metadata.json").read_bytes()).hexdigest()
    if not counts["train_labelled"]:
        raise ValueError("empty labelled training cohort")
    return dict(splits=splits, expected_revision=REVISION, provenance_verified=False, inventory_verification="count-only", missing_auto=sorted(source_ids-auto_ids), license="CC-BY-NC-4.0", counts=dict(counts), sha256=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))
