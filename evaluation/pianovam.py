"""Audit pinned PianoVAM v1.2 note annotations without redistributing data."""
import argparse
import csv
import hashlib
import io
import urllib.request
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

REVISION = "bf69587774aa67d034664eed8f27fde33d7943ac"
FIELDS = ("onset", "key_offset", "frame_offset", "note", "velocity")


def read(path, labelled, files=None, root=None):
    rows = []
    data = path.read_bytes()
    if files is not None:
        files[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    with io.StringIO(data.decode("utf-8-sig"), newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, [])
        if not header:
            raise ValueError('empty header')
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


def verify_upstream(root, report):
    """Compare audited files with the pinned HTTPS release API inventory."""
    url = ("https://huggingface.co/api/datasets/PianoVAM/PianoVAM_v1/revision/"
           + REVISION + "?blobs=true")
    with urllib.request.urlopen(url, timeout=30) as response:
        manifest = json.load(response)
    verify_manifest(root, report, manifest)


def verify_manifest(root, report, manifest):
    if manifest["sha"] != REVISION:
        raise ValueError("unexpected upstream revision")
    entries = {}
    for item in manifest["siblings"]:
        name = item["rfilename"]
        if name == "metadata.json" or name.startswith(("TSV/", "Fingering/", "Fingering_GT/")) and name.endswith(".tsv"):
            if name in entries:
                raise ValueError("duplicate upstream path")
            entries[name] = item
    if set(entries) != set(report["sha256"]):
        raise ValueError("upstream inventory mismatch")
    for name, item in entries.items():
        data = (root/name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != report["sha256"][name] or len(data) != item["size"]:
            raise ValueError("audit snapshot mismatch: "+name)
        if item.get("lfs"):
            expected = item["lfs"]["sha256"]
            actual = digest
        else:
            expected = item["blobId"]
            actual = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if actual != expected:
            raise ValueError("upstream content mismatch: "+name)


def labelled_segments(aligned):
    """Conservative complete-label windows; never bridge unknown notes.

    Reject an entire onset group if any note lacks a label. A segment
    boundary also discards overlapping notes to avoid truncated occupancy.
    """
    from itertools import groupby
    ordered = sorted(aligned, key=lambda row: row[0])
    stack = []
    blocked_until = Decimal("-Infinity")
    for onset, group in groupby(ordered, key=lambda row: row[0][0]):
        rows = list(group)
        end = max(key[1] for key, _ in rows)
        if any(label is None for _, label in rows):
            blocked_until = max(blocked_until, end)
            while stack and stack[-1][1] > onset:
                removed, _ = stack.pop()
                blocked_until = max(blocked_until, *(key[1] for key, _ in removed))
            if stack:
                yield [row for rows, _ in stack for row in rows]
            stack = []
        elif onset < blocked_until:
            blocked_until = max(blocked_until, end)
        else:
            stack.append((rows, max(end, stack[-1][1]) if stack else end))
    if stack:
        yield [row for rows, _ in stack for row in rows]


def segment_xml(segment):
    """Encode a complete-label window as fixed-hand training MusicXML."""
    import xml.etree.ElementTree as ET
    from predict import score
    pitches = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    if not segment or any(label not in (-5,-4,-3,-2,-1,1,2,3,4,5) for _, label in segment):
        raise ValueError("expected complete signed labels")
    keys = [(str(i), key[0], key[1], pitches[key[3]%12]+str(key[3]//12-1),
             "1" if label < 0 else "0") for i,(key,label) in enumerate(segment)]
    root = ET.fromstring(score(keys))
    for note, (_, label) in zip(root.findall(".//note"), segment):
        technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
        ET.SubElement(technical, "fingering").text = str(abs(label))
    return ET.tostring(root, encoding="utf-8")


def window_metrics(aligned):
    lengths = [len(segment) for segment in labelled_segments(aligned)]
    return dict(notes=len(aligned), labelled=sum(v is not None for _,v in aligned),
                retained=sum(lengths), windows=len(lengths),
                longest=max(lengths, default=0))


def performer_overlap(records, splits):
    """Aggregate metadata identity overlap without exporting performer names."""
    def identities(r):
        return {r[k].strip().casefold() for k in ("P1_name", "P2_name")
                if isinstance(r.get(k), str) and r[k].strip()
                and r[k].strip().casefold() not in ("none", "nan", "n/a", "-")}
    held = set()
    train = set()
    for k, r in records.items():
        if r["split"] in ("valid", "test") or splits[k]["human"]:
            held.update(identities(r))
        if splits[k]["role"] == "train":
            train.update(identities(r))
    counts = Counter()
    for k, r in records.items():
        if splits[k]["role"] != "train":
            continue
        ids = identities(r)
        role = "unknown" if not ids else "overlap" if ids & held else "disjoint"
        counts[role+"_recordings"] += 1
        counts[role+"_labelled"] += splits[k]["labelled"]
    return dict(counts, train_identities=len(train), held_identities=len(held),
                shared_identities=len(train & held))


def audit(root):
    files = {}
    data = (root/"metadata.json").read_bytes()
    metadata = json.loads(data)
    files["metadata.json"] = hashlib.sha256(data).hexdigest()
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
    windows = Counter()
    for k in sorted(source_ids-auto_ids):
        f = root/"TSV"/(k+".tsv")
        notes = read(f, False, files, root)
        align(notes, [], subset=True)
        splits[k] = {"official": records[k]["split"], "role": "missing_auto", "human": False, "notes": len(notes), "labelled": 0, "reasons": ["missing_auto"]}
        counts["missing_auto_recordings"] += 1
        counts["missing_auto_notes"] += len(notes)
    for p in sorted((root/"Fingering").glob("*.tsv")):
        r = records[p.stem]
        source = root/"TSV"/p.name
        notes = read(source, False, files, root)
        aligned = align(notes, read(p, True, files, root))
        reasons = []
        if r["split"] != "train":
            reasons.append("official_non_train")
        if composition(r) in held:
            reasons.append("held_composition")
        if r["performance_method"] != "Solo":
            reasons.append("non_solo")
        split = "excluded" if reasons else "train"
        splits[p.stem] = {"official": r["split"], "role": split, "reasons": reasons, "human": p.stem in gt, "notes": len(aligned), "labelled": sum(v is not None for _,v in aligned)}
        if split == "train":
            metrics = window_metrics(aligned)
            splits[p.stem]["windows"] = metrics
            for key in ("notes", "labelled", "retained", "windows"):
                windows[key] += metrics[key]
            windows["longest"] = max(windows["longest"], metrics["longest"])
        counts[split+"_recordings"] += 1
        counts[split+"_notes"] += len(aligned)
        counts[split+"_labelled"] += sum(v is not None for _,v in aligned)
        if p.stem in gt:
            f = root/"Fingering_GT"/p.name
            human = read(f, True, files, root)
            align(notes, human, subset=True)
            auto = dict(aligned)
            counts["human_labelled"] += sum(v is not None for _,v in human)
            counts["human_auto_covered"] += sum(v is not None and auto[k] is not None for k,v in human)
            counts["human_auto_correct"] += sum(v is not None and auto[k] == v for k,v in human)
    if not counts["train_labelled"]:
        raise ValueError("empty labelled training cohort")
    return dict(training_windows=dict(windows), performer_overlap=performer_overlap(records, splits), splits=splits, expected_revision=REVISION, provenance_verified=False, inventory_verification="count-only", missing_auto=sorted(source_ids-auto_ids), license="CC-BY-NC-4.0", counts=dict(counts), sha256=files)


def export_training(root, dest):
    """Export verified training windows only to a new private directory."""
    report = audit(root)
    verify_upstream(root, report)
    if not report["training_windows"]["retained"]:
        raise ValueError("no retained training notes")
    import tempfile
    import os
    dest = dest.resolve()
    if dest.exists() or any((parent/".git").exists() for parent in (dest, *dest.parents)):
        raise ValueError("destination exists or is inside Git worktree")
    # A private staging directory protects incomplete exports on POSIX.
    # Windows inherits ACLs from the parent; caller must secure that parent.
    with tempfile.TemporaryDirectory(prefix=".pianovam-", dir=dest.parent) as tmp:
        stage = Path(tmp)/"export"
        stage.mkdir(mode=0o700)
        result = _export_windows(root, stage, report)
        # Reserve destination exclusively; never replace an existing directory.
        dest.mkdir(mode=0o700)
        published = []
        try:
            for path in stage.iterdir():
                if path.name != "manifest.json":
                    os.rename(path, dest/path.name)
                    published.append(dest/path.name)
            os.rename(stage/"manifest.json", dest/"manifest.json")
        except BaseException:
            for path in published:
                path.unlink()
            dest.rmdir()
            raise
        return result


def _export_windows(root, dest, report):
    exported = []
    for k, entry in sorted(report["splits"].items()):
        if entry["role"] != "train":
            continue
        hashes = {}
        notes = read(root/"TSV"/(k+".tsv"), False, hashes, root)
        labels = read(root/"Fingering"/(k+".tsv"), True, hashes, root)
        if any(report["sha256"][name] != digest for name,digest in hashes.items()):
            raise ValueError("source changed after audit")
        for segment in labelled_segments(align(notes, labels)):
            name = f"window-{len(exported):06d}.xml"
            data = segment_xml(segment)
            with (dest/name).open("xb") as stream:
                stream.write(data)
            exported.append(dict(file=name, recording=k, notes=len(segment),
                                 sha256=hashlib.sha256(data).hexdigest()))
    if sum(x["notes"] for x in exported) != report["training_windows"]["retained"]:
        raise ValueError("export retention mismatch")
    if len(exported) != report["training_windows"]["windows"] or max(x["notes"] for x in exported) != report["training_windows"]["longest"]:
        raise ValueError("export window count or longest mismatch")
    result = dict(revision=REVISION, windows=exported, counts=report["training_windows"],
                  source_sha256=report["sha256"], license=report["license"])
    (dest/"manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-upstream", action="store_true")
    parser.add_argument("--export-training", type=Path)
    args = parser.parse_args()
    if args.export_training is not None:
        print(json.dumps(export_training(args.root, args.export_training)["counts"], indent=2))
        raise SystemExit(0)
    report = audit(args.root)
    if args.verify_upstream:
        verify_upstream(args.root, report)
        report["inventory_verification"] = "pinned-upstream-api"
        report["provenance_verified"] = True
    print(json.dumps(report, indent=2))
