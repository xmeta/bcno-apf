"""Verify original training XML against the pinned PianoVAM source."""
import argparse
import hashlib
import json
from pathlib import Path
from pianovam import audit, verify_upstream, read, align, labelled_segments, segment_xml, REVISION


def verify_windows(root, directory, report, manifest):
    if manifest["revision"] != REVISION or manifest["counts"] != report["training_windows"]:
        raise ValueError("manifest revision or counts mismatch")
    if manifest.get("source_sha256") != report["sha256"] or manifest.get("license") != report["license"]:
        raise ValueError("manifest source hashes or license mismatch")
    rows = manifest["windows"]
    index = 0
    for recording, entry in sorted(report["splits"].items()):
        if entry["role"] != "train":
            continue
        hashes = {}
        notes = read(root/"TSV"/(recording+".tsv"), False, hashes, root)
        labels = read(root/"Fingering"/(recording+".tsv"), True, hashes, root)
        if any(report["sha256"][k] != v for k,v in hashes.items()):
            raise ValueError("source changed after audit")
        for segment in labelled_segments(align(notes, labels)):
            name = f"window-{index:06d}.xml"
            data = segment_xml(segment)
            expected = dict(file=name, recording=recording, notes=len(segment),
                            sha256=hashlib.sha256(data).hexdigest())
            if index >= len(rows) or rows[index] != expected:
                raise ValueError("manifest window mismatch")
            if (directory/name).read_bytes() != data:
                raise ValueError("export bytes mismatch")
            index += 1
    if index != len(rows) or index != report["training_windows"]["windows"]:
        raise ValueError("window count mismatch")
    if {p.name for p in directory.glob("*.xml")} != {r["file"] for r in rows}:
        raise ValueError("XML inventory mismatch")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    verify_upstream(args.root, report)
    raw = (args.directory/"manifest.json").read_bytes()
    count = verify_windows(args.root, args.directory, report, json.loads(raw))
    print(json.dumps(dict(revision=REVISION, verified_windows=count,
                          manifest_sha256=hashlib.sha256(raw).hexdigest())))


if __name__ == "__main__":
    main()
