"""Audit PianoMotion10M split membership and byte-identical MIDI leakage."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

SPLITS = ("train", "valid", "test")


def audit(root):
    splits = {}
    for name in SPLITS:
        rows = [tuple(line.split()) for line in (root / (name + ".txt")).read_text(encoding='utf-8').splitlines()]
        if not rows:
            raise ValueError('empty split')
        if any(len(row) != 2 or any(not x.isascii() or not x.isalnum() for x in row) for row in rows):
            raise ValueError("invalid split row")
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate split row")
        splits[name] = set(rows)
    if sum(map(len, splits.values())) != len(set.union(*splits.values())):
        raise ValueError("record overlap")
    hashes = {}
    with zipfile.ZipFile(root / "midi.zip") as archive:
        names = [i.filename for i in archive.infolist() if not i.is_dir()]
        expected = {f"midi/{a}/{b}.mid" for rows in splits.values() for a,b in rows}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("archive membership mismatch")
        for name, rows in splits.items():
            hashes[name] = {row: hashlib.sha256(archive.read(f"midi/{row[0]}/{row[1]}.mid")).hexdigest() for row in sorted(rows)}
    test = set(hashes["test"].values())
    valid = set(hashes["valid"].values())
    return {
        "counts": {n:len(v) for n,v in splits.items()},
        "identical_hash_overlap": {a+"_"+b:len(set(hashes[a].values()) & set(hashes[b].values())) for a,b in (("train","valid"),("train","test"),("valid","test"))},
        "prospective_excluded_train":sum(h in test or h in valid for h in hashes["train"].values()),
        "prospective_excluded_valid":sum(h in test for h in hashes["valid"].values()),
        "scope":"byte-identical MIDI only; not composition or performer independence",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))
