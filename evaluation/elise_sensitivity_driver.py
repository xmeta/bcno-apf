"""Research-only corpus sensitivity; integer microseconds, not historical float matching."""
import argparse
import hashlib
import json
import os
import zipfile
import tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from elise_compare import FPS, elise_labels, for_elise
from elise_matching_sensitivity import aggregate_sensitivity

MAX_FILE = 16 * 1024 * 1024
MAX_EXPANDED = 32 * 1024 * 1024
MAX_FRAMES = 200_000
MAX_JOBS = 2
MAX_METADATA = 1024 * 1024


def digest(path, limit):
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise ValueError("input size limit exceeded")
            h.update(chunk)
    return h.hexdigest()


def metadata(path):
    with path.open("rb") as f:
        raw = f.read(MAX_METADATA + 1)
    if len(raw) > MAX_METADATA:
        raise ValueError("metadata size limit exceeded")
    return raw


def publish(path, result):
    # Same-directory hard link provides atomic no-overwrite publication.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink()


def piece(task):
    root, number, bounds, expected = task
    source = root/f"{number}.npz"
    if digest(source, MAX_FILE) != expected:
        raise ValueError("input changed before processing")
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 7 or sum(e.file_size for e in entries) > MAX_EXPANDED:
            raise ValueError("expanded input size limit exceeded")
    tips, valid, down = elise_labels.load(source)
    if max(len(tips), len(down)) > MAX_FRAMES:
        raise ValueError("frame limit exceeded")
    with np.load(source, allow_pickle=False) as data:
        midi = data["midi"].tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        # for_elise.py reads whole hands; it uses the fingertips alone.
        joints = np.zeros((2, len(tips), 21, 3), "f4")
        joints[:, :, for_elise.TIPS] = np.moveaxis(tips, 1, 0) / 1e4
        np.savez(Path(tmp)/f"{number}.npz", left=joints[0], right=joints[1])
        (Path(tmp)/f"{number}.mid").write_bytes(midi)
        _, theirs = for_elise.label_piece((Path(tmp), str(number)))
    frames = min(len(tips), len(down))  # some recordings have one more frame of keys
    mine = elise_labels.label(tips[:frames], valid[:frames], down[:frames], bounds)
    if digest(source, MAX_FILE) != expected:
        raise ValueError("input changed during processing")
    return number, aggregate_sensitivity(
        [(r[2], round(r[0]*1e6)) for r in theirs],
        [(n["key"]+21, round(n["frame"]/FPS*1e6)) for n in mine])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if not 1 <= args.jobs <= MAX_JOBS or args.out.exists():
        p.error("jobs must be 1 or 2; new output path required")
    raw = {n: metadata(args.compact/f"{n}.json") for n in ("index", "key_bounds")}
    manifest = json.loads(raw["index"])
    if manifest.get("source") != "rcwang/for_elise" or manifest.get("revision") != for_elise.REVISION:
        raise ValueError("unexpected declared corpus source or revision")
    index = sorted(manifest["pieces"], key=lambda r:r["piece_id"])
    if [r["piece_id"] for r in index] != list(range(for_elise.PIECES)):
        raise ValueError("incomplete corpus")
    bounds = np.array(json.loads(raw["key_bounds"])["keys"])*1e4
    names = ("elise_sensitivity_driver.py", "elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py", "elise_matching.py", "elise_matching_sensitivity.py")
    def hashes():
        return {n: hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in names}
    code = hashes()
    totals = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for _, rows in pool.map(piece, ((args.compact,r["piece_id"],bounds,r["sha256"]) for r in index)):
            for row in rows:
                t = row.pop("tolerance_us")
                totals.setdefault(t, Counter()).update(row)
    if code != hashes() or any(metadata(args.compact/f"{n}.json")!=v for n,v in raw.items()):
        raise ValueError("source or metadata changed")
    publish(args.out, {"method":"integer-us research sensitivity; per-recording pitch groups", "pieces":len(index), "declared_corpus_revision":manifest["revision"], "provenance":"self-declared metadata; file hashes checked, upstream identity not authenticated", "sha256":{**code, **{n:hashlib.sha256(v).hexdigest() for n,v in raw.items()}}, "totals":totals})

if __name__ == "__main__":
    main()
