"""Research-only corpus sensitivity; integer microseconds, not historical float matching."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from elise_compare import FPS, elise_labels, for_elise
from elise_matching_sensitivity import aggregate_sensitivity

def piece(task):
    root, number, bounds, expected = task
    source = root/f"{number}.npz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("input changed before processing")
    tips, valid, down = elise_labels.load(source)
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
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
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
    if args.jobs < 1 or args.out.exists():
        p.error("positive jobs and new output path required")
    raw = {n: (args.compact/f"{n}.json").read_bytes() for n in ("index", "key_bounds")}
    index = sorted(json.loads(raw["index"])["pieces"], key=lambda r:r["piece_id"])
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
    if code != hashes() or any((args.compact/f"{n}.json").read_bytes()!=v for n,v in raw.items()):
        raise ValueError("source or metadata changed")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"method":"integer-us research sensitivity; per-recording pitch groups", "pieces":len(index), "corpus_revision":for_elise.REVISION, "sha256":{**code, **{n:hashlib.sha256(v).hexdigest() for n,v in raw.items()}}, "totals":totals},f,indent=2)

if __name__ == "__main__":
    main()
