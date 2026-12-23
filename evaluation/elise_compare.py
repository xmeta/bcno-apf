"""Compare two ways of reading fingers from FürElise motion: for_elise.py and
elise_labels.py. Both see the same fingertips, so this checks the rule that turns
motion into labels. It does not check the motion, and gives no accuracy.

    python evaluation/elise_compare.py COMPACT out.json

COMPACT holds the private compact copy: NNN.npz, key_bounds.json and index.json.
Needs numpy and mido. The output has counts per pianist number, without names.
"""
import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import elise_labels
import for_elise

FPS = 60000 / 1001
SAME = .05  # seconds: largest difference between the two onsets of one press
DEVELOPMENT = (5, 81, 146, 147, 148)  # the constants of elise_labels.py were set on these
TESTED = (6, 12, 13, 14)  # pianists of the second final test, without piece 46
# Last piece of each pianist, 0 to 14, in the corpus list.
LAST = (14, 22, 29, 33, 35, 45, 67, 78, 95, 103, 104, 121, 132, 145, 152)


def pianist(piece):
    return next(i for i, last in enumerate(LAST) if piece <= last)


def match(theirs, mine):
    """Maximum-cardinality ordered matching per pitch with strict tolerance."""
    groups = defaultdict(list)
    presses = defaultdict(list)
    for i, row in enumerate(theirs):
        groups[row[2]].append((row[0], i))
    for j, note in enumerate(mine):
        presses[note["key"] + 21].append((note["frame"] / FPS, j))
    for pitch, rows in groups.items():
        rows.sort()
        candidates = sorted(presses[pitch])
        i = j = 0
        while i < len(rows) and j < len(candidates):
            t, left = rows[i]
            u, right = candidates[j]
            if abs(t-u) < SAME:
                yield left, right
                i += 1
                j += 1
            elif t < u:
                i += 1
            else:
                j += 1


def compare(theirs, mine):
    """Conditional agreement of regenerated proxies, not historical labels."""
    pairs = list(match(theirs, mine))
    count = Counter(notes=len(theirs), labelled=sum(r[4]>0 for r in theirs),
                    unmatched=len(theirs)-len(pairs), presses=len(mine),
                    unmatched_presses=len(mine)-len(pairs), matched=len(pairs))
    for i, j in pairs:
        onset, _, pitch, left, finger = theirs[i]
        note = mine[j]
        sure = elise_labels.sure(note)
        count["absolute_offset_us"] += round(abs(note["frame"]/FPS-onset)*1e6)
        if not finger:
            count["added"] += sure
        elif note["finger"] is not None:
            same = note["finger"] == (0 if left else 5) + finger - 1
            count["both"] += 1
            count["same"] += same
            count["other_hand"] += note["finger"] // 5 != (0 if left else 1)
            count["sure"] += sure
            count["sure_same"] += sure and same
    return count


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
    return number, compare(theirs, mine)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("compact", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    read = {name: (args.compact/f"{name}.json").read_bytes() for name in ("key_bounds", "index")}
    index = sorted(json.loads(read["index"])["pieces"], key=lambda row: row["piece_id"])
    if [row["piece_id"] for row in index] != list(range(for_elise.PIECES)):
        raise ValueError("incomplete corpus copy")
    for row in index:
        data = (args.compact/f"{row['piece_id']}.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"piece {row['piece_id']} does not match the index")
    bounds = np.array(json.loads(read["key_bounds"])["keys"]) * 1e4
    names = ("elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py")
    def code_hashes():
        return {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                for name in names}
    code = code_hashes()
    by_size = sorted(index, key=lambda row: -row["size"])
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(args.jobs) as pool:
        for number, count in pool.map(
                piece, ((args.compact, row["piece_id"], bounds, row["sha256"]) for row in by_size)):
            who = pianist(number)
            totals["all"] += count
            totals[f"pianist {who}"] += count
            if number in DEVELOPMENT:
                totals["development"] += count
            if who in TESTED and number != 46:
                totals["second test"] += count
    if code != code_hashes() or any((args.compact/f"{name}.json").read_bytes() != value
                                    for name, value in read.items()):
        raise ValueError("code or metadata changed during processing")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"corpus_revision": for_elise.REVISION,
                   "sha256": {**{k: hashlib.sha256(v).hexdigest() for k, v in read.items()}, **code},
                   "counts": {k: dict(sorted(totals[k].items())) for k in sorted(totals)}}, f, indent=1)


if __name__ == "__main__":
    main()
