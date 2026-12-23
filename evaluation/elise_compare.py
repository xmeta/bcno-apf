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


def compare(theirs, mine):
    """Counts over the rows of for_elise.label_piece and the notes of elise_labels.label."""
    presses = defaultdict(list)
    for note in mine:
        presses[note["key"] + 21].append(note)
    count = Counter(notes=len(theirs))
    for onset, _, pitch, left, finger in theirs:
        count["labelled"] += finger > 0
        near = [n for n in presses[pitch] if abs(n["frame"] / FPS - onset) < SAME]
        if not near:
            count["unmatched"] += 1
            continue
        note = min(near, key=lambda n: abs(n["frame"] / FPS - onset))
        presses[pitch].remove(note)
        sure = elise_labels.sure(note)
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
    root, number, bounds = task
    source = root/f"{number}.npz"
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
    by_size = sorted(index, key=lambda row: -row["size"])
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(args.jobs) as pool:
        for number, count in pool.map(
                piece, ((args.compact, row["piece_id"], bounds) for row in by_size)):
            who = pianist(number)
            totals["all"] += count
            totals[f"pianist {who}"] += count
            if number in DEVELOPMENT:
                totals["development"] += count
            if who in TESTED and number != 46:
                totals["second test"] += count
    code = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ("elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py")}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"corpus_revision": for_elise.REVISION,
                   "sha256": {**{k: hashlib.sha256(v).hexdigest() for k, v in read.items()}, **code},
                   "counts": {k: dict(sorted(totals[k].items())) for k in sorted(totals)}}, f, indent=1)


if __name__ == "__main__":
    main()
