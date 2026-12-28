"""Piano scores (PDMX) as lessons in which hand plays a note, for joint_model.py pretrain.

    python evaluation/score_hands.py PDMX.tar.gz|FOLDER PIANOVAM labels.json works.json CANDIDATES OUT.npz [--sky CACHE]

A score on two staves, or with a part for each hand, says for every note which hand is meant: far more notes than anyone has
recorded. The staff is a convention, not an observed hand, so the network learns this first and the
recordings afterwards. The few printed fingers are kept as well.

Left out: what scores.py refuses; hands that nobody could span or that lie the wrong way round;
copies of another score; and every score that shares its melody (third_test.shared) with a recording
of works.json, with a named piece of the SKY-Piano cache, with a MOSA take of that cache, or with one of the scores of CANDIDATES, on which
printed fingering is compared. So one pretrained network serves all folds and the last test.
OUT records what was kept apart; joint_model.py and overall.py refuse a network that kept other
things apart than the run it starts.

Scores have exact times. Each gets its own tempo, small errors of the attacks and other lengths, so
that it looks a little like playing. Output is private, like the scores.
"""
import argparse
import hashlib
import itertools
import json
import tarfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import third_test
import training_record
from scores import Unreadable, read, unpack

FEWEST = 60  # notes
SPAN = 16  # semitones, the widest reach of one hand
WIDE = .02  # share of attacks beyond it in a score that is still used
COPY = .5  # share of a melody already seen in longer scores


def tune(rows):
    """The melody of third_test.py as sorted 64-bit numbers."""
    return np.array(sorted({int.from_bytes(hashlib.blake2b(np.array(v, "i2").tobytes(), digest_size=8).digest(),
                                           "little") for v in third_test.melody(rows)}), "u8")


class Known:
    """Melodies that must not be learned."""
    def __init__(self, tunes):
        tunes = [t for t in tunes if len(t)]
        self.size = np.array([len(t) for t in tunes], int)
        every = np.concatenate(tunes) if tunes else np.zeros(0, "u8")
        owner = np.repeat(np.arange(len(tunes)), self.size)
        order = np.argsort(every, kind="stable")
        self.every, self.owner = every[order], owner[order]

    def share(self, one):
        """Largest share of a melody found in a known one, or of a known one found in it."""
        if not len(one) or not len(self.size):
            return 0.
        low, high = (np.searchsorted(self.every, one, side) for side in ("left", "right"))
        owners = [self.owner[a:b] for a, b in zip(low, high) if b > a]
        if not owners:
            return 0.
        count = np.bincount(np.concatenate(owners), minlength=len(self.size))
        return float(max((count/self.size).max(), count.max()/len(one)))


def unfit(rows):
    """Why the staves of a score cannot stand for two hands, or None."""
    if len(rows) < FEWEST:
        return "short"
    on, pitch, left = (np.array([r[i] for r in rows]) for i in (0, 2, 3))
    if not .1 < left.mean() < .9:
        return "one hand"
    if np.median(pitch[left == 1]) >= np.median(pitch[left == 0]):
        return "hands the wrong way round"
    wide = attacks = 0
    for side in (0, 1):
        _, group = np.unique(on[left == side], return_inverse=True)
        low, high = np.full(group.max() + 1, 128), np.zeros(group.max() + 1, int)
        np.minimum.at(low, group, pitch[left == side])
        np.maximum.at(high, group, pitch[left == side])
        wide, attacks = wide + (high - low > SPAN).sum(), attacks + len(low)
    return "wider than a hand" if wide > WIDE*attacks else None


def played(rows, seed):
    """(notes, 5) float32: the score at some tempo, attacks not quite together; -1 for no finger."""
    rng = np.random.default_rng(seed)
    rows = np.array(rows, float)
    pace = np.exp(rng.uniform(np.log(.6), np.log(1.6)))
    on, length = rows[:, 0]*pace, (rows[:, 1] - rows[:, 0])*pace
    on = np.maximum(0, on + rng.normal(0, .008, len(rows)))
    length = np.maximum(.03, length*rng.uniform(.6, 1.02, len(rows)))
    finger = np.where(rows[:, 4] > 0, rows[:, 4], -1)
    return np.column_stack([on, on + length, rows[:, 2], rows[:, 3], finger]).astype("f4")


KNOWN = None


def begin(known):
    global KNOWN
    KNOWN = known


def one(data):
    """(notes, melody) of a file, or the reason why it is left out."""
    name = hashlib.sha256(data).digest()
    try:
        rows = read(unpack(data), two_parts=True)
    except Unreadable:
        return "unreadable"
    reason = unfit(rows)
    if reason:
        return reason
    melody = tune(rows)
    if not len(melody):
        return "no melody"
    if KNOWN.share(melody) > third_test.SHARED:
        return "a work kept apart"
    return played(rows, int.from_bytes(name[:8], "little")), melody


def files(source):
    """The bytes of every .mxl of a folder or a tar archive."""
    if source.is_dir():
        for path in sorted(source.rglob("*.mxl")):
            yield path.read_bytes()
        return
    with tarfile.open(source, "r|*") as archive:
        for entry in archive:
            if entry.isfile() and entry.name.endswith(".mxl"):
                yield archive.extractfile(entry).read()


def distinct(melodies, sizes):
    """Which scores stay if a score mostly found in longer ones is dropped."""
    order = np.argsort(-np.asarray(sizes), kind="stable")
    every = np.concatenate([melodies[i] for i in order])
    owner = np.repeat(order, [len(melodies[i]) for i in order])
    _, first, back = np.unique(every, return_index=True, return_inverse=True)
    seen = owner[first][back.ravel()] != owner
    share = np.bincount(owner, seen, len(sizes))/np.maximum(1, np.bincount(owner, minlength=len(sizes)))
    return share <= COPY


def ahead(pool, items, count):
    """pool.map that holds only `count` items at a time."""
    waiting = deque()
    for item in items:
        waiting.append(pool.submit(one, item))
        if len(waiting) >= count:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def digest_files(folder):
    """Digest of the scores of a folder, whatever they are called."""
    return training_record.digest(sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*.mxl")))


def main():
    import joint_model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("source", "pianovam", "labels", "works", "candidates", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--sky", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int, help="read only so many files, to try it")
    options = p.parse_args()
    works = json.loads(options.works.read_text(encoding="utf-8"))
    # Everything of the works file, also what is kept for the last test.
    known = list(joint_model.load(options.pianovam, options.labels,
                                  {k: v | dict(train=True) for k, v in works.items()}).values())
    if options.sky:
        import motion_model
        for path, about in motion_model.recordings(options.sky):
            if about["kind"] == "mosa" or about["kind"] == "sky" and not about["piece"].startswith(joint_model.EXERCISE):
                with np.load(path) as z:
                    known.append(z["rows"][:, :5].tolist())
    sky = motion_model.digest(motion_model.manifest(options.sky)) if options.sky else None
    apart = len(known)
    for path in sorted(options.candidates.rglob("*.mxl")):
        try:
            known.append(read(unpack(path.read_bytes()), two_parts=True))
        except Unreadable:
            pass
    if len(known) == apart:
        raise ValueError(f"no scores in {options.candidates}")
    tunes = list(map(tune, known))
    excluded = training_record.digest(sorted(hashlib.sha256(t.tobytes()).hexdigest() for t in tunes))
    print(f"{len(known)} melodies kept apart, {len(known) - apart} of them scores", flush=True)
    kept, reasons = [], Counter()
    with ProcessPoolExecutor(options.jobs, initializer=begin, initargs=(Known(tunes),)) as pool:
        for i, found in enumerate(ahead(pool, itertools.islice(files(options.source), options.limit), 500), 1):
            if isinstance(found, str):
                reasons[found] += 1
            else:
                kept.append(found)
            if i % 10000 == 0:
                print(i, len(kept), dict(reasons), flush=True)
    stay = distinct([m for _, m in kept], [len(r) for r, _ in kept])
    reasons["copy"] = int((~stay).sum())
    rows = [r for (r, _), s in zip(kept, stay) if s]
    about = dict(scores=len(rows), notes=sum(map(len, rows)), left_out=dict(reasons),
                 fingers=int(sum((r[:, 4] > 0).sum() for r in rows)),
                 works=hashlib.sha256(options.works.read_bytes()).hexdigest(),
                 labels=hashlib.sha256(options.labels.read_bytes()).hexdigest(),
                 candidates=digest_files(options.candidates), sky=sky, excluded=excluded)
    np.savez_compressed(options.out, rows=np.concatenate(rows), size=[len(r) for r in rows], about=json.dumps(about))
    print(json.dumps(about), flush=True)


if __name__ == "__main__":
    main()
