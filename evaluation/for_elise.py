"""Finger labels from the hand motion of the FurElise corpus.

FurElise (Wang et al., SIGGRAPH Asia 2024, CC-BY-NC-4.0) has the MIDI and the 3D
hand joints of 153 pieces by 15 pianists. Its authors fitted the hands to the keys
pressed in the MIDI, so the finger on a key can be read from the joints. The corpus
has no finger labels of its own: those made here are derived, not human.

    python evaluation/for_elise.py fetch DEST       # streams 45 GB, keeps about 1 GB
    python evaluation/for_elise.py label DEST       # writes DEST/labels.json

Needs numpy and mido. Keep DEST outside the repository; nothing in it is published.
"""
import argparse
import importlib
import io
import json
import pickle
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REVISION = "ea14b581cbc33d8f2d0aca8e609e3e5c62423e50"
URL = f"https://huggingface.co/datasets/rcwang/for_elise/resolve/{REVISION}/"
SIZE, PIECES = 47013913542, 153
FPS = 59.94
TIPS = (4, 8, 12, 16, 20)
WHITE = .0235  # metres between white keys
# Offset of each key from the A below it, in white keys.
WITHIN = (0, .5, 1, 2, 2.5, 3, 3.5, 4, 5, 5.5, 6, 6.5)
NEAR = CLEAR = .004  # metres: largest miss of the finger, smallest lead over the next
ARRAYS = {("numpy", "ndarray"), ("numpy", "dtype")} | {
    (f"numpy.{core}.{module}", name) for core in ("core", "_core") for module, name in (
        ("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer"))}


class Arrays(pickle.Unpickler):
    """Loads numpy arrays and plain containers only; a pickle can otherwise run code."""
    def find_class(self, module, name):
        if (module, name) not in ARRAYS:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


def get(start, size):
    """Bytes of the archive, retried after network errors."""
    end = min(SIZE, start + size) - 1
    request = urllib.request.Request(URL + "dataset.zip", headers={"Range": f"bytes={start}-{end}"})
    for wait in (1, 2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if len(data) == end - start + 1:
                return data
        except OSError:
            pass
        if wait is None:
            raise OSError("archive could not be read")
        time.sleep(wait)


class Archive(io.RawIOBase):
    """Seekable view of the remote archive, for zipfile to read its directory."""
    def __init__(self):
        self.at, self.start, self.block = 0, 0, b""

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, SIZE)[whence]
        return self.at

    def read(self, size=-1):
        size = min(SIZE - self.at, size if size >= 0 else SIZE)
        if not self.start <= self.at <= self.at + size <= self.start + len(self.block):
            self.start, self.block = self.at, get(self.at, max(size, 1 << 22))
        data = self.block[self.at - self.start:][:size]
        self.at += len(data)
        return data


def member(offset, size, method):
    header = get(offset, 30)
    data = get(offset + 30 + sum(struct.unpack("<HH", header[26:30])), size)
    return zlib.decompress(data, -15) if method == zipfile.ZIP_DEFLATED else data


def fetch_piece(task):
    """Keep the MIDI file and the joints; the meshes are dropped."""
    dest, piece, motion, midi = task
    if (dest/f"{piece}.npz").exists():
        return
    (dest/f"{piece}.mid").write_bytes(member(*midi))
    data = Arrays(io.BytesIO(member(*motion))).load()
    part = dest/f"{piece}.part.npz"
    np.savez(part, **{h: np.asarray(data[h]["joints"], "f4") for h in ("left", "right")})
    part.rename(dest/f"{piece}.npz")


def fetch(dest, jobs=5):
    dest.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL + "metadata.json", timeout=60) as response:
        (dest/"metadata.json").write_bytes(response.read())
    found = {}
    for i in zipfile.ZipFile(Archive()).infolist():
        path = i.filename.split("/")
        if path[0] == "dataset" and path[-1] in ("motion.pkl", "midi.mid"):
            found.setdefault(path[1], {})[path[-1]] = (i.header_offset, i.compress_size, i.compress_type)
    if len(found) != PIECES:
        raise ValueError("unexpected number of pieces")
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(fetch_piece, ((dest, k, v["motion.pkl"], v["midi.mid"])
                                    for k, v in sorted(found.items()))))


def black(p):
    return p % 12 in (1, 3, 6, 8, 10)


def centre(p):
    """Position of a key along the keyboard, in metres from its left end."""
    octave, step = divmod(p - 21, 12)
    return .0126 + WHITE*(7*octave + WITHIN[step])


def read_midi(path):
    """(onset, offset, pitch) in seconds. A key struck again starts a new note."""
    import mido
    now, down, notes = 0, {}, []
    for event in mido.MidiFile(path):
        now += event.time
        if event.type == "note_on" and event.velocity:
            down[event.note] = now
        elif event.type in ("note_on", "note_off") and event.note in down:
            notes.append((down.pop(event.note), now, event.note))
    return sorted(notes)


def misses(notes, tips, along, up):
    """Distance in metres of each of ten fingertips from pressing each note's key.

    Zero means over the key and as low as a pressed one. The median over the first
    0.3 s of the note is used. along and up shift the keyboard.
    """
    result = np.full((len(notes), len(tips[0])), 9., "f4")
    for row, (on, off, p) in zip(result, notes):
        start = round((on + .02)*FPS)
        seen = tips[start:max(start + 1, int(min(off, on + .3)*FPS) + 1)]
        if len(seen):
            x, y, z = np.moveaxis(seen, 2, 0)
            miss = np.maximum(abs(y - centre(p) - along) - (.0055 if black(p) else .010), 0)
            miss += np.maximum(z - up - (.004 if black(p) else -.006), 0)
            if black(p):  # the front of the keyboard has no black keys
                miss += np.maximum(x - .100, 0)
            row[:] = np.median(miss, 0)
    return result


def label_piece(task):
    """Rows (onset, offset, pitch, hand, finger); hand 1 is left, finger 0 unknown."""
    dest, piece = task
    notes = read_midi(dest/f"{piece}.mid")
    joints = np.load(dest/f"{piece}.npz")
    tips = np.stack([joints["left"], joints["right"]], 1)[:, :, TIPS].reshape(-1, 10, 3)
    best = None
    # Recordings differ by a few millimetres; keep the shift that explains most notes.
    for along in (-.004, 0, .004):
        for up in (0, .004, .008):
            found = misses(notes, tips, along, up)
            fit = (found.min(1) < NEAR).mean() - .02*(up > 0) - .02*(along != 0)
            if best is None or fit > best[0]:
                best = fit, found
    order = np.sort(best[1], 1)
    sure = (order[:, 0] < NEAR) & (order[:, 1] - order[:, 0] > CLEAR)
    return piece, [(on, max(off, on + .01), p, int(f < 5), int(f % 5 + 1) if s else 0)
                   for (on, off, p), f, s in zip(notes, best[1].argmin(1), sure)]


def label(dest, jobs=4):
    pieces = sorted(p.stem for p in dest.glob("???.npz"))
    if len(pieces) != PIECES:
        raise ValueError("incomplete corpus copy")
    with ProcessPoolExecutor(jobs) as pool:
        rows = dict(pool.map(label_piece, ((dest, k) for k in pieces)))
    with (dest/"labels.json").open("x", encoding="utf-8") as f:
        json.dump(rows, f)
    count = sum(map(len, rows.values()))
    print(f"{count} notes, {sum(r[4] > 0 for v in rows.values() for r in v)/count:.1%} labelled")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("fetch", "label"))
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    (fetch if args.action == "fetch" else label)(args.dest)
