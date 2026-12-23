"""Finger labels from the hand motion of the FurElise corpus.

FurElise (Wang et al., SIGGRAPH Asia 2024, CC-BY-NC-4.0) has the MIDI and the 3D
hand joints of 153 pieces by 15 pianists. Its authors fitted the hands to the keys
pressed in the MIDI, so the finger on a key can be read from the joints. The corpus
has no finger labels of its own: those made here are derived, not human.

    python evaluation/for_elise.py fetch DEST       # streams 45 GB, keeps about 1 GB
    python evaluation/for_elise.py label DEST       # writes DEST/labels.json
    python evaluation/for_elise.py audit DEST       # counts finger reuse in labels.json

Needs numpy and mido. Keep DEST outside the repository; nothing in it is published.

Every member read from the archive is bounded in size and checked against the
CRC of the archive's directory. Its SHA-256 is kept beside the converted file in
DEST/NNN.json, and a converted file is reused only when that record still matches
the archive and the file; a copy made before these records existed is fetched
again. `label` refuses a copy whose files do not match their records. Members are
streamed to disk in bounded chunks, and the number of pieces handled at once is set
so that their memory limits fit in MEMORY_BUDGET.

The motion pickle is converted in a separate process with limited memory and time,
and that process accepts numpy arrays only. This is not a security sandbox: the
process has the same files and network as the user. Run `fetch` only on the pinned
revision of the upstream corpus, a source trusted to this extent.

Each note's finger is chosen on its own, so two notes that sound together can get
the same finger of the same hand. `audit` counts such notes. The labels were made
and used this way in the second final test, so they are kept as they are.
"""
import argparse
import hashlib
import importlib
import io
import json
import pickle
import re
import struct
import subprocess
import sys
import tempfile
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
# Bounds on what is read: one member, the zip directory, metadata.json.
MAX_MEMBER = 4 << 30
MAX_DIRECTORY_READ = 64 << 20
MAX_METADATA = 16 << 20
# Limits of the process that unpickles one motion file, and of all pieces at once.
CONVERT_MEMORY, CONVERT_SECONDS = 8 << 30, 1800
MEMORY_BUDGET = 24 << 30
CHUNK = 64 << 20  # bytes of the archive requested, and inflated, at a time
PIECE = re.compile(r"\d{3}")
ARRAYS = {("numpy", "ndarray"), ("numpy", "dtype")} | {
    (f"numpy.{core}.{module}", name) for core in ("core", "_core") for module, name in (
        ("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer"))}


class Arrays(pickle.Unpickler):
    """Loads numpy arrays and plain containers only; a pickle can otherwise run code."""
    def find_class(self, module, name):
        if (module, name) not in ARRAYS:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


def bounded_read(response, limit):
    """At most `limit` bytes of a response; more is an error, not a cut."""
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("response larger than expected")
    return data


def get(start, size):
    """Bytes of the archive, retried after network errors."""
    if not 0 <= start < SIZE or not 0 < size <= MAX_MEMBER:
        raise ValueError("archive range out of bounds")
    end = min(SIZE, start + size) - 1
    request = urllib.request.Request(URL + "dataset.zip", headers={"Range": f"bytes={start}-{end}"})
    for wait in (1, 2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                served = response.headers.get("Content-Range", "")
                if response.status != 206 or served != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("server did not send the requested range")
                data = bounded_read(response, end - start + 1)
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
        if size > MAX_DIRECTORY_READ:
            raise ValueError("directory read too large")
        if not self.start <= self.at <= self.at + size <= self.start + len(self.block):
            self.start, self.block = self.at, get(self.at, max(size, 1 << 22))
        data = self.block[self.at - self.start:][:size]
        self.at += len(data)
        return data


def entry(info):
    """What the archive's directory says of one member, checked for bounds."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{info.filename}: unsupported compression")
    if not 0 < info.compress_size <= MAX_MEMBER or not 0 < info.file_size <= MAX_MEMBER:
        raise ValueError(f"{info.filename}: member too large")
    return dict(offset=info.header_offset, compressed=info.compress_size,
                method=info.compress_type, size=info.file_size, crc=info.CRC)


def inflate(chunks, method, size, crc, out):
    """Write a member's contents to `out` from its compressed `chunks`.

    Refused unless its size and CRC are the directory's. At most CHUNK bytes of
    output are held at a time. Returns the SHA-256 of the contents.
    """
    digest, check, total = hashlib.sha256(), 0, 0
    inflater = zlib.decompressobj(-15) if method == zipfile.ZIP_DEFLATED else None

    def emit(block):
        nonlocal check, total
        total += len(block)
        if total > size:
            raise ValueError("member larger than its directory entry")
        digest.update(block)
        check = zlib.crc32(block, check)
        out.write(block)

    for chunk in chunks:
        if inflater is None:
            emit(chunk)
            continue
        if inflater.eof and chunk:
            raise ValueError("data after the end of the member")
        while True:  # also drains output held back by the CHUNK limit
            block = inflater.decompress(chunk, CHUNK)
            emit(block)
            chunk = inflater.unconsumed_tail
            if not chunk and len(block) < CHUNK:
                break
    if inflater is not None and (not inflater.eof or inflater.unused_data):
        raise ValueError("member is cut short or has trailing data")
    if total != size or check != crc:
        raise ValueError("member does not match its CRC")
    return digest.hexdigest()


def member(m, target):
    """Write the member that `entry` described to `target`; its SHA-256."""
    header = get(m["offset"], 30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("no local header at the member's offset")
    start = m["offset"] + 30 + sum(struct.unpack("<HH", header[26:30]))
    chunks = (get(at, min(CHUNK, start + m["compressed"] - at))
              for at in range(start, start + m["compressed"], CHUNK))
    part = target.with_name(target.name + ".part")
    with part.open("wb") as out:
        found = inflate(chunks, m["method"], m["size"], m["crc"], out)
    part.rename(target)
    return found


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def limits():
    """Run in the converting process before it starts."""
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (CONVERT_MEMORY, CONVERT_MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (CONVERT_SECONDS, CONVERT_SECONDS))


def joints(data):
    """The joint arrays of one motion file, checked for shape and values."""
    found = {}
    for hand in ("left", "right"):
        value = np.asarray(data[hand]["joints"], "f4")
        if value.ndim != 3 or value.shape[1] <= max(TIPS) or value.shape[2] != 3 or not len(value):
            raise ValueError(f"unexpected {hand} joints shape {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{hand} joints are not finite")
        found[hand] = value
    if len(found["left"]) != len(found["right"]):
        raise ValueError("hands have different numbers of frames")
    return found


def convert(source, target):
    """In the limited process: unpickle numpy arrays only, keep the joints."""
    with open(source, "rb") as f:
        data = Arrays(f).load()
    np.savez(target, **joints(data))


def isolated_convert(source, target):
    """Convert the motion pickle at `source` to an npz in a limited child process."""
    source, target = Path(source).resolve(), Path(target).resolve()
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "convert",
                               str(source), str(target)], preexec_fn=limits,
                              timeout=CONVERT_SECONDS + 60, cwd=work, capture_output=True,
                              text=True)
        if done.returncode:
            reason = (done.stderr.strip().splitlines() or ["no message"])[-1]
            raise ValueError(f"motion conversion failed: {reason}")
    with np.load(target, allow_pickle=False) as data:
        if sorted(data.files) != ["left", "right"]:
            raise ValueError("converted file has unexpected arrays")
        joints({h: {"joints": data[h]} for h in ("left", "right")})


def provenance(dest, piece, members):
    """Record of where a piece's files came from; None if they are not as recorded."""
    record = dest/f"{piece}.json"
    try:
        kept = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if kept.get("revision") != REVISION or kept.get("members") != members:
        return None
    files = {f"{piece}.mid": dest/f"{piece}.mid", f"{piece}.npz": dest/f"{piece}.npz"}
    if kept.get("files") != {k: file_sha256(v) if v.exists() else None for k, v in files.items()}:
        return None
    return kept


def fetch_piece(task):
    """Keep the MIDI file and the joints; the meshes are dropped."""
    dest, piece, motion, midi = task
    members = {"motion.pkl": motion, "midi.mid": midi}
    if provenance(dest, piece, members) is not None:
        return
    for stale in (f"{piece}.json", f"{piece}.npz", f"{piece}.mid", f"{piece}.mid.part",
                  f"{piece}.motion.pkl", f"{piece}.motion.pkl.part", f"{piece}.part.npz"):
        (dest/stale).unlink(missing_ok=True)
    raw = dest/f"{piece}.motion.pkl"
    part = dest/f"{piece}.part.npz"
    try:
        digests = {"midi.mid": member(midi, dest/f"{piece}.mid"),
                   "motion.pkl": member(motion, raw)}
        isolated_convert(raw, part)
    finally:
        raw.unlink(missing_ok=True)
    part.rename(dest/f"{piece}.npz")
    files = {name: file_sha256(dest/name) for name in (f"{piece}.mid", f"{piece}.npz")}
    (dest/f"{piece}.json").write_text(json.dumps(dict(
        revision=REVISION, members=members, sha256=digests, files=files), indent=1),
        encoding="utf-8")


def pieces_of(infos):
    """Members of each piece in the archive's directory, with names checked."""
    found = {}
    for i in infos:
        path = i.filename.split("/")
        if path[0] == "dataset" and path[-1] in ("motion.pkl", "midi.mid"):
            if len(path) != 3 or not PIECE.fullmatch(path[1]):
                raise ValueError(f"unexpected member name {i.filename!r}")
            if path[-1] in found.setdefault(path[1], {}):
                raise ValueError(f"member {i.filename!r} appears twice")
            found[path[1]][path[-1]] = entry(i)
    if len(found) != PIECES or any(len(v) != 2 for v in found.values()):
        raise ValueError("unexpected number of pieces")
    return found


def workers(jobs):
    """Pieces handled at once, so that their memory limits fit the budget."""
    return max(1, min(jobs, MEMORY_BUDGET // (CONVERT_MEMORY + 2*CHUNK)))


def fetch(dest, jobs=5):
    dest.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL + "metadata.json", timeout=60) as response:
        metadata = bounded_read(response, MAX_METADATA)
    ids = {f"{r['piece_id']:03d}" for r in json.loads(metadata)}
    found = pieces_of(zipfile.ZipFile(Archive()).infolist())
    if ids != set(found):
        raise ValueError("metadata and archive list different pieces")
    (dest/"metadata.json").write_bytes(metadata)
    with ProcessPoolExecutor(workers(jobs)) as pool:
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


def reused_fingers(rows):
    """Labelled notes whose finger also holds another sounding note of its hand.

    Rows are (onset, offset, pitch, hand, finger). A note counts if, while it
    sounds, another note of the same hand with the same finger also sounds.
    """
    reused = set()
    by_finger = {}
    for i, (on, off, _, hand, finger) in enumerate(rows):
        if finger:
            by_finger.setdefault((hand, finger), []).append((on, off, i))
    for notes in by_finger.values():
        notes.sort()
        latest = None  # (offset, index) of the note that sounds longest so far
        for on, off, i in notes:
            if latest is not None and on < latest[0]:
                reused.update((i, latest[1]))
            if latest is None or off > latest[0]:
                latest = (off, i)
    return len(reused)


def check_copy(dest):
    """Pieces of a complete copy whose files match their provenance records."""
    pieces = sorted(p.stem for p in dest.glob("???.npz"))
    if len(pieces) != PIECES:
        raise ValueError("incomplete corpus copy")
    records = {}
    for piece in pieces:
        kept = json.loads((dest/f"{piece}.json").read_text(encoding="utf-8"))
        if provenance(dest, piece, kept.get("members")) is None:
            raise ValueError(f"piece {piece} does not match its provenance record")
        records[piece] = kept
    return pieces, records


def summary(rows):
    count = sum(map(len, rows.values()))
    labelled = sum(r[4] > 0 for v in rows.values() for r in v)
    reused = sum(reused_fingers(v) for v in rows.values())
    return dict(notes=count, labelled=labelled, reused_finger=reused)


def label(dest, jobs=4):
    pieces, records = check_copy(dest)
    with ProcessPoolExecutor(jobs) as pool:
        rows = dict(pool.map(label_piece, ((dest, k) for k in pieces)))
    with (dest/"labels.json").open("x", encoding="utf-8") as f:
        json.dump(rows, f)
    counts = summary(rows)
    with (dest/"labels.provenance.json").open("x", encoding="utf-8") as f:
        json.dump(dict(revision=REVISION, labels=file_sha256(dest/"labels.json"),
                       pieces=records, **counts), f, indent=1)
    print(f"{counts['notes']} notes, {counts['labelled']/counts['notes']:.1%} labelled, "
          f"{counts['reused_finger']} labelled notes share a finger with a sounding note")


def audit(dest):
    """Count finger reuse in an existing labels.json, without changing it."""
    rows = json.loads((dest/"labels.json").read_text(encoding="utf-8"))
    counts = summary(rows)
    print(json.dumps(dict(labels=file_sha256(dest/"labels.json"), **counts,
                          by_piece={k: reused_fingers(v) for k, v in sorted(rows.items())})))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("fetch", "label", "audit", "convert"))
    p.add_argument("dest", type=Path)
    p.add_argument("target", type=Path, nargs="?", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.action == "convert":  # the limited child of isolated_convert
        convert(args.dest, args.target)
    else:
        {"fetch": fetch, "label": label, "audit": audit}[args.action](args.dest)
