"""Compare key events with the notes a score asks for."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Note:
    key: int
    onset: float     # s
    release: float   # s
    speed: float     # m/s of the key front at let-off


@dataclass(frozen=True)
class Tolerance:
    onset: float = 0.02      # s
    release: float = 0.04    # s
    speed: float = 0.3       # share of the wanted speed


def played_notes(events):
    """Join onset and release events into (key, onset, release or None, speed)."""
    notes, open_notes = [], {}
    for event in events:
        if event.kind == "onset":
            open_notes[event.key] = len(notes)
            notes.append([event.key, event.time, None, event.velocity])
        elif event.kind == "release" and event.key in open_notes:
            notes[open_notes.pop(event.key)][2] = event.time
    return [tuple(note) for note in notes]


def evaluate(notes, events, tolerance=Tolerance()):
    """Match every wanted note to at most one played note of the same key.

    Matching goes through the wanted notes in time order and takes the nearest
    unused onset inside the onset tolerance. A note is correct only if its onset,
    release and speed are all inside their tolerances.
    """
    for note in notes:
        if not all(map(math.isfinite, (note.onset, note.release, note.speed))) \
                or note.release <= note.onset or note.speed <= 0:
            raise ValueError("invalid note")
    played = played_notes(events)
    unused, rows = set(range(len(played))), []
    for note in sorted(notes, key=lambda n: (n.onset, n.key)):
        near = [(abs(played[i][1] - note.onset), i) for i in unused
                if played[i][0] == note.key and abs(played[i][1] - note.onset) <= tolerance.onset]
        if not near:
            rows.append({"matched": False, "correct": False})
            continue
        i = min(near)[1]
        unused.remove(i)
        _, onset, release, speed = played[i]
        row = {"matched": True, "onset_error": onset - note.onset,
               "release_error": None if release is None else release - note.release,
               "speed_error": speed / note.speed - 1}
        row["correct"] = (row["release_error"] is not None and abs(row["release_error"]) <= tolerance.release
                          and abs(row["speed_error"]) <= tolerance.speed)
        rows.append(row)
    return {"notes": rows, "wanted": len(rows), "missed": sum(not r["matched"] for r in rows),
            "extra": len(unused), "correct": sum(r["correct"] for r in rows)}
