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
    """Match wanted notes to played notes and count what is right.

    Within each key both lists stay in time order: the first of two wanted notes
    never takes a later stroke than the second. Among all such matchings with every
    onset inside its tolerance, take the one with the most matched notes, then the
    most correct notes, then the smallest sum of onset errors. A note is correct if
    its onset, release and speed are all inside their tolerances.
    """
    for note in notes:
        if not all(map(math.isfinite, (note.onset, note.release, note.speed))) \
                or note.release <= note.onset or note.speed <= 0:
            raise ValueError("invalid note")
    wanted = sorted(notes, key=lambda n: (n.onset, n.key))
    played = sorted(played_notes(events), key=lambda n: n[1])
    rows = [{"matched": False, "correct": False} for _ in wanted]
    extra = 0
    for key in {n.key for n in wanted} | {n[0] for n in played}:
        ours = [i for i, n in enumerate(wanted) if n.key == key]
        theirs = [n for n in played if n[0] == key]
        pairs = _best_pairs([wanted[i] for i in ours], theirs, tolerance)
        extra += len(theirs) - len(pairs)
        for i, j in pairs:
            rows[ours[i]] = _compare(wanted[ours[i]], theirs[j], tolerance)
    return {"notes": rows, "wanted": len(rows), "missed": sum(not r["matched"] for r in rows),
            "extra": extra, "correct": sum(r["correct"] for r in rows)}


def _compare(note, played, tolerance):
    _, onset, release, speed = played
    row = {"matched": True, "onset_error": onset - note.onset,
           "release_error": None if release is None else release - note.release,
           "speed_error": speed / note.speed - 1}
    row["correct"] = (row["release_error"] is not None and abs(row["release_error"]) <= tolerance.release
                      and abs(row["speed_error"]) <= tolerance.speed)
    return row


def _best_pairs(wanted, played, tolerance):
    """Order-preserving matching of one key's notes by dynamic programming."""
    # best[i][j]: (matched, correct, -error) and the pairs for the first i and j notes.
    best = [[((0, 0, 0.0), ())] * (len(played) + 1) for _ in range(len(wanted) + 1)]
    for i, note in enumerate(wanted, 1):
        for j, stroke in enumerate(played, 1):
            choices = [best[i - 1][j], best[i][j - 1]]
            if abs(stroke[1] - note.onset) <= tolerance.onset:
                (matched, correct, error), pairs = best[i - 1][j - 1]
                row = _compare(note, stroke, tolerance)
                choices.append(((matched + 1, correct + row["correct"], error - abs(row["onset_error"])),
                                pairs + ((i - 1, j - 1),)))
            best[i][j] = max(choices, key=lambda choice: choice[0])
    return best[-1][-1][1]
