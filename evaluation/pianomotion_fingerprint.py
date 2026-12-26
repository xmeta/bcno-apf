"""Exact onset-group pitch fingerprints; not proof of composition identity."""
import hashlib
import json


def pitch_fingerprint(notes):
    groups = {}
    for note in notes:
        tick, pitch = note["onset_tick"], note["pitch"]
        if type(tick) is not int or tick < 0:
            raise ValueError("invalid onset tick")
        if type(pitch) is not int or not 0 <= pitch <= 127:
            raise ValueError("invalid MIDI pitch")
        groups.setdefault(tick, set()).add(pitch)
    if not groups:
        raise ValueError("empty note sequence")
    sequence = [sorted(groups[t]) for t in sorted(groups)]
    return hashlib.sha256(json.dumps(sequence, separators=(",", ":")).encode("ascii")).hexdigest()
