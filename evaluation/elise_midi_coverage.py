"""Read-only aggregate MIDI event accounting for the historical FürElise reader.

Usage: python evaluation/elise_midi_coverage.py INPUT.mid [MORE.mid ...]
Requires mido for reading user-supplied local files. Outputs counts only, not
paths, notes, times, labels, identifiers or corrected MIDI. Do not regenerate or
modify existing historical labels from these diagnostics.

The pitch-only counters mirror the pairing policy of for_elise.read_midi.
Channel-aware counters use one active start per channel/pitch for comparison.
Neither policy reconstructs repeated or overlapping physical key actions.
"""
import argparse
import json
import math
import os
from contextlib import redirect_stdout, redirect_stderr
from collections import Counter

FIELDS = (
    "starts", "ends", "velocity_zero_ends",
    "out_of_piano_starts", "out_of_piano_ends",
    "pitch_completed", "pitch_same_channel_overwrites",
    "pitch_different_channel_overwrites", "pitch_unmatched_ends",
    "pitch_channel_mismatch_ends", "pitch_dangling_starts", "pitch_zero_duration",
    "channel_completed", "channel_overwrites", "channel_unmatched_ends",
    "channel_dangling_starts", "channel_zero_duration",
    "cross_channel_overlap_starts",
)


def count_events(events):
    """Count starts and pairing outcomes; input is a merged timeline of events.

    Overwriting a start loses its identity in that pairing policy. A pitch-only
    channel mismatch means the paired start and end have different channels;
    no assertion about which pairing represents the actual piano is made.
    Cross-channel overlap starts count an independent condition and can overlap
    overwrite counts. Zero duration uses the same accumulated delta-time
    arithmetic as the historical reader. Velocity-zero note-ons are ends.
    """
    counts = Counter({key: 0 for key in FIELDS})
    pitch_down = {}  # pitch -> (channel, start)
    channel_down = {}  # (channel, pitch) -> start
    now = 0
    for event in events:
        delta = event.time
        try:
            valid = type(delta) in (int, float) and math.isfinite(delta) and delta >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("invalid event delta time")
        now += delta
        try:
            finite = math.isfinite(now)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("invalid accumulated event time")
        if event.type not in ("note_on", "note_off"):
            continue
        pitch, channel, velocity = event.note, event.channel, event.velocity
        if (type(pitch) is not int or not 0 <= pitch <= 127
                or type(channel) is not int or not 0 <= channel <= 15
                or type(velocity) is not int or not 0 <= velocity <= 127):
            raise ValueError("invalid note event")
        key = channel, pitch
        if event.type == "note_on" and velocity:
            counts["starts"] += 1
            counts["out_of_piano_starts"] += int(not 21 <= pitch <= 108)
            if pitch in pitch_down:
                old_channel, _ = pitch_down[pitch]
                counts["pitch_same_channel_overwrites" if old_channel == channel
                       else "pitch_different_channel_overwrites"] += 1
            pitch_down[pitch] = channel, now
            if key in channel_down:
                counts["channel_overwrites"] += 1
            if any((other, pitch) in channel_down for other in range(16)
                   if other != channel):
                counts["cross_channel_overlap_starts"] += 1
            channel_down[key] = now
        else:
            counts["ends"] += 1
            counts["velocity_zero_ends"] += int(event.type == "note_on")
            counts["out_of_piano_ends"] += int(not 21 <= pitch <= 108)
            if pitch in pitch_down:
                paired_channel, start = pitch_down.pop(pitch)
                counts["pitch_completed"] += 1
                counts["pitch_zero_duration"] += int(now == start)
                counts["pitch_channel_mismatch_ends"] += int(channel != paired_channel)
            else:
                counts["pitch_unmatched_ends"] += 1
            if key in channel_down:
                start = channel_down.pop(key)
                counts["channel_completed"] += 1
                counts["channel_zero_duration"] += int(now == start)
            else:
                counts["channel_unmatched_ends"] += 1
    counts["pitch_dangling_starts"] = len(pitch_down)
    counts["channel_dangling_starts"] = len(channel_down)
    return dict(counts)


def count_files(paths):
    """Read only explicit paths; return aggregate counts, never per-file data."""
    import mido
    totals = Counter({key: 0 for key in FIELDS})
    files = 0
    for path in paths:
        counts = count_events(mido.MidiFile(path))
        totals.update(counts)
        files += 1
    if not files:
        raise ValueError("no input files")
    return dict(protocol="elise-midi-event-coverage-v1", files=files, counts=dict(totals))


class AggregateParser(argparse.ArgumentParser):
    def error(self, message):
        # Do not echo command-line tokens, which may contain private paths.
        self.exit(2, "invalid arguments; supply explicit paths (use --help)\n")


def main():
    parser = AggregateParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    try:
        # Suppress Python-level reader diagnostics (which may contain input
        # details). This is not a sandbox for a malicious reader implementation.
        with open(os.devnull, "w", encoding="utf8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = count_files(args.paths)
    except Exception:
        # Reader exceptions may include private path or note-level detail.
        # The CLI publishes either the complete aggregate or a safe error.
        parser.exit(1, "MIDI coverage failed; no aggregate published.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
