"""Compare BCNO-APF with external fingering systems on PianoVAM human labels.

Every system receives the same labelled windows, hands and note times and no
finger labels. External systems are imported from local clones; no external
code, weights or corpus data is stored in this repository.
"""
import argparse
import hashlib
import json
import multiprocessing
import random
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

from pianovam import align, labelled_segments, read
from pianovam_human import PITCHES, windows
from predict import score

CHORD_SECONDS = 0.03


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_notes(segment):
    """Rows (onset, offset, midi, hand) with hand 0 right and 1 left."""
    return [(float(k[0]), float(k[1]), k[3], int(v < 0)) for k, v in segment]


def group_onsets(notes, width=CHORD_SECONDS):
    """Snap same-hand onsets within width of a group's first onset to it."""
    result = list(notes)
    for hand in (0, 1):
        start = None
        for i in sorted((i for i, n in enumerate(notes) if n[3] == hand),
                        key=lambda i: notes[i][0]):
            on, off, midi, _ = notes[i]
            if start is None or on - start >= width:
                start = on
            result[i] = (start, off, midi, hand)
    return result


def by_hand(notes, solve):
    """Solve each hand in onset then pitch order; return signed fingers."""
    out = [None] * len(notes)
    for hand in (0, 1):
        order = sorted((i for i, n in enumerate(notes) if n[3] == hand),
                       key=lambda i: (notes[i][0], notes[i][2]))
        if not order:
            continue
        fingers = solve([notes[i] for i in order], hand)
        if len(fingers) != len(order) or any(f not in (1, 2, 3, 4, 5) for f in fingers):
            raise ValueError("invalid prediction")
        for i, f in zip(order, fingers):
            out[i] = -f if hand else f
    return out


def name(midi):
    return PITCHES[midi % 12] + str(midi // 12 - 1)


def bcno(binary, *options):
    def predict(notes):
        keys = [(str(i), round(on, 6), round(off, 6), name(m), str(h))
                for i, (on, off, m, h) in enumerate(notes)]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"in.xml", Path(tmp)/"out.xml"
            src.write_bytes(score(keys))
            subprocess.run([str(binary), str(src), str(dst), *map(str, options)],
                           check=True, capture_output=True, timeout=60)
            marks = [n.findtext("notations/technical/fingering")
                     for n in ET.parse(dst).findall(".//note")]
        if len(marks) != len(notes) or any(m not in ("1", "2", "3", "4", "5") for m in marks):
            raise ValueError("invalid prediction")
        return [int(m) * (-1 if n[3] else 1) for m, n in zip(marks, notes)]
    return predict


def pianoplayer(root):
    sys.path.insert(0, str(root))
    from pianoplayer.hand import Hand
    from pianoplayer.scorereader import reader_pretty_midi

    def solve(notes, hand):
        rows = [SimpleNamespace(start=on, end=off, pitch=m) for on, off, m, _ in notes]
        seq = reader_pretty_midi(SimpleNamespace(notes=rows))
        solver = Hand(seq, side="left" if hand else "right", size="M")
        solver.verbose = False
        solver.generate()
        return [int(n.fingering) for n in seq]
    return lambda notes: by_hand(notes, solve)


def pig_rows(PIGNote, notes, fingers=None):
    return [PIGNote(str(i), on, off, name(m), 64, 64, h,
                    str(fingers[i]) if fingers else ("-1" if h else "1"))
            for i, (on, off, m, h) in enumerate(notes)]


def chirality_hmm(root, order, training):
    sys.path.insert(0, str(root/"src"))
    from chirality.hmm.model import FingeringHMM
    from chirality.hmm.pig import PIGNote
    pieces = []
    for segment in training:
        rows = sorted(zip(to_notes(segment), (v for _, v in segment)),
                      key=lambda r: (r[0][0], r[0][2]))
        pieces.append(pig_rows(PIGNote, [r[0] for r in rows], [r[1] for r in rows]))
    model = FingeringHMM(order).fit(pieces)

    def solve(notes, hand):
        fingers = model.decode_hand(pig_rows(PIGNote, notes), hand)
        # Parts shorter than the model order have no HMM output.
        return [abs(f) for f in fingers] if fingers else [3] * len(notes)
    return lambda notes: by_hand(notes, solve)


def chirality_rules(root, weights=None):
    sys.path.insert(0, str(root/"src"))
    import numpy as np
    from chirality.hmm.pig import midi_to_lattice
    from chirality.rules.parncutt97 import RULE_KEYS
    from chirality.rules.weight_learning import piece_features, solve_weighted
    w = np.array([1.0 if weights is None else weights[k] for k in RULE_KEYS])

    def solve(notes, hand):
        keys = [(c, bool(b)) for c, b in (midi_to_lattice(n[2]) for n in notes)]
        return solve_weighted(piece_features(keys, hand + 1), w)
    return lambda notes: by_hand(notes, solve)


def neural(root, kind, beam):
    """Published ArGNN / ArLSTM checkpoints; left hand is keyboard-mirrored."""
    sys.path.insert(0, str(root))
    import torch
    from nns import common, seq2seq_model
    from nns.GGCN import edges_to_matrix
    models = {}
    for hand, side in ((0, "right"), (1, "left")):
        if kind == "ArGNN":
            model = seq2seq_model.seq2seq(common.emb_pitch(), seq2seq_model.gnn_encoder(64),
                                          seq2seq_model.AR_decoder(64))
        else:
            model = seq2seq_model.seq2seq(common.only_pitch(), seq2seq_model.lstm_encoder(1),
                                          seq2seq_model.AR_decoder(64))
        state = torch.load(root/"models"/f"{side}_{kind}.pth", map_location="cpu",
                           weights_only=False)["model_state_dict"]
        model.load_state_dict(state)
        models[hand] = model.eval()

    def solve(notes, hand):
        pitch = [n[2] for n in notes]
        if hand:  # upstream first_note_symmetric maps every pitch p to 112 - p
            pitch = [112 - p for p in pitch]
        onsets = sorted({n[0] for n in notes})
        following = dict(zip(onsets, onsets[1:]))
        edges = [(i, j, "next" if b[0] != a[0] else "onset")
                 for i, a in enumerate(notes) for j, b in enumerate(notes)
                 if i != j and (b[0] == a[0] or b[0] == following.get(a[0]))]
        n = len(notes)
        if not edges:
            matrix = torch.zeros((4, n, n))
            matrix[2] = torch.eye(n)
        else:
            matrix = edges_to_matrix(edges, n)
        x = torch.tensor([[p / 127] for p in pitch]).unsqueeze(0).float()
        zero = torch.zeros_like(x)
        with torch.no_grad():
            best = models[hand].decode_with_beam(x, zero, zero, torch.IntTensor([n]),
                                                 matrix.unsqueeze(0), beam_k=beam)[0]
        return [f + 1 for f in best]
    return lambda notes: by_hand(notes, solve)


def bootstrap(correct, base, labels, draws=10000, seed=42):
    """Paired recording resamples of the label-weighted accuracy difference."""
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        picks = [rng.randrange(len(labels)) for _ in labels]
        values.append(sum(correct[i] - base[i] for i in picks) / sum(labels[i] for i in picks))
    values.sort()
    return values[int(0.025 * draws)], values[int(0.975 * draws) - 1]


def load(root, audit, role):
    """Read recordings after checking each file against the audit hashes."""
    for key, entry in sorted(audit["splits"].items()):
        gt = root/"Fingering_GT"/(key + ".tsv")
        if (entry["role"] == "train") != (role == "train") or (role == "human" and not gt.exists()):
            continue
        files = {}
        notes = read(root/"TSV"/(key + ".tsv"), False, files, root)
        auto = read(root/"Fingering"/(key + ".tsv"), True, files, root)
        human = read(gt, True, files, root) if role == "human" else None
        if any(audit["sha256"][k] != v for k, v in files.items()):
            raise ValueError("input differs from audit: " + key)
        yield key, notes, auto, human


def attempt(predict, notes):
    """Return fingers or None, the failure type or None, and wall seconds."""
    start = time.perf_counter()
    try:
        predicted, failure = predict(notes), None
    except (subprocess.SubprocessError, ValueError) as exc:
        predicted, failure = None, type(exc).__name__
    return predicted, failure, time.perf_counter() - start


_systems = {}


def _attempt_named(task):
    return attempt(_systems[task[0]], task[1])


def run(systems, tasks, jobs):
    if jobs == 1:
        return [attempt(systems[s], notes) for s, notes in tasks]
    # Predictors are closures, so workers must inherit them by forking.
    _systems.update(systems)
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        return pool.map(_attempt_named, tasks, chunksize=1)


def evaluate(cases, systems, total, jobs=1):
    """cases: (recording, segment, targets). Failures count as incorrect."""
    recordings = sorted({r for r, _, _ in cases})
    report = {}
    for label, prepare in (("raw", list), ("grouped_30ms", group_onsets)):
        prepared = [prepare(to_notes(segment)) for _, segment, _ in cases]
        outcomes = iter(run(systems, [(s, n) for s in systems for n in prepared], jobs))
        table = {}
        for system in systems:
            rows, seconds, notes_total = [], 0.0, 0
            for (recording, _, targets), notes in zip(cases, prepared):
                predicted, failure, elapsed = next(outcomes)
                seconds += elapsed
                notes_total += len(notes)
                rows.append(dict(recording=recording, failure=failure,
                                 labels=sum(t is not None for t in targets),
                                 correct=sum(t is not None and p == t for p, t in
                                             zip(predicted or [None] * len(notes), targets))))
            covered = sum(r["labels"] for r in rows if r["failure"] is None)
            correct = sum(r["correct"] for r in rows)
            table[system] = dict(accuracy=correct / total, correct=correct, covered=covered,
                                 covered_accuracy=correct / covered if covered else None,
                                 ms_per_1000_notes=1e6 * seconds / notes_total, rows=rows)
        base = table["BEM-1"]["rows"]
        common = [i for i, r in enumerate(base) if r["failure"] is None]
        labels = [sum(r["labels"] for r in base if r["recording"] == k) for k in recordings]
        per = {s: [sum(r["correct"] for r in t["rows"] if r["recording"] == k)
                   for k in recordings] for s, t in table.items()}
        for system, t in table.items():
            n = sum(base[i]["labels"] for i in common)
            t["accuracy_where_bem1_solves"] = (
                sum(t["rows"][i]["correct"] for i in common) / n if n else None)
            t["minus_bem1_ci95"] = bootstrap(per[system], per["BEM-1"], labels)
        report[label] = table
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path, help="pianovam.py report verified against upstream")
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context-model", type=Path, action="append", default=[])
    p.add_argument("--pianoplayer", type=Path)
    p.add_argument("--chirality", type=Path)
    p.add_argument("--rule-weights", type=Path, help="JSON object of Parncutt rule weights")
    p.add_argument("--argnn", type=Path)
    p.add_argument("--jobs", type=int, default=1, help="parallel workers; use 1 for timing")
    args = p.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    binary = args.binary.resolve()
    cases, total = [], 0
    for key, notes, auto, human in load(args.root, audit, "human"):
        total += sum(v is not None for _, v in human)
        cases += [(key, s, t) for s, t in windows(notes, auto, human)]
    systems = {"classic": bcno(binary, "--classic"), "BEM-1": bcno(binary, "--strict"),
               "BEM-1 relaxed": bcno(binary)}
    for path in args.context_model:
        systems["BEM-2 " + path.stem] = bcno(binary, "--strict", "--context-model", path.resolve())
        systems[f"BEM-2 {path.stem} relaxed"] = bcno(binary, "--context-model", path.resolve())
    if args.pianoplayer:
        systems["PianoPlayer"] = pianoplayer(args.pianoplayer.resolve())
    if args.chirality:
        root = args.chirality.resolve()
        training = [s for _, notes, auto, _ in load(args.root, audit, "train")
                    for s in labelled_segments(align(notes, auto))]
        for order in (1, 2, 3):
            systems[f"HMM order {order} (PianoVAM-trained)"] = chirality_hmm(root, order, training)
        systems["Parncutt rules, uniform"] = chirality_rules(root)
        if args.rule_weights:
            systems["Parncutt rules, PIG-learned"] = chirality_rules(
                root, json.loads(args.rule_weights.read_text(encoding="utf-8")))
    if args.argnn:
        for kind in ("ArLSTM", "ArGNN"):
            systems[kind + " (PIG+ThumbSet)"] = neural(args.argnn.resolve(), kind, 10)
    result = dict(protocol="pianovam-human-external-v1", total_labels=total,
                  binary_sha256=digest(binary),
                  model_sha256={m.stem: digest(m) for m in args.context_model},
                  results=evaluate(cases, systems, total, args.jobs))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for label, table in result["results"].items():
        print(label)
        for system, t in table.items():
            print(f"  {system:34} all={t['accuracy']:.3f} covered={t['covered']}/{total} "
                  f"bem1-solved={t['accuracy_where_bem1_solves']:.3f} "
                  f"diff95=({t['minus_bem1_ci95'][0]:+.3f},{t['minus_bem1_ci95'][1]:+.3f}) "
                  f"ms/1k={t['ms_per_1000_notes']:.1f}")


if __name__ == "__main__":
    main()
