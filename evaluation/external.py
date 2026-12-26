"""Compare BCNO-APF with external fingering systems on PianoVAM human labels.

Every system receives the same labelled windows, hands and note times and no
finger labels. External systems are imported from local clones; no external
code, weights or corpus data is stored in this repository.
"""
import argparse
import hashlib
import io
import json
import multiprocessing
import numbers
import random
import re
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from pianovam import REVISION, align, labelled_segments, read, verify_upstream
from pianovam_human import PITCHES, windows
from predict import score, validated_fingers

CHORD_SECONDS = 0.03
TICKS_PER_QUARTER = 500000  # fixed by predict.score
# The versions behind the numbers in external.md; other versions are refused.
COMMITS = {
    "pianoplayer": "6fb0e2114d7b21f75c0be5208172e1243a57323e",
    "chirality": "cd9c54e0dcdfaf0677690f03978cd23ecd90da22",
    "argnn": "d0d2f433c926be5e89540cbafe38bf43820ad2d2",
}
CHECKPOINTS = {
    "left_ArGNN.pth": "949033ef5f8c0a2223ec9c56ec2682be98c0ddb57cfed6c616962df01191d2cf",
    "left_ArLSTM.pth": "84924210010214cd47ab9177984eedc9979740871f5b3c992c29e01f70259f76",
    "right_ArGNN.pth": "6430b4bbf6670571c92036298c863b69288b11d982a6b0665f1b93a7cc99f441",
    "right_ArLSTM.pth": "87ccafbdf202e75bf937b3c52e78d9000a930f3cab63e08accc6989b504b7c90",
}
RULE_WEIGHTS = "7747fed861a4c0c746bece00a39a90789cd4aab0bb763c01641097046703d49a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_clone(name, root):
    """Refuse a clone that is not exactly the recorded commit."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              capture_output=True, text=True).stdout
    changed = [line for line in git("status", "--porcelain", "-uall").splitlines()
               if "__pycache__/" not in line]
    if git("rev-parse", "HEAD").strip() != COMMITS[name] or changed:
        raise ValueError(f"{name} clone differs from {COMMITS[name]}")


def verify_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path.name} differs from the recorded file")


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


# Broken limits in the current BCNO-APF output: early releases, stretched pairs
# and their total excess semitones. Empty for systems that do not report them.
_broken = []
# Hands of the current window that a system declined to solve.
_defaulted = []


def by_hand(notes, solve):
    """Solve each hand in onset then pitch order; return signed fingers.

    A solver may return None for a hand it cannot handle. That hand gets the
    middle finger throughout and is counted separately in the report.
    """
    out = [None] * len(notes)
    for hand in (0, 1):
        order = sorted((i for i, n in enumerate(notes) if n[3] == hand),
                       key=lambda i: (notes[i][0], notes[i][2]))
        if not order:
            continue
        fingers = solve([notes[i] for i in order], hand)
        if fingers is None:
            _defaulted.append(hand)
            fingers = [3] * len(order)
        if len(fingers) != len(order) or any(f not in (1, 2, 3, 4, 5) for f in fingers):
            raise ValueError("invalid prediction")
        for i, f in zip(order, fingers):
            out[i] = -f if hand else f
    return out


def name(midi):
    return PITCHES[midi % 12] + str(midi // 12 - 1)


def without_fingering(root):
    """Legacy flattened comparison; BCNO evaluation uses validated_fingers."""
    for note in root.findall(".//note"):
        for notations in note.findall("notations"):
            note.remove(notations)
    return [(e.tag, sorted(e.attrib.items()), (e.text or "").strip()) for e in root.iter()]


def unique(pairs):
    """object_pairs_hook that refuses repeated JSON keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated JSON key")
    return result


def path_breaks(notes, path):
    """Releases and stretches of a path from intervals alone, or None if illegal.

    Written separately from the solver, which it checks.
    notes: (on, off, pitch) sorted by onset and pitch, right hand, fingers 1-5.
    """
    maxima = ((0,10,12,14,15), (0,0,5,7,10), (0,0,0,4,7),
              (0,0,0,0,5), (0,0,0,0,0))
    ends = [n[1] for n in notes]
    released, stretched, sounding = [], [], []
    for i, (on, _, pitch) in enumerate(notes):
        sounding = [j for j in sounding if ends[j] > on]
        for j in sounding:
            step, rise = path[i] - path[j], pitch - notes[j][2]
            lo, hi = sorted((path[i], path[j]))
            low = 2 if (lo, hi) == (2, 5) else 1
            same_order = step * rise > 0
            if notes[j][0] == on:
                if step <= 0:
                    return None
                excess = max(low - rise, rise - maxima[lo-1][hi-1], 0)
                if excess:
                    stretched.append((on, notes[j][2], pitch, excess))
            elif not same_order or not low <= abs(rise) <= maxima[lo-1][hi-1]:
                ends[j] = on
                released.append((notes[j][0], notes[j][2], on))
        sounding.append(i)
    return sorted(released), sorted(stretched)


def broken_limits(text, notes, fingers):
    """Check the relaxation record in an output score against its notes.

    notes are the (onset tick, end tick, pitch, hand) rows that were sent, and
    fingers their unsigned predictions. The record must equal the one recomputed
    from them, so missing, extra and wrong entries all fail. Returns released
    notes, stretched pairs and total excess semitones.
    """
    released, stretched, excess = [], [], 0
    for hand, label in enumerate(("right", "left")):
        # The left hand is mirrored; 124 keeps black keys black.
        def mirror(p):
            return 124 - p if hand else p
        rows = sorted((on, off, mirror(p), f)
                      for (on, off, p, h), f in zip(notes, fingers) if h == hand)
        rows.sort(key=lambda r: (r[0], r[2]))
        breaks = path_breaks([r[:3] for r in rows], [r[3] for r in rows])
        if breaks is None:
            raise ValueError("crossed fingers in a chord")
        known = {(on, p): (off, f) for on, off, p, f in rows}
        for on, p, tick in breaks[0]:
            off, f = known[on, p]
            released.append(dict(hand=label, pitch=mirror(p), finger=f, onset_tick=on,
                                 written_end_tick=off, release_tick=tick))
        for on, low, high, amount in breaks[1]:
            pair = sorted((mirror(p), known[on, p][1]) for p in (low, high))
            stretched.append(dict(hand=label, onset_tick=on, pitches=[p for p, _ in pair],
                                  fingers=[f for _, f in pair], excess_semitones=amount))
            excess += amount

    def canonical(rows):
        # Text comparison, because True == 1 == 1.0 in Python.
        return sorted(json.dumps(r, sort_keys=True) for r in rows)
    marks = re.findall(r"<!--\s*bcno-apf-relaxation(.*?)-->", text, re.DOTALL)
    if not marks and not released and not stretched:
        return 0, 0, 0
    match = re.fullmatch(r"-v1 (\{.*\}) ", marks[0]) if len(marks) == 1 else None
    record = json.loads(match[1], object_pairs_hook=unique) if match else None
    if (not released + stretched or type(record) is not dict
            or set(record) != {"ticks_per_quarter", "released", "stretched"}
            or json.dumps(record["ticks_per_quarter"]) != str(TICKS_PER_QUARTER)
            or type(record["released"]) is not list or type(record["stretched"]) is not list
            or canonical(record["released"]) != canonical(released)
            or canonical(record["stretched"]) != canonical(stretched)):
        raise ValueError("invalid relaxation record")
    return len(released), len(stretched), excess


def bcno(binary, *options):
    def predict(notes):
        keys = [(str(i), round(on, 6), round(off, 6), name(m), str(h))
                for i, (on, off, m, h) in enumerate(notes)]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"in.xml", Path(tmp)/"out.xml"
            expected = score(keys)
            src.write_bytes(expected)
            subprocess.run([str(binary), str(src), str(dst), *map(str, options)],
                           check=True, capture_output=True, timeout=60)
            raw = dst.read_bytes()
            text = raw.decode("utf-8")
            # Keep one output snapshot for structure and independent relaxation
            # verification; never trust a re-read of the solver's input file.
            relaxed = not any(str(option) in ("--strict", "--classic") for option in options)
            marks = validated_fingers(expected, io.BytesIO(raw), allow_relaxation=relaxed)
        origin = min(Decimal(str(k[1])) for k in keys)
        sent = [(*(int((Decimal(str(t)) - origin)*1000000) for t in k[1:3]), n[2], n[3])
                for k, n in zip(keys, notes)]
        _broken[:] = broken_limits(text, sent, [int(m) for m in marks])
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
        # Parts of at most `order` notes have no HMM output.
        return [abs(f) for f in fingers] if fingers else None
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
    torch.set_num_threads(1)  # run() forks, and a forked child hangs on torch's thread pool
    models = {}
    for hand, side in ((0, "right"), (1, "left")):
        if kind == "ArGNN":
            model = seq2seq_model.seq2seq(common.emb_pitch(), seq2seq_model.gnn_encoder(64),
                                          seq2seq_model.AR_decoder(64))
        else:
            model = seq2seq_model.seq2seq(common.only_pitch(), seq2seq_model.lstm_encoder(1),
                                          seq2seq_model.AR_decoder(64))
        checkpoint = root/"models"/f"{side}_{kind}.pth"
        verify_file(checkpoint, CHECKPOINTS[checkpoint.name])
        state = torch.load(checkpoint, map_location="cpu",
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


def check_audit(root, audit):
    """Refuse an audit or local copy that lacks any human or training recording."""
    if audit["expected_revision"] != REVISION:
        raise ValueError("audit is for another release")
    human = {k for k in audit["splits"] if f"Fingering_GT/{k}.tsv" in audit["sha256"]}
    listed = {Path(k).stem for k in audit["sha256"] if k.startswith("Fingering_GT/")}
    train = {k for k, v in audit["splits"].items() if v["role"] == "train"}
    if human != listed or human & train or len(train) != audit["counts"]["train_recordings"]:
        raise ValueError("inconsistent audit")
    needed = [f"{d}/{k}.tsv" for k in human | train for d in ("TSV", "Fingering")]
    needed += [f"Fingering_GT/{k}.tsv" for k in human]
    if {p.stem for p in (root/"Fingering_GT").glob("*.tsv")} != human or any(
            not (root/name).exists() or name not in audit["sha256"] for name in needed):
        raise ValueError("incomplete corpus copy")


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


def valid_finger(finger, hand):
    """An integer (not a bool or float) from 1 to 5, negative for the left hand."""
    return (isinstance(finger, numbers.Integral) and not isinstance(finger, bool)
            and 1 <= (-finger if hand else finger) <= 5)


def attempt(predict, notes):
    """Return fingers or None, failure type or None, wall seconds, defaulted hands."""
    _defaulted.clear()
    _broken.clear()
    start = time.perf_counter()
    try:
        predicted, failure = predict(notes), None
    except (subprocess.SubprocessError, ValueError) as exc:
        predicted, failure = None, type(exc).__name__
    seconds = time.perf_counter() - start
    if predicted is not None and (
            len(predicted) != len(notes)
            or not all(valid_finger(p, n[3]) for p, n in zip(predicted, notes))):
        predicted, failure = None, "InvalidPrediction"
    return predicted, failure, seconds, list(_defaulted)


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


def evaluate(cases, systems, totals, jobs=1):
    """Score cases (recording, segment, targets) against every human label.

    totals maps each recording to its number of human labels, including labels
    outside every window. Those and failed windows count as incorrect.
    """
    if any(len(segment) != len(targets) for _, segment, targets in cases):
        raise ValueError("targets do not match notes")
    recordings = sorted(totals)
    labels = [totals[r] for r in recordings]
    total = sum(labels)
    report = {}
    for label, prepare in (("raw", list), ("grouped_30ms", group_onsets)):
        prepared = [prepare(to_notes(segment)) for _, segment, _ in cases]
        outcomes = iter(run(systems, [(s, n) for s in systems for n in prepared], jobs))
        table = {}
        for system in systems:
            rows, seconds, notes_total = [], 0.0, 0
            for (recording, _, targets), notes in zip(cases, prepared):
                predicted, failure, elapsed, defaulted = next(outcomes)
                seconds += elapsed
                notes_total += len(notes)
                fallback = [(t, p) for t, p, n in zip(targets, predicted or [], notes)
                            if t is not None and n[3] in defaulted]
                rows.append(dict(recording=recording, failure=failure,
                                 defaulted=len(fallback),
                                 defaulted_correct=sum(t == p for t, p in fallback),
                                 labels=sum(t is not None for t in targets),
                                 correct=sum(t is not None and p == t for p, t in
                                             zip(predicted or [None] * len(notes), targets))))
            covered = sum(r["labels"] for r in rows if r["failure"] is None)
            correct = sum(r["correct"] for r in rows)
            table[system] = dict(accuracy=correct / total, correct=correct, covered=covered,
                                 covered_accuracy=correct / covered if covered else None,
                                 defaulted=sum(r["defaulted"] for r in rows),
                                 defaulted_correct=sum(r["defaulted_correct"] for r in rows),
                                 ms_per_1000_notes=1e6 * seconds / notes_total, rows=rows)
        base = table["BEM-1"]["rows"]
        common = [i for i, r in enumerate(base) if r["failure"] is None]
        per = {s: [sum(r["correct"] for r in t["rows"] if r["recording"] == k)
                   for k in recordings] for s, t in table.items()}
        for system, t in table.items():
            n = sum(base[i]["labels"] for i in common)
            t["accuracy_where_bem1_solves"] = (
                sum(t["rows"][i]["correct"] for i in common) / n if n else None)
            t["minus_bem1_ci95"] = bootstrap(per[system], per["BEM-1"], labels)
        report[label] = table
    return report


def fraction(value):
    return "n/a" if value is None else f"{value:.3f}"


def context_model_labels(paths):
    """Generate report labels once, refusing any ambiguous comparison key."""
    seen = set()
    labels = []
    for path in paths:
        strict = "BEM-2 " + path.stem
        relaxed = strict + " relaxed"
        if strict in seen or relaxed in seen:
            raise ValueError("context model comparison names collide; use distinct file stems without strict/relaxed label collisions")
        seen.update((strict, relaxed))
        labels.append((strict, relaxed))
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path, help="pianovam.py report")
    p.add_argument("--verify-upstream", action="store_true",
                   help="compare a full corpus copy with the pinned release (network)")
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context-model", type=Path, action="append", default=[],
                   help="repeatable; file stems and strict/relaxed report labels must be unique")
    p.add_argument("--pianoplayer", type=Path)
    p.add_argument("--chirality", type=Path)
    p.add_argument("--rule-weights", type=Path, help="JSON object of Parncutt rule weights")
    p.add_argument("--argnn", type=Path)
    p.add_argument("--jobs", type=int, default=1, help="parallel workers; use 1 for timing")
    args = p.parse_args()
    # Reject ambiguous report keys before corpus/model reads or evaluation.
    try:
        model_labels = context_model_labels(args.context_model)
    except ValueError as error:
        p.error(str(error))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    if args.verify_upstream:
        verify_upstream(args.root, audit)
    clones = {k: getattr(args, k).resolve() for k in COMMITS if getattr(args, k)}
    for key, root in clones.items():
        verify_clone(key, root)
    if args.rule_weights:
        verify_file(args.rule_weights, RULE_WEIGHTS)
    binary = args.binary.resolve()
    hashes = {p: digest(p) for p in [binary, *args.context_model]}
    cases, totals = [], {}
    for key, notes, auto, human in load(args.root, audit, "human"):
        totals[key] = sum(v is not None for _, v in human)
        cases += [(key, s, t) for s, t in windows(notes, auto, human)]
    systems = {"classic": bcno(binary, "--classic"), "BEM-1": bcno(binary, "--strict"),
               "BEM-1 relaxed": bcno(binary)}
    for path, (strict, relaxed) in zip(args.context_model, model_labels):
        systems[strict] = bcno(binary, "--strict", "--context-model", path.resolve())
        systems[relaxed] = bcno(binary, "--context-model", path.resolve())
    if args.pianoplayer:
        systems["PianoPlayer"] = pianoplayer(clones["pianoplayer"])
    if args.chirality:
        root = clones["chirality"]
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
            systems[kind + " (PIG+ThumbSet)"] = neural(clones["argnn"], kind, 10)
    total = sum(totals.values())
    if total != audit["counts"]["human_labelled"]:
        raise ValueError("human labels differ from the audit")
    results = evaluate(cases, systems, totals, args.jobs)
    if any(digest(p) != h for p, h in hashes.items()):
        raise ValueError("binary or model changed during the run")
    result = dict(protocol="pianovam-human-external-v2", total_labels=total,
                  labels_per_recording=totals, audit_sha256=digest(args.audit),
                  upstream_verified=args.verify_upstream,
                  external_commits={k: COMMITS[k] for k in clones},
                  checkpoint_sha256=CHECKPOINTS if args.argnn else {},
                  rule_weights_sha256=RULE_WEIGHTS if args.rule_weights else None,
                  binary_sha256=hashes[binary],
                  model_sha256={m.stem: hashes[m] for m in args.context_model},
                  results=results)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for label, table in result["results"].items():
        print(label)
        for system, t in table.items():
            print(f"  {system:34} all={t['accuracy']:.3f} covered={t['covered']}/{total} "
                  f"bem1-solved={fraction(t['accuracy_where_bem1_solves'])} "
                  f"diff95=({t['minus_bem1_ci95'][0]:+.3f},{t['minus_bem1_ci95'][1]:+.3f}) "
                  f"defaulted={t['defaulted_correct']}/{t['defaulted']} "
                  f"ms/1k={t['ms_per_1000_notes']:.1f}")


if __name__ == "__main__":
    main()
