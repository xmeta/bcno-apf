"""Train a network that tells which hand plays each note, and compare it on folds.

Input is every note of a passage in onset, then pitch order, with the neighbour features
of window_model.encode. A bidirectional LSTM gives the probability that the left hand
plays the note. Only notes with a finger label teach or score a hand; others are context.

    python evaluation/hand_model.py run PIANOVAM LABELS works.json out.json --binary BINARY
    python evaluation/hand_model.py train PIANOVAM LABELS works.json model.hands

`run` compares on folds; `train` fits every recording marked for training and writes the
model that `--hand-model` reads (format BEM-1-hands-v1, src/bem/hands.rs), with a record of
its training next to it (training_record.py).

Folds and works.json are those of encoder_study.py. Every number of `--hand-model` and
`--auto-hands` comes from the hands in the CLI's output. The raw network reads the same
passages at the same millisecond times. The CLI can still differ: it splits impossible
attacks again, repairs MIDI, joins copies of a key, and reads rounded weights. Each fold also trains a network of recurrent_model.py on the same
recordings, which gives both ways their fingers. The folds choose the model, so the
numbers are exploratory. Data and results stay outside the repository. Needs numpy and
torch.
"""
import argparse
import json
import random
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import recurrent_model
import training_record
from encoder_study import folds, interval, load
from recurrent_model import CHORD, read_notes, text, weights
from window_model import INPUTS, encode

CHUNK, BATCH, RATE = 128, 32, 3e-3
PASSAGE = 300  # notes given to the CLI at once
SEARCH = ("--auto-hands", "--beam", "64", "--cross-weight", "20", "--release-on-block")


class HandNetwork(nn.Module):
    def __init__(self, hidden=96, layers=2):
        super().__init__()
        self.inner = nn.Linear(INPUTS, 96)
        self.lstm = nn.LSTM(96, hidden, layers, batch_first=True, bidirectional=True, dropout=.3)
        self.outer = nn.Linear(2*hidden, 1)
        self.drops = nn.ModuleList((nn.Dropout(.2), nn.Dropout(.3)))

    def forward(self, x, mask=None):
        """Log-odds of the left hand. The mask marks real notes, labelled or not."""
        x = read_notes(self.lstm, self.drops[0](torch.relu(self.inner(x))), mask)
        return self.outer(self.drops[1](x))[..., 0]


def dump(models):
    """Text form for the CLI."""
    lstm = models[0].lstm
    return (f"BEM-1-hands-v1\n{len(models)} {lstm.hidden_size} {lstm.num_layers}\n"
            + text(row for m in models for row in weights(m)))


def merged(rows, chord=0):
    """(row numbers, inputs, left hand, known) of all notes of both hands."""
    on, off, pitch, hand, finger = (np.array(v) for v in zip(*rows))
    start, order = on.copy(), np.lexsort((pitch, on))
    if chord:
        first = -np.inf
        for i in order:
            if start[i] - first >= chord:
                first = start[i]
            start[i] = first
        order = np.lexsort((pitch, start))
    a = np.round(start[order]*1e6).astype(int)
    b = np.maximum(np.round(off[order]*1e6).astype(int), a + 1)
    x, _ = encode(list(zip(a, b, pitch[order])))
    return order, x, hand[order].astype("f4"), (finger[order] != 0).astype("f4")


def train(recordings, seed=0, epochs=6, device="cpu"):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    versions = [[merged(rows, chord)[1:] for rows in recordings] for chord in (0, CHORD)]
    model = HandNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=.01)
    total = epochs*(1 + sum(len(y)//CHUNK + 2 for _, y, _ in versions[0])//BATCH)
    done = 0
    for epoch in range(epochs):
        chunks = []
        for item in versions[epoch % 2]:
            size, shift = len(item[1]), rng.randrange(CHUNK)
            cuts = sorted({0, size, *range(min(shift, size), size, CHUNK)})
            chunks += [tuple(v[a:b] for v in item) for a, b in zip(cuts, cuts[1:])
                       if item[2][a:b].any()]
        rng.shuffle(chunks)
        for i in range(0, len(chunks), BATCH):
            group = chunks[i:i + BATCH]
            full = [np.zeros((len(group), CHUNK, *v.shape[1:]), "f4") for v in group[0]]
            for j, item in enumerate(group):
                for into, v in zip(full, item):
                    into[j, :len(v)] = v
            x, y, known = (torch.from_numpy(v).to(device) for v in full)
            sizes = torch.tensor([len(item[1]) for item in group])
            mask = (torch.arange(CHUNK)[None] < sizes[:, None]).to(device)
            for part in optimizer.param_groups:
                part["lr"] = RATE*max(.02, min(1, done/50 + .1)*(1 - done/total))
            done += 1
            value = nn.functional.binary_cross_entropy_with_logits(
                model(x, mask), y, known, reduction="sum")/known.sum()
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(models, rows):
    """1 for each row the left hand plays."""
    order, x, *_ = merged(rows)
    result = np.zeros(len(rows), int)
    result[order] = (sum(m(torch.from_numpy(x)[None])[0] for m in models) > 0).numpy()
    return result


def passages(rows):
    """The passages the CLI is given, at the times it reads: whole milliseconds."""
    for a in range(0, len(rows), PASSAGE):
        part, first = rows[a:a + PASSAGE], rows[a][0]
        ticks = [(round((r[0] - first)*1000), round((r[1] - first)*1000)) for r in part]
        yield [(on/1000, max(off, on + 1)/1000, *r[2:]) for (on, off), r in zip(ticks, part)]


def smf(rows):
    """A type 0 MIDI file of the notes, one tick per millisecond."""
    events = []
    for on, off, pitch, *_ in rows:
        a = round((on - rows[0][0])*1000)
        b = max(a + 1, round((off - rows[0][0])*1000))
        events += [(a, 1, 0x90, pitch, 64), (b, 0, 0x80, pitch, 0)]
    track, last = b"\x00\xff\x51\x03\x07\xa1\x20", 0
    for at, _, *message in sorted(events):
        wait, last, digits = at - last, at, []
        while True:
            digits.append(wait & 127 | (128 if digits else 0))
            wait >>= 7
            if not wait:
                break
        track += bytes(digits[::-1]) + bytes(message)
    track += b"\x00\xff\x2f\x00"
    return (b"MThd" + bytes([0, 0, 0, 6, 0, 0, 0, 1, 1, 244])
            + b"MTrk" + len(track).to_bytes(4, "big") + track)


def ask(binary, rows, options):
    """Signed fingers from the CLI, negative for the left hand and 0 without an answer.

    Rows must be in order. They are given as MIDI, so the CLI sees no hands. Also counts
    passages, those without an answer or with relaxed limits, and the relaxed places.
    """
    result, tally = [], Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for a, part in enumerate(passages(rows)):
            source, out = Path(tmp)/f"{a}.mid", Path(tmp)/f"{a}.json"
            tally["passages"] += 1
            source.write_bytes(smf(part))
            subprocess.run([binary, source, out, "--repair-midi", *options], capture_output=True)
            if not out.exists():
                tally["failed"] += 1
                result += [0]*len(part)
                continue
            answer, found = json.loads(out.read_text()), defaultdict(list)
            for note in answer["notes"]:
                sign = -1 if note["hand"] == "left" else 1
                found[note["onset_tick"], note["pitch"]].append(sign*note["finger"])
            for row in part:
                fingers = found.get((round(row[0]*1000), row[2]))
                result.append(fingers.pop() if fingers else 0)
            if "relaxation" in answer:
                tally["relaxed"] += 1
                for name in ("released", "stretched"):
                    tally[name] += len(answer["relaxation"][name])
    return np.array(result), tally


def run_fold(task):
    data, held, options = task
    rest = [rows for k, rows in data.items() if k not in held]
    models = [train(rest, seed, options.epochs) for seed in options.seeds]
    with tempfile.TemporaryDirectory() as tmp:
        hands, fingers = Path(tmp)/"hands", Path(tmp)/"fingers"
        hands.write_text(dump(models))
        fingers.write_text(recurrent_model.dump([recurrent_model.train(rest, options.seeds[0])]))
        learned = ["--hand-model", hands, "--history-model", fingers]
        searches = {"beam": [*SEARCH, "--history-model", fingers], "model": learned,
                    "strict": [*learned, "--strict"]}
        counts = {}
        for key in held:
            rows = sorted(data[key])
            left, finger = (np.array([r[i] for r in rows]) for i in (3, 4))
            known, truth = finger != 0, np.where(left == 1, -finger, finger)
            raw = np.concatenate([predict(models, part) for part in passages(rows)])
            right = dict(raw=raw == left, middle=np.array([r[2] < 60 for r in rows]) == left,
                         labels=np.ones(len(rows), bool))
            counts[key] = {"notes": len(rows)}
            for name, search in searches.items():
                found, tally = ask(options.binary, rows, search)
                right |= {name: found*truth > 0, name + "_answered": found != 0,
                          name + "_finger": found == truth}
                counts[key] |= {f"{name}_{k}": tally[k] for k in (
                    "passages", "failed", "relaxed", "released", "stretched")}
                if name == "model":
                    counts[key]["moved"] = int(((found < 0) != raw)[found != 0].sum())
            right["both"] = right["model"] & right["beam_answered"]
            right["both_finger"] = right["model_finger"] & right["beam_answered"]
            counts[key] |= {name: int((v & known).sum()) for name, v in right.items()}
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "train"))
    for name in ("pianovam", "labels", "works", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--binary", help="for run")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--jobs", type=int, default=4)
    options = p.parse_args()
    if options.command == "run" and not options.binary:
        p.error("run needs --binary")
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = load(options.pianovam, options.labels, works)
    if options.command == "train":
        def make():
            with ProcessPoolExecutor(options.jobs) as pool:
                fits = [pool.submit(train, list(data.values()), s, options.epochs)
                        for s in options.seeds]
                return dump([fit.result() for fit in fits]), training_record.about(
                    data, options.works, works, seeds=options.seeds, epochs=options.epochs)
        training_record.save(options.out, make)
        return
    counts = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for part in pool.map(run_fold, [(data, held, options) for held in folds(works)]):
            counts |= part
    options.out.write_text(json.dumps(counts, indent=1))
    for title, keep in (("PianoVAM", lambda k: k[:2] != "fe"), ("FurElise", lambda k: k[:2] == "fe")):
        groups = defaultdict(list)
        for key in filter(keep, counts):
            groups[works[key]["work"]].append(key)
        column = {name: {k: v[name] for k, v in counts.items()} for name in next(iter(counts.values()))}
        size = {name: sum(v[k] for g in groups.values() for k in g) for name, v in column.items()}
        print(f"{title}: {size['labels']} labels of {size['notes']} notes; answered: --auto-hands "
              f"{size['beam_answered']}, --hand-model {size['model_answered']}")
        print(f"  notes with another hand in the CLI than in the network: {size['moved']}")
        for name in ("model", "strict", "beam"):
            print(f"  {name}: " + ", ".join(f"{size[f'{name}_{k}']} {k}" for k in (
                "passages", "failed", "relaxed", "released", "stretched")))
        for name, best, base, total in (
                ("hand, raw network", "model", "raw", "labels"),
                ("hand, split at middle C", "model", "middle", "labels"),
                ("hand, --auto-hands", "model", "beam", "labels"),
                ("hand, --auto-hands where it answers", "both", "beam", "beam_answered"),
                ("hand and finger, --auto-hands", "model_finger", "beam_finger", "labels"),
                ("hand and finger, --auto-hands where it answers", "both_finger", "beam_finger",
                 "beam_answered")):
            low, high = interval(column[best], column[base], column[total], list(groups.values()),
                                 np.random.default_rng(42))
            print(f"  {name}: {size[base]/size[total]*100:.2f}%, --hand-model "
                  f"{size[best]/size[total]*100:.2f}% ({low:+.2f} to {high:+.2f})")


if __name__ == "__main__":
    main()
