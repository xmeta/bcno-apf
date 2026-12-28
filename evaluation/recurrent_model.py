"""Train the recurrent networks read by `--history-model` (format BEM-1-recurrent-v1).

Each network is a second-order linear-chain CRF over the notes of one hand, as in
window_model.py, but its scores come from a bidirectional LSTM that reads the whole
passage. Notes without a label stay in the sequence: the likelihood sums over their
fingers. Training alternates between the played onsets and onsets grouped into chords,
because a score has exact chords and a performance does not. Padded batch steps
are excluded from both LSTM directions; CRF masking alone is insufficient.
src/bem/recurrent.rs
averages the networks and searches with the probability of each finger.

    python evaluation/recurrent_model.py PIANOVAM FOR_ELISE works.json OUT

works.json is a private map from recording to {"work": name, "train": true or false}, and
only recordings marked for training are read. FurElise pieces are named fe000 to fe152. Both corpora are
CC-BY-NC-4.0: keep the resulting model private. OUT.training.json records what it was
trained on. Needs numpy and torch.
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import training_record
from pianovam import align, read
from window_model import CROSSED, INPUTS, STEPS, encode

INNER, HIDDEN, LAYERS = 96, 128, 2
CHUNK, BATCH, EPOCHS, RATE = 96, 32, 6, 3e-3
CHORD = .03  # seconds: attacks this close to a chord's first note join it


def infer_hands(on, pitch, finger):
    """Hand of each note (1 left). Unlabelled notes take a vote of labelled neighbours.

    finger is signed, negative for the left hand, and 0 if unknown.
    """
    known = np.flatnonzero(finger)
    left = finger < 0
    for i in np.flatnonzero(finger == 0):
        at = np.searchsorted(on[known], on[i])
        near = known[max(0, at - 16):at + 16]
        weight = np.exp(-abs(pitch[near] - pitch[i])/4 - 1.5*abs(on[near] - on[i]))
        left[i] = (weight*np.sign(finger[near])).sum() < 0
    return left.astype(int)


def pianovam_rows(root, key):
    """Rows (onset, offset, pitch, hand, finger) of a recording's automatic labels."""
    aligned = sorted(align(read(root/"TSV"/(key + ".tsv"), False),
                           read(root/"Fingering"/(key + ".tsv"), True)), key=lambda r: r[0])
    on, off, pitch = (np.array([float(k[i]) for k, _ in aligned]) for i in (0, 1, 3))
    finger = np.array([v or 0 for _, v in aligned])
    hand = infer_hands(on, pitch, finger)
    return list(zip(on, off, pitch.astype(int), hand, abs(finger)))


def parts(rows, chord=0):
    """(row numbers, notes, fingers) per hand, in the form encode() reads.

    Notes are (onset, end, pitch) in microseconds, the left hand mirrored; fingers are
    0 to 4, or -1 if unknown.
    """
    on, off, pitch, hand, finger = (np.array(v) for v in zip(*rows))
    for side in (0, 1):
        mine = np.flatnonzero(hand == side)
        p = 124 - pitch[mine] if side else pitch[mine]
        start = on[mine].copy()
        order = np.lexsort((p, start))
        if chord:
            first = -np.inf
            for i in order:
                if start[i] - first >= chord:
                    first = start[i]
                start[i] = first
            order = np.lexsort((p, start))
        if len(mine):
            mine, p = mine[order], p[order]
            a = np.round(start[order]*1e6).astype(int)
            b = np.maximum(np.round(off[mine]*1e6).astype(int), a + 1)
            yield mine, list(zip(a, b, p)), finger[mine] - 1


def read_notes(lstm, x, mask=None):
    """Output of a bidirectional LSTM; steps outside the mask reach neither direction.

    A mask describes nonempty prefixes. Without one, or when it is full, x is read whole.
    """
    if mask is not None:
        if mask.shape != x.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("invalid recurrent batch mask")
        lengths = mask.sum(dim=1)
        if (not lengths.numel() or (lengths == 0).any()
                or not torch.equal(mask, torch.arange(x.shape[1], device=mask.device)[None, :]
                                   < lengths[:, None])):
            raise ValueError("recurrent batch mask must contain nonempty prefixes")
    if mask is None or mask.all():
        return lstm(x)[0]
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    return torch.nn.utils.rnn.pad_packed_sequence(
        lstm(packed)[0], batch_first=True, total_length=x.shape[1])[0]


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = torch.nn.Linear(INPUTS, INNER)
        self.lstm = torch.nn.LSTM(INNER, HIDDEN, LAYERS, batch_first=True, bidirectional=True,
                                  dropout=.3)
        self.outer = torch.nn.Linear(2*HIDDEN, 30)
        self.drops = torch.nn.ModuleList((torch.nn.Dropout(.2), torch.nn.Dropout(.3)))
        self.pair = torch.nn.Parameter(torch.zeros(2, STEPS, 4, 25))
        self.near = torch.nn.Parameter(torch.zeros(2, STEPS, 25))
        self.triple = torch.nn.Parameter(torch.zeros(STEPS, 125))
        self.any = torch.nn.Parameter(torch.zeros(125))

    def forward(self, x, index, mask=None):
        """Scores of the first finger, of (last, finger) and of (one before, last, finger).

        A training mask describes nonempty prefixes. Padding must not enter
        either LSTM direction; the CRF loss masks the unpacked scores separately.
        Unpadded inference and the serialized model format are unchanged.
        """
        step, wide, same, colours = index.unbind(-1)
        x = self.drops[0](torch.relu(self.inner(x)))
        x = read_notes(self.lstm, x, mask)
        x = self.outer(self.drops[1](x))
        pair = self.pair[same, step, colours] + self.near[same, step] + x[..., 5:]
        pair = pair.unflatten(-1, (5, 5)) + x[..., None, :5]
        pair = pair - CROSSED*torch.tril(torch.ones(5, 5))*same[..., None, None]
        return x[..., :5], pair, (self.triple[wide] + self.any).unflatten(-1, (5, 5, 5))


def log_partition(first, pair, triple, allowed, mask):
    """Log-sum of the scores of all paths. allowed is added to each note's fingers."""
    pair = pair + allowed[:, :, None]
    total = (first[:, 0] + allowed[:, 0])[..., None] + pair[:, 1]
    for t in range(2, pair.shape[1]):
        after = torch.logsumexp(total[..., None] + triple[:, t], 1) + pair[:, t]
        total = torch.where(mask[:, t, None, None], after, total)
    return torch.logsumexp(total.flatten(1), 1)


def loss(first, pair, triple, y, mask):
    """Mean negative log-likelihood per labelled note; y is -1 where unknown."""
    allowed = torch.where((y[..., None] < 0) | (y[..., None] == torch.arange(5, device=y.device)), 0., -1e4)
    free = log_partition(first, pair, triple, torch.zeros_like(allowed), mask)
    return (free - log_partition(first, pair, triple, allowed, mask)).sum()/(y >= 0).sum()


def batches(data, rng):
    chunks = []
    for x, index, y in data:
        shift = rng.randrange(CHUNK) if len(y) > CHUNK else 0
        cuts = sorted({0, len(y), *range(shift, len(y), CHUNK)})
        chunks += [(x[a:b], index[a:b], y[a:b]) for a, b in zip(cuts, cuts[1:])
                   if b - a > 1 and (y[a:b] >= 0).any()]
    # Batches hold chunks of similar length, in random order.
    chunks.sort(key=lambda c: len(c[2]) + rng.random())
    groups = [chunks[i:i + BATCH] for i in range(0, len(chunks), BATCH)]
    rng.shuffle(groups)
    for group in groups:
        size = max(len(y) for _, _, y in group)
        x, index = np.zeros((len(group), size, INPUTS), "f4"), np.zeros((len(group), size, 4), int)
        y, mask = np.full((len(group), size), -1), np.zeros((len(group), size), bool)
        for i, (a, b, c) in enumerate(group):
            n = len(c)
            x[i, :n], index[i, :n], y[i, :n], mask[i, :n] = a, b, c, True
        yield tuple(map(torch.from_numpy, (x, index, y, mask)))


def train(recordings, seed=0, epochs=EPOCHS):
    """Fit one network on lists of rows (onset, offset, pitch, hand, finger)."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    versions = [[(*encode(notes), y) for rows in recordings for _, notes, y in parts(rows, chord)
                 if len(y) > 3 and (y >= 0).sum() > 3] for chord in (0, CHORD)]
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=.01)
    total = epochs*(1 + sum(1 for _ in batches(versions[0], random.Random(0))))
    done = 0
    for epoch in range(epochs):
        for x, index, y, mask in batches(versions[epoch % 2], rng):
            for group in optimizer.param_groups:
                group["lr"] = RATE*max(.02, min(1, done/50 + .1)*(1 - done/total))
            done += 1
            value = loss(*model(x, index, mask), y, mask)
            value = value + 1e-4*(model.pair.square().sum() + model.triple.square().sum())
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    return model.eval()


def weights(m):
    """Rows of one network, in the order src/bem/recurrent.rs reads them."""
    yield from (m.inner.weight.T, m.inner.bias)
    for layer in range(m.lstm.num_layers):
        for way in ("", "_reverse"):
            part = {k: getattr(m.lstm, f"{k}_l{layer}{way}") for k in (
                "weight_ih", "weight_hh", "bias_ih", "bias_hh")}
            yield from (part["weight_ih"].T, part["weight_hh"].T, part["bias_ih"] + part["bias_hh"])
    yield from (m.outer.weight.T, m.outer.bias)


def text(rows):
    return "".join(" ".join(f"{v:.6g}" for v in row.detach().flatten().tolist()) + "\n"
                   for row in rows)


def dump(models):
    """Text form for the CLI."""
    rows = [row for m in models for row in weights(m)]
    rows += [sum(m.pair + m.near[:, :, None] for m in models)/len(models),
             sum(m.triple + m.any for m in models)/len(models)]
    return f"BEM-1-recurrent-v1\n{len(models)} {HIDDEN} {LAYERS}\n" + text(rows)


def load(pianovam, for_elise, works):
    """Rows and work of every recording marked for training."""
    derived = json.loads((for_elise/"labels.json").read_text(encoding="utf-8"))
    return {key: (derived[key[2:]] if key.startswith("fe") else pianovam_rows(pianovam, key),
                  entry["work"])
            for key, entry in sorted(works.items()) if entry["train"]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "for_elise", "works", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = p.parse_args()
    works = json.loads(args.works.read_text(encoding="utf-8"))
    data = {k: rows for k, (rows, _) in load(args.pianovam, args.for_elise, works).items()}

    def make():
        with ProcessPoolExecutor(4) as pool:
            fits = pool.map(train, [list(data.values())]*len(args.seeds), args.seeds)
            return dump(list(fits)), training_record.about(data, args.works, works, seeds=args.seeds)
    training_record.save(args.output, make)


if __name__ == "__main__":
    main()
