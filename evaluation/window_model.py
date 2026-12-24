"""Train the network read by `--history-model` (format BEM-1-window-v1).

The model is a second-order linear-chain CRF over the notes of one hand, in
onset then pitch order, with the left hand mirrored. Training maximizes the
likelihood of the labelled fingers. src/bem/window.rs defines the same inputs.
Needs numpy and torch. A fixed seed and one thread make a run repeatable.

Training and search differ in two ways. Training charges CROSSED for crossed
fingers inside one attack, so that labels which cross stay possible; the search
forbids them, and the file does not contain the charge. The search also rounds each
cost to 1/100 nat and bounds it to 50 nats. It is exact for the rounded costs.

Run as a script, it trains on every PianoVAM training recording. The corpus is
CC-BY-NC-4.0: keep the resulting model private.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from external import check_audit, load, to_notes
from pianovam import align, labelled_segments

REACH, EXACT, STEPS = 4, (0, 1, 2, 3, 4, 5, 7, 12), 49
INPUTS = 2 + 8*2*REACH + 4*len(EXACT)
CHUNK, BATCH, EPOCHS, RATE = 48, 32, 4, 3e-3
CROSSED = 6  # nats against crossed fingers in one attack, which the search forbids


def hands(segment):
    """(notes, fingers) per hand: notes are (onset, end, pitch) in microseconds."""
    rows = [(round(on*1e6), round(off*1e6), 124 - m if h else m, h, abs(finger) - 1)
            for (on, off, m, h), (_, finger) in zip(to_notes(segment), segment)]
    for hand in (0, 1):
        mine = sorted((r for r in rows if r[3] == hand), key=lambda r: (r[0], r[2]))
        if mine:
            yield [r[:3] for r in mine], np.array([r[4] for r in mine])


def black(p):
    return np.isin(p % 12, (1, 3, 6, 8, 10))


def encode(notes):
    """Network inputs and table indices of each note."""
    on, off, p = (np.array(v) for v in zip(*notes))
    size = len(p)
    gaps = np.where(np.diff(on) == 0, 0, np.clip(np.floor(np.diff(on)/1000 + .5), 1, 60000))
    ms = np.concatenate([[0], np.cumsum(gaps)])
    x = [black(p), (p - 62)/24]
    for k in (*range(-REACH, 0), *range(1, REACH + 1)):
        at = np.arange(size) + k
        ok = (at >= 0) & (at < size)
        at = at.clip(0, size - 1)
        d, apart = p[at] - p, np.abs(ms[at] - ms)
        x += [v*ok for v in (
            np.ones(size), d.clip(-24, 24)/12, np.sign(d), np.abs(d).clip(0, 4)/4, apart < 30,
            off[at] > on if k < 0 else off > on[at], np.log(apart/1000 + .03) + 1.5, black(p[at]))]
        if abs(k) <= 2:
            x += [ok & (np.abs(d) == e) for e in EXACT]

    def step(back):
        d = np.zeros(size, int)
        d[back:] = p[back:] - p[:-back] if size > back else 0
        return d.clip(-24, 24) + 24
    same = np.concatenate([[False], np.diff(on) == 0])
    colours = 2*np.concatenate([[False], black(p[:-1])]) + black(p)
    return np.stack(x, 1).astype("f4"), np.stack([step(1), step(2), same, colours], 1).astype(int)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(a, b) for a, b in ((INPUTS, 96), (96, 48), (48, 30)))
        self.drops = torch.nn.ModuleList((torch.nn.Dropout(.2), torch.nn.Dropout(.3)))
        self.pair = torch.nn.Parameter(torch.zeros(2, STEPS, 4, 25))
        self.near = torch.nn.Parameter(torch.zeros(2, STEPS, 25))
        self.triple = torch.nn.Parameter(torch.zeros(STEPS, 125))
        self.any = torch.nn.Parameter(torch.zeros(125))

    def forward(self, x, index):
        step, wide, same, colours = index.unbind(-1)
        for layer, drop in zip(self.layers, self.drops):
            x = drop(torch.relu(layer(x)))
        x = self.layers[2](x)
        pair = self.pair[same, step, colours] + self.near[same, step] + x[..., 5:]
        pair = pair.unflatten(-1, (5, 5)) + x[..., None, :5]
        falling = torch.tril(torch.ones(5, 5))
        pair = pair - CROSSED*falling*same[..., None, None]
        return x[..., :5], pair, (self.triple[wide] + self.any).unflatten(-1, (5, 5, 5))


def loss(first, pair, triple, y, mask):
    """Mean negative log-likelihood per note of padded sequences of two or more notes."""
    row = torch.arange(len(y))
    total = first[:, 0, :, None] + pair[:, 1]
    gold = first[row, 0, y[:, 0]] + pair[row, 1, y[:, 0], y[:, 1]]
    for t in range(2, y.shape[1]):
        on = mask[:, t]
        after = torch.logsumexp(total[..., None] + triple[:, t], 1) + pair[:, t]
        total = torch.where(on[:, None, None], after, total)
        gold = gold + on*(pair[row, t, y[:, t-1], y[:, t]]
                          + triple[row, t, y[:, t-2], y[:, t-1], y[:, t]])
    return (torch.logsumexp(total.flatten(1), 1) - gold).sum()/mask.sum()


def batches(data, rng):
    chunks = []
    for x, index, y in data:
        shift = rng.randrange(CHUNK) if len(y) > CHUNK else 0
        cuts = sorted({0, len(y), *range(shift, len(y), CHUNK)})
        chunks += [(x[a:b], index[a:b], y[a:b]) for a, b in zip(cuts, cuts[1:]) if b - a > 1]
    rng.shuffle(chunks)
    for i in range(0, len(chunks), BATCH):
        part = chunks[i:i + BATCH]
        size = max(len(y) for _, _, y in part)
        x, index, y, mask = (np.zeros((len(part), size, *tail), kind) for tail, kind in (
            ((INPUTS,), "f4"), ((4,), int), ((), int), ((), bool)))
        for j, (a, b, c) in enumerate(part):
            x[j, :len(c)], index[j, :len(c)], y[j, :len(c)], mask[j, :len(c)] = a, b, c, True
        yield tuple(map(torch.from_numpy, (x, index, y, mask)))


def train(segments, seed=0, epochs=EPOCHS):
    """Fit on labelled segments, as from pianovam.labelled_segments."""
    if type(epochs) is not int or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    data = [(*encode(notes), y) for s in segments for notes, y in hands(s)]
    if not any(len(y) > 1 for _, _, y in data):
        raise ValueError("no trainable hand sequence (need at least two notes)")
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=.01)
    steps, total = 0, epochs*sum(1 for _ in batches(data, random.Random(seed)))
    for _ in range(epochs):
        for x, index, y, mask in batches(data, rng):
            for group in optimizer.param_groups:
                group["lr"] = RATE*max(.02, 1 - steps/total)
            steps += 1
            value = loss(*model(x, index), y, mask)
            value = value + 1e-4*(model.pair.square().sum() + model.triple.square().sum())
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    return model.eval()


def dump(model):
    """Text form for the CLI."""
    rows = [t for layer in model.layers for t in (layer.weight.T, layer.bias)]
    rows += [model.pair + model.near[:, :, None], model.triple + model.any]
    return "BEM-1-window-v1\n" + "".join(
        " ".join(f"{v:.6g}" for v in row.detach().flatten().tolist()) + "\n" for row in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    segments = [s for _, notes, auto, _ in load(args.root, audit, "train")
                for s in labelled_segments(align(notes, auto))]
    model = dump(train(segments, args.seed))
    with args.output.open("x", encoding="utf-8") as f:
        f.write(model)


if __name__ == "__main__":
    main()
