"""Compare network encoders for `--history-model` on folds of the training recordings.

Every candidate keeps the inputs, the second-order CRF, the loss and the batches of
recurrent_model.py. Only the part between the inputs and the CRF scores changes, so a
difference comes from the encoder and its training length:

    lstm    bidirectional LSTM, the model of recurrent_model.py
    conv    dilated gated convolutions
    attn    Transformer with learned relative positions
    graph   Transformer whose attention also sees how two notes relate: interval,
            time between attacks, and whether they sound together
    mixed   graph attention and a short convolution in each block (Conformer style)
    joined  LSTM followed by graph attention

    python evaluation/encoder_study.py run PIANOVAM LABELS works.json OUT --encoder graph --seed 0
    python evaluation/encoder_study.py report works.json OUT lstm-0 graph-0 lstm-0+graph-0
    python evaluation/encoder_study.py cli PIANOVAM LABELS works.json OUT BINARY lstm-0 lstm-0+mixed-0
    python evaluation/encoder_study.py fit PIANOVAM LABELS works.json lstm.network --encoder lstm
    python evaluation/encoder_study.py join final.networks lstm.network mixed.network

works.json is a private map from recording to {"work", "player", "train"}. Folds share no
work, and no FurElise player. `run` writes each held-out note's finger probabilities, and
`report` scores them; a+b averages the probabilities of two runs. It refuses runs that were
not made on the same notes, labels and folds, in the same order. For the kinds lstm and
mixed, `run` also writes each fold's network, and `cli` scores the fingers of the CLI with
them. `fit` trains one network on every recording, and `join` makes the file that
`--history-model` reads (format BEM-1-networks-v1, src/bem/networks.rs). The folds choose
the model, so their numbers are exploratory. Next to a model, `fit` and `join` write what it was
trained on (training_record.py). Data and results stay outside the repository.
Needs numpy and torch.
"""
import argparse
import json
import random
import tempfile
import time
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import external
import training_record
from recurrent_model import BATCH, CHORD, CHUNK, RATE, loss, pianovam_rows, parts, read_notes, text, weights
from training_record import digest
from window_model import CROSSED, INPUTS, STEPS, encode

FOLDS = 4
NEAR = 32  # notes: relative positions further apart share a row
GAPS = (.001, .03, .08, .15, .25, .4, .7, 1.2, 2, 4)  # seconds between attacks
ACROSS = 20  # inputs that describe the other hand
WINDOW, MARGIN = 256, 64  # notes read at once when scoring, and context dropped per side


def folds(works):
    """Recordings of each fold. Works and FurElise players stay in one fold each."""
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            a = parent[a]
        return a
    sizes = defaultdict(list)
    used = {k: v for k, v in sorted(works.items()) if v["train"]}
    for key, entry in used.items():
        if key.startswith("fe"):
            parent[root("player " + entry["player"])] = root("work " + entry["work"])
        else:
            root("work " + entry["work"])
    for key, entry in used.items():
        sizes[root("work " + entry["work"])].append(key)
    result = [[] for _ in range(FOLDS)]
    for group in sorted(sizes.values(), key=lambda g: (-len(g), g)):
        min(result, key=len).extend(group)
    return result


class Relation(nn.Module):
    """Attention bias of each head for each pair of notes."""
    def __init__(self, heads, graph):
        super().__init__()
        self.place = nn.Embedding(2*NEAR + 1, heads)
        self.graph = graph
        if graph:
            self.interval = nn.Embedding(49, heads)
            self.gap = nn.Embedding(2*len(GAPS) + 1, heads)
            self.held = nn.Embedding(4, heads)
        for p in self.parameters():
            nn.init.zeros_(p)

    def forward(self, on, off, pitch, mask):
        size = on.shape[1]
        at = torch.arange(size, device=on.device)
        bias = self.place((at[None] - at[:, None]).clamp(-NEAR, NEAR) + NEAR)[None]
        if self.graph:
            apart = on[:, None] - on[:, :, None]
            edges = torch.tensor(GAPS, device=on.device)
            gap = torch.bucketize(apart.abs().contiguous(), edges)*apart.sign().long() + len(GAPS)
            step = (pitch[:, None] - pitch[:, :, None]).clamp(-24, 24) + 24
            held = 2*(off[:, None] > on[:, :, None]).long() + (off[:, :, None] > on[:, None]).long()
            bias = bias + self.interval(step) + self.gap(gap) + self.held(held)
        bias = bias.permute(0, 3, 1, 2)
        return bias.masked_fill(~mask[:, None, None], -1e4)


class Attention(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.enter, self.leave = nn.Linear(width, 3*width), nn.Linear(width, width)

    def forward(self, x, bias):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for t in self.enter(x).chunk(3, -1))
        x = nn.functional.scaled_dot_product_attention(
            q, k, v, bias.expand(len(x), -1, -1, -1), self.drop if self.training else 0)
        return self.leave(x.transpose(1, 2).flatten(2))


class Convolution(nn.Module):
    """Gated convolution along the notes, `spread` notes apart."""
    def __init__(self, width, reach, spread=1, groups=1):
        super().__init__()
        self.enter = nn.Linear(width, 2*width)
        self.along = nn.Conv1d(width, width, 2*reach + 1, padding=reach*spread,
                               dilation=spread, groups=groups)
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, width)

    def forward(self, x, mask):
        x = nn.functional.glu(self.enter(x))*mask[..., None]
        x = self.along(x.transpose(1, 2)).transpose(1, 2)
        return self.leave(nn.functional.silu(self.norm(x)))


class Block(nn.Module):
    def __init__(self, width, heads, drop, attend=True, along=None):
        super().__init__()
        self.attend = Attention(width, heads, drop) if attend else None
        self.along = along
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.mix = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(2*width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, x, bias, mask):
        if self.attend:
            x = x + self.drop(self.attend(self.norms[0](x), bias))
        if self.along:
            x = x + self.drop(self.along(self.norms[1](x), mask))
        return x + self.drop(self.mix(self.norms[2](x)))


class Encoder(nn.Module):
    def __init__(self, kind, width, layers, inputs=INPUTS, heads=8, drop=.2):
        super().__init__()
        self.kind = kind
        self.inner = nn.Linear(inputs, 96 if kind in ("lstm", "joined") else width)
        self.enter = nn.Dropout(.2)
        self.lstm = nn.LSTM(96, width//2, 2, batch_first=True, bidirectional=True,
                            dropout=.3) if kind in ("lstm", "joined") else None
        self.relation = None if kind in ("lstm", "conv") else Relation(heads, kind != "attn")
        along = {"conv": lambda i: Convolution(width, 2, 2**(i % 4)),
                 "mixed": lambda i: Convolution(width, 4, groups=width)}.get(kind, lambda i: None)
        self.blocks = nn.ModuleList(Block(width, heads, drop, kind != "conv", along(i))
                                    for i in range(0 if kind == "lstm" else layers))
        self.norm = nn.LayerNorm(width) if self.blocks else nn.Identity()

    def forward(self, x, on, off, pitch, mask):
        x = self.enter(torch.relu(self.inner(x)))
        if self.lstm:
            x = read_notes(self.lstm, x, mask)
        bias = self.relation(on, off, pitch, mask) if self.relation else None
        for block in self.blocks:
            x = block(x, bias, mask)
        return self.norm(x)


class Tagger(nn.Module):
    """An encoder under the CRF scores of recurrent_model.Network."""
    def __init__(self, kind, width, layers, inputs=INPUTS):
        super().__init__()
        self.encoder = Encoder(kind, width, layers, inputs)
        self.drop, self.outer = nn.Dropout(.3), nn.Linear(width, 30)
        self.pair = nn.Parameter(torch.zeros(2, STEPS, 4, 25))
        self.near = nn.Parameter(torch.zeros(2, STEPS, 25))
        self.triple = nn.Parameter(torch.zeros(STEPS, 125))
        self.any = nn.Parameter(torch.zeros(125))

    def scores(self, x, index):
        step, wide, same, colours = index.unbind(-1)
        pair = self.pair[same, step, colours] + self.near[same, step] + x[..., 5:]
        pair = pair.unflatten(-1, (5, 5)) + x[..., None, :5]
        falling = torch.tril(torch.ones(5, 5, device=x.device))
        pair = pair - CROSSED*falling*same[..., None, None]
        return x[..., :5], pair, (self.triple[wide] + self.any).unflatten(-1, (5, 5, 5))

    def forward(self, x, index, on, off, pitch, mask):
        return self.scores(self.outer(self.drop(self.encoder(x, on, off, pitch, mask))), index)


def marginals(first, pair, triple):
    """Probability of each finger of each note of one hand, summed over all paths."""
    size = len(first)
    if size == 1:
        return torch.softmax(first, -1)
    ahead = [first[0][:, None] + pair[1]]
    for t in range(2, size):
        ahead.append(torch.logsumexp(ahead[-1][..., None] + triple[t], 0) + pair[t])
    back = [torch.zeros(5, 5)]
    for t in range(size - 1, 1, -1):
        back.append(torch.logsumexp(triple[t] + pair[t] + back[-1], -1))
    both = torch.softmax((torch.stack(ahead) + torch.stack(back[::-1])).flatten(1), -1)
    both = both.unflatten(-1, (5, 5))
    return torch.cat([both[:1].sum(-1), both.sum(1)])


def across(notes, other):
    """What the other hand does around each note: 5 inputs for each of 4 of its notes.

    These are the two notes last attacked by then and the next two. `other` is in the
    frame of `notes`, so that a positive interval points to the same side in both hands.
    """
    on, _, pitch = (np.array(v) for v in zip(*notes))
    x = np.zeros((len(on), ACROSS), "f4")
    if other:
        there, until, key = (np.array(v) for v in zip(*other))
        next_ = np.searchsorted(there, on, "right")
        for i, k in enumerate((-2, -1, 0, 1)):
            at = next_ + k
            ok = (at >= 0) & (at < len(there))
            at = at.clip(0, len(there) - 1)
            gap = np.abs(there[at] - on)/1e6
            x[:, 5*i:5*i + 5] = np.stack([v*ok for v in (
                np.ones(len(on)), (key[at] - pitch).clip(-48, 48)/24, gap < .03,
                (there[at] <= on) & (until[at] > on), np.log(gap.clip(0, 60) + .03) + 1.5)], 1)
    return x


def both(rows, chord=0):
    """As recurrent_model.parts, with the notes of the other hand in the same frame."""
    found = {int(rows[mine[0]][3]): (mine, notes, y) for mine, notes, y in parts(rows, chord)}
    for side, (mine, notes, y) in found.items():
        other = found[1 - side][1] if 1 - side in found else []
        yield mine, notes, y, [(a, b, 124 - p) for a, b, p in other]


def sequence(notes, y, other=None):
    x, index = encode(notes)
    on, off, pitch = (np.array(v) for v in zip(*notes))
    if other is not None:
        x = np.concatenate([x, across(notes, other)], 1)
    return x, index, y, (on - on[0])/1e6, (off - on[0])/1e6, pitch


def batches(data, rng, chunk, device):
    """As recurrent_model.batches, with the times and pitches that attention needs."""
    chunks = []
    for item in data:
        size = len(item[2])
        shift = rng.randrange(chunk) if size > chunk else 0
        cuts = sorted({0, size, *range(shift, size, chunk)})
        chunks += [tuple(v[a:b] for v in item) for a, b in zip(cuts, cuts[1:])
                   if b - a > 1 and (item[2][a:b] >= 0).any()]
    chunks.sort(key=lambda c: len(c[2]) + rng.random())
    groups = [chunks[i:i + BATCH] for i in range(0, len(chunks), BATCH)]
    rng.shuffle(groups)
    for group in groups:
        size = max(len(c[2]) for c in group)
        full = [np.zeros((len(group), size, *v.shape[1:]), kind) for v, kind in zip(
            group[0], ("f4", int, int, "f4", "f4", int))]
        full[2][:] = -1
        mask = np.zeros((len(group), size), bool)
        for i, item in enumerate(group):
            for into, v in zip(full, item):
                into[i, :len(v)] = v
            mask[i, :len(item[2])] = True
        yield [torch.from_numpy(v).to(device) for v in (*full, mask)]


def train(recordings, options):
    torch.manual_seed(options.seed)
    torch.set_num_threads(1)
    rng, device = random.Random(options.seed), options.device
    versions = [[sequence(notes, y, other if options.across else None)
                 for rows in recordings for _, notes, y, other in both(rows, chord)
                 if len(y) > 3 and (y >= 0).sum() > 3] for chord in (0, CHORD)]
    model = Tagger(options.encoder, options.width, options.layers,
                   INPUTS + ACROSS*options.across).to(device)
    plain = [p for n, p in model.named_parameters() if p.ndim < 2 or "relation" in n]
    known = {id(p) for p in plain}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in known], "weight_decay": .01},
        {"params": plain, "weight_decay": .01 if options.encoder == "lstm" else 0}], lr=options.rate)
    count = sum(1 for _ in batches(versions[0], random.Random(0), options.chunk, "cpu"))
    total, done = options.epochs*(1 + count), 0
    for epoch in range(options.epochs):
        for x, index, y, on, off, pitch, mask in batches(versions[epoch % 2], rng, options.chunk, device):
            for group in optimizer.param_groups:
                group["lr"] = options.rate*max(.02, min(1, done/options.warm + .1)*(1 - done/total))
            done += 1
            value = loss(*model(x, index, on, off, pitch, mask), y, mask)
            value = value + 1e-4*(model.pair.square().sum() + model.triple.square().sum())
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, rows, device):
    """Finger probabilities of each row, with played onsets."""
    result = np.full((len(rows), 5), .2, "f4")
    wide = model.encoder.inner.in_features > INPUTS
    for mine, notes, y, other in both(rows):
        x, index, _, on, off, pitch = sequence(notes, y, other if wide else None)
        size, kept = len(y), []
        whole = model.encoder.kind == "lstm"
        stride = size if whole else WINDOW - 2*MARGIN
        for a in range(0, size, stride):
            low, high = max(0, a - MARGIN), min(size, a + stride + MARGIN)
            part = [torch.from_numpy(np.asarray(v[low:high], k))[None].to(device) for v, k in (
                (x, "f4"), (on, "f4"), (off, "f4"), (pitch, int))]
            mask = torch.ones(1, high - low, dtype=bool, device=device)
            out = model.outer(model.encoder(*part, mask))[0]
            kept.append(out[a - low:min(size, a + stride) - low])
        scores = model.scores(torch.cat(kept), torch.from_numpy(index).to(device))
        result[mine] = marginals(*(s.cpu() for s in scores)).numpy()
    return result


def norm(m):
    return m.weight, m.bias


def dense(m):
    return m.weight.T, m.bias


def section(model):
    """One network in the text form that src/bem/networks.rs reads."""
    e = model.encoder
    beside = int(e.inner.in_features > INPUTS)
    if e.kind == "lstm":
        head = f"lstm {e.lstm.hidden_size} {e.lstm.num_layers} {beside}\n"
        rows = [*dense(e.inner), *list(weights(types.SimpleNamespace(
            inner=e.inner, lstm=e.lstm, outer=model.outer)))[2:]]
    else:
        place = e.relation.place.weight
        head = f"mixed {len(e.norm.weight)} {len(e.blocks)} {place.shape[1]} {beside}\n"
        rows = [*dense(e.inner), place, *(getattr(e.relation, k).weight
                                          for k in ("interval", "gap", "held"))]
        for b in e.blocks:
            rows += [*norm(b.norms[0]), *dense(b.attend.enter), *dense(b.attend.leave),
                     *norm(b.norms[1]), *dense(b.along.enter), b.along.along.weight[:, 0].T,
                     b.along.along.bias, *norm(b.along.norm), *dense(b.along.leave),
                     *norm(b.norms[2]), *dense(b.mix[0]), *dense(b.mix[3])]
        rows += [*norm(e.norm), *dense(model.outer)]
    return head + text([*rows, model.pair + model.near[:, :, None], model.triple + model.any])


def join(sections):
    return f"BEM-1-networks-v1\n{len(sections)}\n" + "".join(sections)


def load(root, labels, works):
    derived = json.loads(labels.read_text(encoding="utf-8"))
    return {k: derived[k[2:]] if k.startswith("fe") else pianovam_rows(root, k)
            for k, v in sorted(works.items()) if v["train"]}


def run_fold(task):
    data, held, options = task
    began = time.time()
    model = train([rows for k, rows in data.items() if k not in held], options)
    middle = time.time()
    out = {k: predict(model, data[k], options.device) for k in held}
    seconds = middle - began, time.time() - middle
    network = section(model) if options.encoder in ("lstm", "mixed") else None
    return out, network, sum(p.numel() for p in model.parameters()), *seconds


def identity(data, works):
    """What two runs must share: every note and label in order, the works and the folds."""
    return dict(notes=training_record.notes(data),
                works={k: works[k]["work"] for k in data}, folds=folds(works))


def run(options):
    works = json.loads(options.works.read_text(encoding="utf-8"))
    name = options.name or f"{options.encoder}-{options.seed}"
    data, found = load(options.pianovam, options.labels, works), {}
    tasks = [(data, held, options) for held in folds(works)]
    options.out.mkdir(exist_ok=True)
    networks = []
    with ProcessPoolExecutor(options.jobs) as pool:
        for i, (out, network, size, fit, score) in enumerate(pool.map(run_fold, tasks)):
            found |= out
            if network:
                (options.out/f"{name}.{i}.network").write_text(network)
                networks.append(digest(network))
            print(f"{name} fold {i}: {size} parameters, {fit:.0f} s training, {score:.0f} s scoring",
                  flush=True)
    about = {**identity(data, works), "networks": networks}
    np.savez(options.out/f"{name}.npz", **found, identity=json.dumps(about),
             **{f"{k}/finger": np.array([abs(r[4]) - 1 for r in rows]) for k, rows in data.items()})


def interval(right, base, total, groups, rng):
    """95% interval of the lead in points, from 10,000 draws of whole works."""
    a, b, n = (np.array([sum(v[k] for k in g) for g in groups]) for v in (right, base, total))
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    return np.quantile((a - b)[draws].sum(1)/n[draws].sum(1)*100, (.025, .975))


def read_runs(out, names, works):
    """Probabilities and labels of each run. Fails unless all runs saw the same input."""
    runs, first = {}, None
    for name in names:
        with np.load(out/f"{name}.npz") as saved:
            if "identity" not in saved.files:
                raise ValueError(f"{name}: no record of its notes and folds; run it again")
            found = json.loads(str(saved["identity"]))
            keys = sorted(found["notes"])
            expected = {"identity", *keys, *(f"{k}/finger" for k in keys)}
            if set(saved.files) != expected or sorted(sum(found["folds"], [])) != keys:
                raise ValueError(f"{name}: recordings do not match its own record")
            runs[name] = {k: (saved[k], saved[k + "/finger"]) for k in keys}
        first = first or (name, found)
        for part in ("notes", "works", "folds"):
            if found[part] != first[1][part]:
                raise ValueError(f"{name} and {first[0]} were made with different {part}")
        if found["works"] != {k: works[k]["work"] for k in keys} or found["folds"] != folds(works):
            raise ValueError(f"{name}: the works file is not the one of the run")
        for k, (p, y) in runs[name].items():
            if (y.ndim != 1 or p.shape != (len(y), 5) or not np.isfinite(p).all()
                    or not np.array_equal(y, runs[first[0]][k][1])):
                raise ValueError(f"{name}: scores or labels of {k} do not fit")
    return runs


def fit(options):
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = load(options.pianovam, options.labels, works)
    settings = {k: getattr(options, k) for k in (
        "encoder", "across", "seed", "width", "layers", "epochs", "chunk", "rate", "warm", "device")}
    training_record.save(options.out, lambda: (
        section(train(list(data.values()), options)),
        training_record.about(data, options.works, works, **settings)))


def fold_networks(out, name, now):
    """The network of each fold, if it comes from this run and the run from this input."""
    with np.load(out/f"{name}.npz") as saved:
        about = json.loads(str(saved["identity"]))
    sections = [(out/f"{name}.{i}.network").read_text() for i in range(FOLDS)]
    if {k: about[k] for k in now} != now or about["networks"] != [digest(s) for s in sections]:
        raise ValueError(f"{name}: the networks were not trained on these folds")
    return sections


def cli(options):
    """Agreement of the CLI, given the hands, with the networks of each fold."""
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = load(options.pianovam, options.labels, works)
    now = json.loads(json.dumps(identity(data, works)))
    saved = {part: fold_networks(options.out, part, now)
             for part in {p for name in options.names for p in name.split("+")}}
    cases, tasks, systems = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in options.names:
            for i, held in enumerate(folds(works)):
                path = Path(tmp)/f"{name}.{i}"
                path.write_text(join([saved[part][i] for part in name.split("+")]))
                systems[name, i] = external.bcno(options.binary, "--history-model", path)
                for key in held:
                    from second_test import passages, prepare
                    for part in passages(sorted(data[key])):
                        notes, truth = prepare(part)
                        cases.append((name, key, truth))
                        tasks.append(((name, i), notes))
        right = {name: defaultdict(int) for name in options.names}
        failed, total = defaultdict(int), defaultdict(int)
        for (name, key, truth), (found, failure, *_) in zip(
                cases, external.run(systems, tasks, options.jobs)):
            if failure:
                failed[name] += 1
            right[name][key] += sum(t is not None and t == f for t, f in zip(truth, found or []))
            total[key] += sum(t is not None for t in truth) if name == options.names[0] else 0
    print("failed passages:", dict(failed))
    table(works, right, total, options.names)


def report(options):
    works = json.loads(options.works.read_text(encoding="utf-8"))
    runs = read_runs(options.out, sorted({p for n in options.names for p in n.split("+")}), works)
    labels = {k: y for k, (_, y) in next(iter(runs.values())).items()}
    total = {k: int((y >= 0).sum()) for k, y in labels.items()}
    right = {name: {k: int((sum(runs[part][k][0] for part in name.split("+")).argmax(-1) == y)
                           [y >= 0].sum()) for k, y in labels.items()} for name in options.names}
    table(works, right, total, options.names)


def table(works, right, total, names):
    """Agreement of each name, and its lead over the first with a 95% interval."""
    for title, keep in (("PianoVAM", lambda k: not k.startswith("fe")),
                        ("FurElise", lambda k: k.startswith("fe")), ("all", lambda k: True)):
        groups = defaultdict(list)
        for key in filter(keep, total):
            groups[works[key]["work"]].append(key)
        count = sum(total[k] for g in groups.values() for k in g)
        print(f"{title}: {count} labels, {len(groups)} works")
        base = right[names[0]]
        for name in names:
            low, high = interval(right[name], base, total, list(groups.values()),
                                 np.random.default_rng(42))
            rate = sum(right[name][k] for g in groups.values() for k in g)/count*100
            print(f"  {rate:.2f}%  lead {low:+.2f} to {high:+.2f}  {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    for command in ("run", "fit"):
        c = commands.add_parser(command)
        for name in ("pianovam", "labels", "works", "out"):
            c.add_argument(name, type=Path)
        c.add_argument("--encoder", required=True, choices=("lstm", "mixed") if command == "fit"
                       else ("lstm", "conv", "attn", "graph", "mixed", "joined"))
        c.add_argument("--across", action="store_true",
                       help="also read the notes of the other hand")
        c.add_argument("--seed", type=int, default=0)
        c.add_argument("--width", type=int, default=256)
        c.add_argument("--layers", type=int, default=4)
        c.add_argument("--epochs", type=int, default=6)
        c.add_argument("--chunk", type=int, default=CHUNK)
        c.add_argument("--rate", type=float, default=RATE)
        c.add_argument("--warm", type=int, default=50)
        c.add_argument("--device", default="cpu")
        if command == "run":
            c.add_argument("--name")
            c.add_argument("--jobs", type=int, default=FOLDS)
    c = commands.add_parser("cli")
    for name in ("pianovam", "labels", "works", "out", "binary"):
        c.add_argument(name, type=Path)
    c.add_argument("names", nargs="+")
    c.add_argument("--jobs", type=int, default=4)
    c = commands.add_parser("join")
    c.add_argument("out", type=Path)
    c.add_argument("parts", type=Path, nargs="+")
    c = commands.add_parser("report")
    c.add_argument("works", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("names", nargs="+")
    options = p.parse_args()
    if options.command == "join":
        training_record.save(options.out, lambda: (
            join([part.read_text() for part in options.parts]),
            dict(parts=[training_record.load(part) for part in options.parts])))
        return
    {"run": run, "fit": fit, "cli": cli, "report": report}[options.command](options)


if __name__ == "__main__":
    main()
