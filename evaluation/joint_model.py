"""Train one network that decides hand and finger together, and compare it on folds.

`--hand-model` picks the hands first and another network then picks fingers, so an error
in the first step cannot be seen or repaired by the second, and the first learns nothing
from fingers. Here both share an encoder of all notes of both hands:

    encoder  neighbour inputs, bidirectional LSTM, pooling over notes struck together,
             then blocks of graph attention and convolution (encoder_study.Block)
    hand     log-odds of the left hand from the encoder
    digit    one of ten hand-and-finger classes from the encoder (helps training only)
    finger   for each hand, an LSTM over the notes given to it, which reads the encoder
             and the hand's own neighbour inputs, under the CRF of recurrent_model.py

In part of the training chunks the finger step gets the hands the network chose itself.
Notes given to the wrong hand then stay in the sequence without a label. Half of the
chunks are mirrored about D, which swaps the hands and keeps black keys black.

    python evaluation/joint_model.py run PIANOVAM LABELS works.json OUT --name joint-0
    python evaluation/joint_model.py run PIANOVAM LABELS works.json OUT --name split-0 --kind split
    python evaluation/joint_model.py report works.json OUT split-0 joint-0
    python evaluation/joint_model.py fit PIANOVAM LABELS works.json trunk.pt

Kind `split` is the present way: two hand networks (hand_model.py), then the mean of the
LSTM and the graph Transformer of encoder_study.py on the hands they chose. Folds and
works.json are those of encoder_study.py; only recordings marked for training are read,
so a set kept for a last test is never loaded. The search of the CLI is not used here. The folds
choose the model, so the numbers are exploratory. `fit` trains one joint network on every
recording marked for training, for motion_model.py. Data and results stay outside the
repository. Needs numpy and torch.
"""
import argparse
import hashlib
import json
import random
import time
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import encoder_study
import hand_model
import training_record
from encoder_study import Block, Convolution, Relation, folds, identity, interval, load, marginals
from recurrent_model import CHORD, loss, read_notes
from window_model import CROSSED, INPUTS, STEPS, encode

CHUNK, BATCH = 128, 32
WINDOW, MARGIN = 512, 64  # notes read at once when scoring, and context dropped per side
OWN = .3  # share of training chunks whose fingers follow the network's own hands
DIGIT = .3  # weight of the ten-class loss


def ordered(rows, chord=0, mirror=False):
    """(row numbers, onset, offset, pitch, left hand, finger or -1), in onset, then pitch order.

    Times are whole microseconds. With `chord`, attacks that close to the first note of a
    chord join it.
    """
    on, off, pitch, hand, finger = (np.array(v) for v in zip(*rows))
    if mirror:
        pitch, hand = 124 - pitch, 1 - hand
    order, start = np.lexsort((pitch, on)), on.copy()
    if chord:
        first = -np.inf
        for i in order:
            if start[i] - first >= chord:
                first = start[i]
            start[i] = first
        order = np.lexsort((pitch, start))
    a = np.round(start[order]*1e6).astype(int)
    b = np.maximum(np.round(off[order]*1e6).astype(int), a + 1)
    return order, a, b, pitch[order], hand[order], finger[order] - 1


def attacks(on):
    """Number of the attack of each note: a new one starts CHORD after the first note."""
    result, first, count = np.zeros(len(on), int), -np.inf, -1
    for i, t in enumerate(on):
        if t - first >= CHORD*1e6:
            first, count = t, count + 1
        result[i] = count
    return result


class Joint(nn.Module):
    def __init__(self, width=160, layers=3, heads=8, hidden=128, drop=.2):
        super().__init__()
        self.inner = nn.Linear(INPUTS, 96)
        self.enter = nn.Dropout(.2)
        self.lstm = nn.LSTM(96, width//2, 2, batch_first=True, bidirectional=True, dropout=.3)
        self.gate = nn.Linear(2*width, width)
        self.pool = nn.LayerNorm(width)
        self.relation = Relation(heads, True)
        self.blocks = nn.ModuleList(Block(width, heads, drop, True, Convolution(width, 4, groups=width))
                                    for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(.3)
        self.hand, self.digit = nn.Linear(width, 1), nn.Linear(width, 10)
        self.side = nn.ModuleList(nn.Linear(width, 64) for _ in range(2))
        self.own = nn.Linear(INPUTS, 96)
        self.tail = nn.LSTM(160, hidden, 2, batch_first=True, bidirectional=True, dropout=.3)
        self.outer = nn.Linear(2*hidden, 30)
        self.pair = nn.Parameter(torch.zeros(2, STEPS, 4, 25))
        self.near = nn.Parameter(torch.zeros(2, STEPS, 25))
        self.triple = nn.Parameter(torch.zeros(STEPS, 125))
        self.any = nn.Parameter(torch.zeros(125))

    def encode(self, x, on, off, pitch, attack, mask):
        x = read_notes(self.lstm, self.enter(torch.relu(self.inner(x))), mask)
        # Mean over the notes of one attack; padding has an attack of its own.
        attack = torch.where(mask, attack, attack.shape[1])
        size = (len(x), attack.shape[1] + 1)
        total = x.new_zeros(*size, x.shape[-1]).scatter_add(
            1, attack[..., None].expand_as(x), x)
        count = x.new_zeros(size).scatter_add(1, attack, torch.ones_like(x[..., 0]))
        mean = (total/count.clamp(min=1)[..., None]).gather(1, attack[..., None].expand_as(x))
        x = self.pool(x + torch.sigmoid(self.gate(torch.cat([x, mean], -1)))*mean)
        bias = self.relation(on, off, pitch, mask)
        for block in self.blocks:
            x = block(x, bias, mask)
        return self.norm(x)

    def fingers(self, state, x, index, left, mask):
        """CRF scores of sequences of one hand. `left` is the hand of each sequence."""
        shared = torch.where(left[:, None, None], self.side[1](state), self.side[0](state))
        x = torch.cat([self.enter(torch.relu(self.own(x))), torch.relu(shared)], -1)
        return self.scores(self.outer(self.drop(read_notes(self.tail, x, mask))), index)

    scores = encoder_study.Tagger.scores


def streams(part, left):
    """Per hand with two notes or more: positions, mirrored inputs, table indices."""
    _, on, off, pitch = part[:4]
    for side in (0, 1):
        mine = np.flatnonzero(left == side)
        if len(mine) < 2:
            continue
        p = 124 - pitch[mine] if side else pitch[mine]
        order = np.lexsort((p, on[mine]))
        mine, p = mine[order], p[order]
        yield side, mine, *encode(list(zip(on[mine], off[mine], p)))


def pad(items, size, kind, fill=0):
    full = np.full((len(items), size, *items[0].shape[1:]), fill, kind)
    for into, v in zip(full, items):
        into[:len(v)] = v
    return torch.from_numpy(full)


def collate(group):
    """Encoder inputs of chunks (x, attack, *ordered())."""
    size = max(len(c[0]) for c in group)
    seconds = [[(v - c[3][0])/1e6 for v in (c[3], c[4])] for c in group]
    mask = torch.arange(size)[None] < torch.tensor([len(c[0]) for c in group])[:, None]
    return (pad([c[0] for c in group], size, "f4"), pad([s[0] for s in seconds], size, "f4"),
            pad([s[1] for s in seconds], size, "f4"), pad([c[5] for c in group], size, int),
            pad([c[1] - c[1][0] for c in group], size, int), mask)


def finger_loss(model, state, group, lefts):
    row, place, x, index, y, side = [], [], [], [], [], []
    for i, (item, left) in enumerate(zip(group, lefts)):
        hand, finger = item[6], item[7]
        for s, mine, a, b in streams(item[2:], left):
            label = np.where(hand[mine] == s, finger[mine], -1)
            if (label >= 0).any():
                for into, v in zip((row, place, x, index, y, side), (i, mine, a, b, label, s)):
                    into.append(v)
    size = max(map(len, y))
    mask = torch.arange(size)[None] < torch.tensor([len(v) for v in y])[:, None]
    here = state[torch.tensor(row, device=state.device)[:, None], pad(place, size, int).to(state.device)]
    x, index, y, left, mask = (v.to(state.device) for v in (
        pad(x, size, "f4"), pad(index, size, int), pad(y, size, int, -1), torch.tensor(side) == 1, mask))
    return loss(*model.fingers(here, x, index, left, mask), y, mask)


def prepare(rows, chord, mirror):
    found = ordered(rows, chord, mirror)
    x, _ = encode(list(zip(*found[1:4])))
    return (x, attacks(found[1]), *found)


def chunks(versions, rng):
    result = []
    for choice in versions:
        item = choice[rng.randrange(len(choice))]
        size, shift = len(item[0]), rng.randrange(CHUNK)
        cuts = sorted({0, size, *range(min(shift, size), size, CHUNK)})
        result += [tuple(v[a:b] for v in item) for a, b in zip(cuts, cuts[1:])
                   if b - a > 3 and (item[7][a:b] >= 0).sum() > 1]
    result.sort(key=lambda c: len(c[0]) + rng.random())
    groups = [result[i:i + BATCH] for i in range(0, len(result), BATCH)]
    rng.shuffle(groups)
    return groups


def train(recordings, options, watch=None):
    torch.manual_seed(options.seed)
    torch.set_num_threads(1)
    rng = random.Random(options.seed)
    ways = [(c, m) for c in (0, CHORD) for m in (False, True)]
    versions = [[prepare(rows, *way) for way in ways] for rows in recordings if len(rows) > 3]
    device = getattr(options, "device", "cpu")
    model = Joint(options.width, options.layers).to(device)
    plain = {id(p) for n, p in model.named_parameters() if p.ndim < 2 or "relation" in n}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if (id(p) in plain) == flag],
         "weight_decay": 0 if flag else .01} for flag in (False, True)], lr=options.rate)
    total, done = options.epochs*(2 + len(chunks(versions, random.Random(0)))), 0
    for epoch in range(options.epochs):
        sums = np.zeros(3)
        for group in chunks(versions, rng):
            for part in optimizer.param_groups:
                part["lr"] = options.rate*max(.02, min(1, done/100 + .1)*(1 - done/total))
            done += 1
            inputs = [v.to(device) for v in collate(group)]
            size = inputs[0].shape[1]
            state = model.encode(*inputs)
            odds = model.hand(model.drop(state))[..., 0]
            hand = pad([c[6] for c in group], size, "f4").to(device)
            finger = pad([c[7] for c in group], size, int, -1).to(device)
            known = finger >= 0
            first = nn.functional.binary_cross_entropy_with_logits(odds[known], hand[known])
            digit = nn.functional.cross_entropy(model.digit(model.drop(state))[known],
                                                (finger + 5*hand.long())[known])
            chosen = (odds > 0).cpu().numpy()
            lefts = [chosen[i, :len(c[0])].astype(int) if rng.random() < OWN and epoch else c[6]
                     for i, c in enumerate(group)]
            second = finger_loss(model, state, group, lefts)
            value = first + second + DIGIT*digit
            value = value + 1e-4*(model.pair.square().sum() + model.triple.square().sum())
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            sums += [first.item(), second.item(), digit.item()]
        if watch:
            watch(epoch, done, sums/len(chunks(versions, random.Random(0))))
    return model.eval()


def restore(path):
    """A saved network, of the default size, on the CPU."""
    model = Joint()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, rows):
    """Log-odds of the left hand, and finger probabilities on the chosen hand and on the labelled one."""
    item = prepare(rows, 0, False)
    size, states, device = len(rows), [], next(model.parameters()).device
    stride = WINDOW - 2*MARGIN
    for a in range(0, size, stride):
        low, high = max(0, a - MARGIN), min(size, a + stride + MARGIN)
        state = model.encode(*(v.to(device) for v in collate([tuple(v[low:high] for v in item)])))[0]
        states.append(state[a - low:min(size, a + stride) - low])
    state = torch.cat(states)
    odds = model.hand(state)[:, 0].cpu().numpy()
    result = []
    for left in ((odds > 0).astype(int), item[6]):
        p = np.full((size, 5), .2, "f4")
        for side, mine, x, index in streams(item[2:], left):
            inputs = (v.to(device) for v in (
                torch.from_numpy(x)[None], torch.from_numpy(index)[None], torch.tensor([side == 1]),
                torch.ones(1, len(mine), dtype=bool)))
            scores = model.fingers(state[mine][None], *inputs)
            p[mine] = marginals(*(s[0].cpu() for s in scores)).numpy()
        back = np.empty_like(p)
        back[item[2]] = p
        result.append(back)
    left = np.empty(size, "f4")
    left[item[2]] = odds
    return left, *result


# Pieces of SKY-Piano that are also in works.json, by its name of the work.
SHARED = dict(
    chopin_minute_waltz='frédéric chopin: waltz in d-flat major, op. 64, no. 1, "minute waltz"',
    chopin_prelude_op28_no4="chopin op28", chopin_raindrop="chopin op28",
    clementi_op36_no1="m. clementi: sonatine op.36", mozart_k545_1="mozart k545",
    schubert_impromptu_op90_no4="franz schubert: impromptu in g-flat major, op. 90, no. 3, d. 899",
    schumann_fantasie_op_17_1st_movement="schumann op17",
    schumann_piano_concerto_op_54_1st_movement="r. schumann: piano concerto",
    schumann_traumerei="schumann op15", scriabin_sonata_no_2="a. scriabin: sonata no.2")
OTHER = ("badarzewska_maidens_prayer", "loudness_variation", "articulation_variation")
EXERCISE = ("fink_", "scale_", "arpeggio_", "broken_octave_", "octave_", "c_major_", "db_major_")


def sky(folder, works):
    """Training recordings of a cache of motion_model.py: their rows, and works like works.json.

    Left out: the recordings kept for scoring motion, works kept for the last test, and takes
    whose piece the data set does not name ("beethoven_1" could be any).
    """
    import motion_model
    names = {v["work"] for v in works.values()}
    if set(SHARED.values()) - names:
        raise ValueError(f"not in the works file: {sorted(set(SHARED.values()) - names)}")
    last = {v["work"] for v in works.values() if v.get("role") == "final"}
    data, about = {}, {}
    for path, entry in motion_model.recordings(folder):
        piece = entry["piece"]
        work = SHARED.get(piece) or ("sky " + piece if piece in OTHER or piece.startswith(EXERCISE) else None)
        if entry["kind"] != "sky" or entry["split"] != "train" or work is None or work in last:
            continue
        with np.load(path) as z:
            data[path.stem] = [(on, off, int(pitch), int(left), int(finger))
                               for on, off, pitch, left, finger, _ in z["rows"].tolist()]
        about[path.stem] = dict(work=work, player=entry["player"], train=True)
    return data, about


def split_fold(rest, held, options):
    """The present way, trained on the same recordings."""
    hands = [hand_model.train(rest, seed, device=options.device).cpu() for seed in (options.seed, options.seed + 1)]
    common = dict(seed=options.seed, layers=4, chunk=96, device=options.device)
    networks = [encoder_study.train(rest, types.SimpleNamespace(**common, **kind)) for kind in (
        dict(encoder="lstm", across=False, width=256, epochs=6, rate=3e-3, warm=50),
        dict(encoder="mixed", across=True, width=128, epochs=10, rate=1e-3, warm=200))]
    out = {}
    for key, rows in held.items():
        left = hand_model.predict(hands, rows)
        found = [sum(encoder_study.predict(n, given, options.device) for n in networks)/len(networks)
                 for given in ([(*r[:3], int(h), r[4]) for r, h in zip(rows, left)], rows)]
        out[key] = (left*2. - 1, *found)
    return out, sum(p.numel() for m in (*hands, *networks) for p in m.parameters())


def run_fold(task):
    data, held, number, options, more, about = task
    began, rest = time.time(), [rows for k, rows in data.items() if k not in held]
    if more:
        # Other performances of a work that is scored here must not teach it.
        works = json.loads(options.works.read_text(encoding="utf-8"))
        scored = {works[k]["work"] for k in held}
        extra = [rows for k, rows in more.items() if about[k]["work"] not in scored]
        rest += extra
        print(f"fold {number}: {len(extra)} of {len(more)} SKY-Piano recordings, "
              f"{sum(map(len, extra))} notes", flush=True)
    here = {k: data[k] for k in held}
    if options.kind == "split":
        out, size = split_fold(rest, here, options)
        return out, size, time.time() - began

    def watch(epoch, steps, sums):
        print(f"fold {number} epoch {epoch}: {steps} steps, hand {sums[0]:.3f}, finger "
              f"{sums[1]:.3f}, digit {sums[2]:.3f}, {time.time() - began:.0f} s", flush=True)
    model = train(rest, options, watch)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, options.out/f"{options.name}.{number}.pt")
    return ({k: predict(model, rows) for k, rows in here.items()},
            sum(p.numel() for p in model.parameters()), time.time() - began)


def training_cache(options):
    """Which SKY-Piano cache was used, by the digest of its manifest."""
    if not options.sky:
        return {}
    import motion_model
    return dict(sky=motion_model.digest(motion_model.manifest(options.sky)))


def run(options):
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = load(options.pianovam, options.labels, works)
    options.out.mkdir(exist_ok=True)
    more, about = sky(options.sky, works) if options.sky else ({}, {})
    tasks = [(data, held, i, options, more, about) for i, held in enumerate(folds(works))
             if options.folds is None or i in options.folds]
    found = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for i, (out, size, seconds) in enumerate(pool.map(run_fold, tasks)):
            for k, v in out.items():
                found |= {f"{k}/{part}": a for part, a in zip(("left", "own", "given"), v)}
            print(f"{options.name} fold {tasks[i][2]}: {size} parameters, {seconds:.0f} s", flush=True)
    settings = {k: v for k, v in vars(options).items() if isinstance(v, (int, float, str))} | training_cache(options)
    keys = sorted({k.split("/")[0] for k in found})
    np.savez(options.out/f"{options.name}.npz", **found, identity=json.dumps(
        dict(**identity(data, works), scored=keys, settings=settings)),
        **{f"{k}/truth": np.array([(-1 if r[3] else 1)*r[4] for r in data[k]]) for k in keys})


def fit(options):
    """One network from all recordings marked for training, with a record of them."""
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data, began = load(options.pianovam, options.labels, works), time.time()
    more, about = sky(options.sky, works) if options.sky else ({}, {})
    data, works = data | more, works | about
    model = train(list(data.values()), options, lambda epoch, steps, sums: print(
        f"epoch {epoch}: {steps} steps, hand, finger, digit {sums.round(3)}, "
        f"{time.time() - began:.0f} s", flush=True))
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, options.out)
    settings = {k: v for k, v in vars(options).items() if isinstance(v, (int, float, str))} | training_cache(options)
    training_record.file(options.out).write_text(json.dumps(dict(
        model=hashlib.sha256(options.out.read_bytes()).hexdigest(),
        **training_record.about(data, options.works, works, **settings)), indent=1))


def report(options):
    works, first, right = json.loads(options.works.read_text(encoding="utf-8")), None, {}
    for name in options.names:
        with np.load(options.out/f"{name}.npz") as saved:
            about = json.loads(str(saved["identity"]))
            same = {k: about[k] for k in ("notes", "works", "folds", "scored")}
            if first not in (None, same):
                raise ValueError(f"{name} was made with other notes, works or folds")
            first = same
            right[name], total = defaultdict(dict), {}
            for k in about["scored"]:
                truth = saved[k + "/truth"]
                known, left = truth != 0, saved[k + "/left"] > 0
                hand = left == (truth < 0)
                own, given = (saved[f"{k}/{part}"].argmax(-1) + 1 == abs(truth) for part in ("own", "given"))
                total[k] = int(known.sum())
                for part, ok in (("hand", hand), ("hand and finger", hand & own), ("finger, hand given", given)):
                    right[name][part][k] = int((ok & known).sum())
    for title, keep in (("PianoVAM", lambda k: k[:2] != "fe"), ("FurElise", lambda k: k[:2] == "fe"),
                        ("all", lambda k: True)):
        groups = defaultdict(list)
        for k in filter(keep, total):
            groups[works[k]["work"]].append(k)
        count = sum(total[k] for g in groups.values() for k in g)
        print(f"{title}: {count} labels, {len(groups)} works")
        for part in ("hand", "hand and finger", "finger, hand given"):
            for name in options.names:
                v = right[name][part]
                low, high = interval(v, right[options.names[0]][part], total, list(groups.values()),
                                     np.random.default_rng(42))
                print(f"  {part:20} {sum(v[k] for g in groups.values() for k in g)/count*100:.2f}%  "
                      f"lead {low:+.2f} to {high:+.2f}  {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    for command in ("run", "fit"):
        c = commands.add_parser(command)
        for name in ("pianovam", "labels", "works", "out"):
            c.add_argument(name, type=Path)
        c.add_argument("--seed", type=int, default=0)
        c.add_argument("--width", type=int, default=160)
        c.add_argument("--layers", type=int, default=3)
        c.add_argument("--epochs", type=int, default=8)
        c.add_argument("--rate", type=float, default=2e-3)
        c.add_argument("--sky", type=Path, help="cache of motion_model.py: also learn from its SKY-Piano fingerings")
        c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if command == "run":
            c.add_argument("--name", required=True)
            c.add_argument("--kind", choices=("joint", "split"), default="joint")
            c.add_argument("--folds", type=int, nargs="+")
            c.add_argument("--jobs", type=int, default=4)
    c = commands.add_parser("report")
    c.add_argument("works", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("names", nargs="+")
    options = p.parse_args()
    {"run": run, "fit": fit, "report": report}[options.command](options)


if __name__ == "__main__":
    main()
