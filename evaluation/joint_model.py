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

    A row with finger 0 says nothing for certain, not even the hand; one with -1 gives the hand
    alone, and becomes -2 here.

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
    def __init__(self, width=160, layers=3, heads=8, hidden=128, drop=.2, source=False):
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
        # With `source`, the finger steps are told when the notes are those of a printed score.
        # It starts at nothing and is not read by the hand step, so the flag does not change the hand
        # output of one set of weights. Training it still moves the shared encoder, and so the hand.
        self.adapter = None
        if source:
            self.adapter = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, width))
            nn.init.zeros_(self.adapter[2].weight)
            nn.init.zeros_(self.adapter[2].bias)

    def told(self, state, score):
        """The state for the finger steps; `score` is true, false or one flag per sequence."""
        if self.adapter is None:
            return state
        score = torch.as_tensor(score, device=state.device, dtype=state.dtype)
        return state + score.reshape(-1, *[1]*(state.ndim - 1))*self.adapter(state)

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
    if not y:
        return state.new_zeros(())
    size = max(map(len, y))
    mask = torch.arange(size)[None] < torch.tensor([len(v) for v in y])[:, None]
    here = state[torch.tensor(row, device=state.device)[:, None], pad(place, size, int).to(state.device)]
    x, index, y, left, mask = (v.to(state.device) for v in (
        pad(x, size, "f4"), pad(index, size, int), pad(y, size, int, -1), torch.tensor(side) == 1, mask))
    return loss(*model.fingers(here, x, index, left, mask), y, mask)


def prepare(rows, chord, mirror):
    found = ordered(rows, chord, mirror)
    x, _ = encode(list(zip(*found[1:4])))
    return (x.astype("f4"), attacks(found[1]), *found)


def chunks(versions, rng):
    result = []
    for choice in versions:
        item = choice[rng.randrange(len(choice))]
        size, shift = len(item[0]), rng.randrange(CHUNK)
        cuts = sorted({0, size, *range(min(shift, size), size, CHUNK)})
        result += [tuple(v[a:b] for v in item) for a, b in zip(cuts, cuts[1:])
                   if b - a > 3 and (item[7][a:b] != -1).sum() > 1]
    result.sort(key=lambda c: len(c[0]) + rng.random())
    groups = [result[i:i + BATCH] for i in range(0, len(result), BATCH)]
    rng.shuffle(groups)
    return groups


def train(recordings, options, watch=None, once=False, scores=None):
    """With `once` each recording is prepared in one way only, drawn by lot, to save memory.
    With --source, `scores` says of each recording whether it is a printed score."""
    torch.manual_seed(options.seed)
    torch.set_num_threads(1)
    rng = random.Random(options.seed)
    ways = [(c, m) for c in (0, CHORD) for m in (False, True)]
    scores = scores or [False]*len(recordings)
    versions = [[(*prepare(rows, *way), np.full(len(rows), score))
                 for way in (rng.sample(ways, 1) if once else ways)]
                for rows, score in zip(recordings, scores, strict=True) if len(rows) > 3]
    device = getattr(options, "device", "cpu")
    model = Joint(options.width, options.layers, source=getattr(options, "source", False))
    if getattr(options, "start", None):
        saved = torch.load(options.start, map_location="cpu", weights_only=True)
        missing, unknown = model.load_state_dict(saved, strict=False)
        if unknown or any(not k.startswith("adapter.") for k in missing):
            raise ValueError(f"{options.start} is another network: missing {missing}, unknown {unknown}")
    model.to(device)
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
            known, sure = finger >= 0, finger != -1
            first = nn.functional.binary_cross_entropy_with_logits(odds[sure], hand[sure])
            marked = model.told(state, [bool(c[8][0]) for c in group])
            digit = nn.functional.cross_entropy(model.digit(model.drop(marked))[known],
                                                (finger + 5*hand.long())[known], reduction="sum")/known.sum().clamp(min=1)
            chosen = (odds > 0).cpu().numpy()
            lefts = [chosen[i, :len(c[0])].astype(int) if rng.random() < OWN and epoch else c[6]
                     for i, c in enumerate(group)]
            second = finger_loss(model, marked, group, lefts)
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
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Joint(source=any(k.startswith("adapter.") for k in saved))
    model.load_state_dict(saved)
    return model.eval()


@torch.no_grad()
def predict(model, rows, score=False):
    """Log-odds of the left hand, and finger probabilities on the chosen hand and on the labelled one.

    With `score` the notes are those of a printed score, which a network with a source is told."""
    item = prepare(rows, 0, False)
    size, states, device = len(rows), [], next(model.parameters()).device
    stride = WINDOW - 2*MARGIN
    for a in range(0, size, stride):
        low, high = max(0, a - MARGIN), min(size, a + stride + MARGIN)
        state = model.encode(*(v.to(device) for v in collate([tuple(v[low:high] for v in item)])))[0]
        states.append(state[a - low:min(size, a + stride) - low])
    state = torch.cat(states)
    odds = model.hand(state)[:, 0].cpu().numpy()
    state = model.told(state[None], score)[0]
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


def mosa(folder, options, works):
    """The same for MOSA, where the staff gives the hand and nothing the finger.

    Its pieces have codes, not names, so takes that share a melody with a recording kept for the last
    test are left out here, and those that share one with a scored recording in run_fold. Codes whose
    takes share a melody count as one work, so that a fold cannot learn under one what it scores under
    another.
    """
    import motion_model
    import score_hands
    last = {k: v | dict(train=True) for k, v in works.items() if v.get("role") == "final"}
    known = score_hands.Known(map(score_hands.tune, load(options.pianovam, options.labels, last).values()))
    data, about = {}, {}
    for path, entry in motion_model.recordings(folder):
        if entry["kind"] != "mosa":
            continue
        with np.load(path) as z:
            rows = [(on, off, int(pitch), int(left), -1) for on, off, pitch, left, _, _ in z["rows"].tolist()]
        if known.share(score_hands.tune(rows)) <= score_hands.third_test.SHARED:
            data[path.stem] = rows
            about[path.stem] = dict(work="mosa " + entry["piece"], player="mosa " + entry["player"], train=True)
    return data, one_work(data, about, score_hands)


def one_work(data, about, score_hands):
    """`about` with one name, the first, for all works that share a melody."""
    tunes = {k: score_hands.tune(rows) for k, rows in data.items()}
    names = sorted({v["work"] for v in about.values()})
    name = dict(zip(names, names))
    for first in names:
        for other in names:
            if name[first] == name[other]:
                continue
            known = score_hands.Known([tunes[k] for k, v in about.items() if name[v["work"]] == name[first]])
            if any(known.share(tunes[k]) > score_hands.third_test.SHARED
                   for k, v in about.items() if v["work"] == other):
                old = name[other]
                name = {k: name[first] if v == old else v for k, v in name.items()}
    return {k: v | dict(work=name[v["work"]]) for k, v in about.items()}


def apart(about, number):
    """The MOSA pieces that fold `number` does not learn, so that overall.py can score them."""
    return sorted({v["work"] for v in about.values() if v["work"].startswith("mosa ")})[number::encoder_study.FOLDS]


def added(options, works):
    """All recordings beside those of the works file."""
    data, about = sky(options.sky, works) if options.sky else ({}, {})
    if options.mosa:
        more = mosa(options.sky, options, works)
        data, about = data | more[0], about | more[1]
    scores = printed(options)
    return data | scores[0], about | scores[1]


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


def beside(data, works, held, number, more, about):
    """The recordings of `more` that fold `number` learns beside those of the works file."""
    scored = {works[k]["work"] for k in held}
    extra = {k: rows for k, rows in more.items() if about[k]["work"] not in scored}
    if any(k.startswith("mosa") for k in extra):
        import score_hands
        known = score_hands.Known([score_hands.tune(data[k]) for k in held])
        left_out = apart(about, number)
        extra = {k: rows for k, rows in extra.items() if not k.startswith("mosa")
                 or known.share(score_hands.tune(rows)) <= score_hands.third_test.SHARED
                 and about[k]["work"] not in left_out}
    return extra


def rehanded(data, rest, number, options):
    """{recording of `rest`: its rows}, the notes of PianoVAM without a finger in new hands.

    Their hands were guessed by a vote of their neighbours. The network of --rehand that did not learn
    fold `number` gives them again, moved where a hand could not span what it holds by the reaches of
    FurElise in `rest`; a note with a finger keeps its hand. The held recordings keep the old hands, so
    that the run is scored on the same notes as any other. These notes teach no hand and no finger:
    what changes is the hand in whose sequence they are read.
    """
    import playable
    import reach_study
    model = restore(options.out/f"{options.rehand}.{number}.pt").to(options.device)
    allowed = playable.reaches([data[k] for k in rest if k.startswith("fe")])
    result, moved, total = {}, 0, 0
    for k in rest:
        rows = data[k]
        unknown = [i for i, r in enumerate(rows) if r[4] == 0]
        if k.startswith("fe") or not unknown:
            result[k] = rows
            continue
        signed = np.array([-r[4] if r[3] else r[4] for r in rows])
        hand = reach_study.ways(rows, signed, predict(model, rows)[0], allowed)["network, reachable"]
        result[k] = [r if r[4] else (*r[:3], int(h), r[4]) for r, h in zip(rows, hand)]
        moved += sum(int(hand[i]) != rows[i][3] for i in unknown)
        total += len(unknown)
    print(f"fold {number}: {moved} of {total} notes without a finger changed hands", flush=True)
    return result


def rehand_record(options, data, works):
    """The digests of the networks of --rehand, after checking that it was run on these notes and folds."""
    with np.load(options.out/f"{options.rehand}.npz") as saved:
        about = json.loads(str(saved["identity"]))
    now = json.loads(json.dumps(identity(data, works)))
    if any(about.get(k) != v for k, v in now.items()):
        raise ValueError(f"{options.rehand} was made with other notes, works or folds")
    found = {str(i): hashlib.sha256((options.out/f"{options.rehand}.{i}.pt").read_bytes()).hexdigest()
             for i in range(len(folds(works)))}
    if about.get("models") != found:
        raise ValueError(f"the networks of {options.rehand} are not recorded as those of its run")
    return found


def run_fold(task):
    data, held, number, options, more, about = task
    began, learned = time.time(), {k: rows for k, rows in data.items() if k not in held}
    if getattr(options, "rehand", None):
        learned = rehanded(data, learned, number, options)
    rest, extra = list(learned.values()), {}
    if more:
        # Other performances of a work that is scored here must not teach it.
        works = json.loads(options.works.read_text(encoding="utf-8"))
        extra = beside(data, works, held, number, more, about)
        rest += extra.values()
        for kind in ("sky", "mosa", "printed"):
            mine = [len(v) for k, v in extra.items() if k.startswith(kind)]
            print(f"fold {number}: {len(mine)} of {sum(k.startswith(kind) for k in more)} recordings of {kind}, "
                  f"{sum(mine)} notes", flush=True)
    here = {k: data[k] for k in held}
    if options.kind == "split":
        out, size = split_fold(rest, here, options)
        return out, size, time.time() - began

    def watch(epoch, steps, sums):
        print(f"fold {number} epoch {epoch}: {steps} steps, hand {sums[0]:.3f}, finger "
              f"{sums[1]:.3f}, digit {sums[2]:.3f}, {time.time() - began:.0f} s", flush=True)
    told = [False]*(len(rest) - len(extra)) + [k.startswith("printed") for k in extra]
    model = train(rest, options, watch, scores=told)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, options.out/f"{options.name}.{number}.pt")
    return ({k: predict(model, rows) for k, rows in here.items()},
            sum(p.numel() for p in model.parameters()), time.time() - began)


def sources(options):
    """Which SKY-Piano cache and first network were used, by their digests."""
    start = dict(start=hashlib.sha256(options.start.read_bytes()).hexdigest()) if options.start else {}
    if getattr(options, "printed", None):
        start |= dict(printed=hashlib.sha256(options.printed.read_bytes()).hexdigest())
    if not options.sky:
        return start
    import motion_model
    return start | dict(sky=motion_model.digest(motion_model.manifest(options.sky)))


def kept_apart(options, record, path):
    """Fail unless scores_hands.py, as `record` says, kept apart what this run scores."""
    wanted = dict(works=options.works, labels=options.labels)
    for key, path in wanted.items():
        if record.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path} was made with another {key} file")
    if options.sky and record.get("sky") != sources(options)["sky"]:
        raise ValueError(f"{path} was made without keeping this SKY-Piano and MOSA cache apart")
    return record


def pretraining(options):
    """The record of the network given as --start."""
    if not options.start:
        return None
    return kept_apart(options, training_record.load(options.start), options.start)


def check_scores(rows, size, path):
    """Fail unless the rows are those of score_hands.py: int() would hide a broken file."""
    fine = (rows.ndim == 2 and rows.shape[1] == 5 and size.ndim == 1 and size.dtype.kind in "iu"
            and (size > 0).all() and size.sum() == len(rows) and np.isfinite(rows).all())
    if fine:
        on, off, pitch, hand, finger = rows.T
        fine = ((on >= 0).all() and (off > on).all() and np.isin(pitch, np.arange(21, 109)).all()
                and np.isin(hand, (0, 1)).all() and np.isin(finger, (-1, 0, 1, 2, 3, 4, 5)).all())
    if not fine:
        raise ValueError(f"{path} does not hold scores of score_hands.py")


def printed(options):
    """Scores of score_hands.py that print some fingers, --repeat times each, and their record."""
    if not getattr(options, "printed", None):
        return {}, {}, None
    with np.load(options.printed) as saved:
        rows, size, record = saved["rows"], saved["size"], json.loads(str(saved["about"]))
    kept_apart(options, record, options.printed)
    if options.repeat < 1:
        raise ValueError("--repeat must be at least 1")
    check_scores(rows, size, options.printed)
    data, ends = {}, np.cumsum(size)
    for i, (end, count) in enumerate(zip(ends, size)):
        part = rows[end - count:end]
        if (part[:, 4] > 0).any():
            notes = [(on, off, int(p), int(h), int(f)) for on, off, p, h, f in part.tolist()]
            if options.fingers_only:  # no loss; finger_loss still reads them in the hand of their staff
                notes = [(*v[:4], max(v[4], 0)) for v in notes]
            data |= {f"printed_{i}_{n}": notes for n in range(options.repeat)}
    if not data:
        raise ValueError(f"no fingers in {options.printed}")
    return data, {k: dict(work="printed", player="printed", train=True) for k in data}, record


def run(options):
    pretrained, scores = pretraining(options), printed(options)[2]
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = load(options.pianovam, options.labels, works)
    options.out.mkdir(exist_ok=True)
    rehand = rehand_record(options, data, works) if getattr(options, "rehand", None) else None
    more, about = added(options, works)
    tasks = [(data, held, i, options, more, about) for i, held in enumerate(folds(works))
             if options.folds is None or i in options.folds]
    found = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for i, (out, size, seconds) in enumerate(pool.map(run_fold, tasks)):
            for k, v in out.items():
                found |= {f"{k}/{part}": a for part, a in zip(("left", "own", "given"), v)}
            print(f"{options.name} fold {tasks[i][2]}: {size} parameters, {seconds:.0f} s", flush=True)
    settings = {k: v for k, v in vars(options).items() if isinstance(v, (int, float, str))} | sources(options)
    keys = sorted({k.split("/")[0] for k in found})
    np.savez(options.out/f"{options.name}.npz", **found, identity=json.dumps(
        dict(**identity(data, works), scored=keys, settings=settings, pretrained=pretrained, printed=scores,
             rehand=rehand,
             mosa=[apart(about, i) for i in range(len(folds(works)))] if options.mosa else None,
             models={i: hashlib.sha256((options.out/f"{options.name}.{i}.pt").read_bytes()).hexdigest()
                     for _, _, i, *_ in tasks} if options.kind == "joint" else {})),
        **{f"{k}/truth": np.array([(-1 if r[3] else 1)*r[4] for r in data[k]]) for k in keys})


def fit(options):
    """One network from all recordings marked for training, with a record of them."""
    pretraining(options)
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data, began = load(options.pianovam, options.labels, works), time.time()
    more, about = added(options, works)
    data, works = data | more, works | about
    model = train(list(data.values()), options, lambda epoch, steps, sums: print(
        f"epoch {epoch}: {steps} steps, hand, finger, digit {sums.round(3)}, "
        f"{time.time() - began:.0f} s", flush=True), scores=[k.startswith("printed") for k in data])
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, options.out)
    settings = {k: v for k, v in vars(options).items() if isinstance(v, (int, float, str))} | sources(options)
    training_record.file(options.out).write_text(json.dumps(dict(
        model=hashlib.sha256(options.out.read_bytes()).hexdigest(),
        **training_record.about(data, options.works, works, **settings)), indent=1))


def pretrain(options):
    """A network that has read scores (score_hands.py), to start `run` and `fit` from."""
    with np.load(options.scores) as saved:
        rows, size, about = saved["rows"], saved["size"], json.loads(str(saved["about"]))
    if about["works"] != hashlib.sha256(options.works.read_bytes()).hexdigest():
        raise ValueError(f"{options.scores} was made to keep other works apart")
    ends = np.cumsum(size)
    order = np.random.default_rng(options.seed).permutation(len(size))
    order = order[:np.searchsorted(np.cumsum(size[order]), options.notes) + 1]
    data = [[(on, off, int(p), int(h), int(f)) for on, off, p, h, f in rows[ends[i] - size[i]:ends[i]].tolist()]
            for i in order]
    del rows
    began = time.time()
    print(f"{len(data)} of {len(size)} scores, {sum(map(len, data))} notes", flush=True)
    model = train(data, options, lambda epoch, steps, sums: print(
        f"epoch {epoch}: {steps} steps, hand, finger, digit {sums.round(3)}, "
        f"{time.time() - began:.0f} s", flush=True), once=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, options.out)
    training_record.file(options.out).write_text(json.dumps(dict(
        about, model=hashlib.sha256(options.out.read_bytes()).hexdigest(),
        scores=hashlib.sha256(options.scores.read_bytes()).hexdigest()), indent=1))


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
    for command in ("run", "fit", "pretrain"):
        c = commands.add_parser(command)
        for name in ("scores", "works", "out") if command == "pretrain" else ("pianovam", "labels", "works", "out"):
            c.add_argument(name, type=Path)
        c.add_argument("--seed", type=int, default=0)
        c.add_argument("--width", type=int, default=160)
        c.add_argument("--layers", type=int, default=3)
        c.add_argument("--epochs", type=int, default=2 if command == "pretrain" else 8)
        c.add_argument("--rate", type=float, default=2e-3)
        c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if command == "pretrain":
            c.add_argument("--notes", type=int, default=6_000_000, help="read scores up to this many notes")
            continue
        c.add_argument("--start", type=Path, help="begin with this network, made by pretrain")
        c.add_argument("--sky", type=Path, help="cache of motion_model.py: also learn from its SKY-Piano fingerings")
        c.add_argument("--mosa", action="store_true", help="with --sky: also learn the hands of MOSA in that cache")
        c.add_argument("--printed", type=Path, help="file of score_hands.py: also learn its scores that print fingers")
        c.add_argument("--fingers-only", action="store_true",
                       help="no loss, not of the hand either, on the notes of --printed without a finger; "
                            "their staff still says which hand's sequence they are read in")
        c.add_argument("--source", action="store_true",
                       help="with --printed: tell the finger steps which notes are those of a score")
        c.add_argument("--repeat", type=int, default=8, help="how often each of the --printed scores is learned")
        if command == "run":
            c.add_argument("--name", required=True)
            c.add_argument("--kind", choices=("joint", "split"), default="joint")
            c.add_argument("--folds", type=int, nargs="+")
            c.add_argument("--rehand", help="name of a run in `out`: its networks give new hands to the PianoVAM "
                                            "notes without a finger that each fold learns")
            c.add_argument("--jobs", type=int, default=4)
    c = commands.add_parser("report")
    c.add_argument("works", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("names", nargs="+")
    options = p.parse_args()
    if getattr(options, "mosa", False) and not options.sky:
        p.error("--mosa needs --sky")
    if getattr(options, "source", False) and not options.printed:
        p.error("--source needs --printed")
    if getattr(options, "rehand", None) and options.rehand == options.name:
        p.error("--rehand needs a run of another --name")
    if getattr(options, "source", False) and getattr(options, "kind", "joint") == "split":
        p.error("--source is of the joint network, not of --kind split")
    {"run": run, "fit": fit, "pretrain": pretrain, "report": report}[options.command](options)


if __name__ == "__main__":
    main()
