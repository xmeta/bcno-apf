"""Train the motion part on top of joint_model.py: notes in, fingers, hands and upper body out.

    python evaluation/motion_model.py cache CACHE --sky O:/SKY-Piano --elise COMPACT --labels LABELS --works works.json --mosa O:/Dataset/MOSA_dataset
    python evaluation/motion_model.py fit CACHE trunk.pt OUT.pt
    python evaluation/motion_model.py score CACHE OUT.pt --split piece player

The note network (joint_model.Joint) is read, never changed: fingering comes first, so
motion must not cost any of it. At 30 frames per second the decoder sees, for each hand,

    what each finger does (key, strike, release) and where the hand should be for it,
    the note network's state of the last note struck and of the next one, with the time to each,

and dilated convolutions reach about four seconds each way. Each data set has its own
last layer, because each measures other points: SKY-Piano 21 markers per hand and 9 upper
body joints, FurElise ten joints per hand, MOSA 18 upper body markers without fingers.
Hands are predicted relative to the place the fingering puts them. In the loss fingertips and
wrists count most and the head least (WEIGHTS).

`fit` keeps the step with the smallest hand error on what it watches: later steps learn the
habits of the training players and pieces. --watch-players and --watch-pieces take more SKY-Piano
recordings out of training to be watched. The step then counts watched players and watched pieces
alike, as the scored players and pieces are two different tests. The cache stays as it is; a note
network that was trained on these recordings has still seen their fingering.

SKY-Piano: players 7 and 16 and the pieces of PIECES are for scoring, player 13 for
watching the training. The works of BARRED are kept for another test and are not read
at all. `cache` writes manifest.json with these rules and the hashes of every source and
converted file; `fit` and `score` refuse a cache that does not match it. FurElise: only the recordings that works.json marks for training. Positions are mm
in SKY-Piano's frame: x falls towards the high keys, y towards the player, z up.
Data and models stay outside the repository. Needs numpy, pandas, scipy and torch, and mido for FurElise.
"""
import argparse
import copy
import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

import hand_limits
import joint_model
from window_model import black

HZ = 30
HAND = ["Wrist"] + [f + p for f in "TIMRL" for p in "MPDF"]
HAND[1:5] = ["TC", "TM", "TD", "TF"]
BODY = ("head_top", "head_base", "head_front", "neck", "pelvis",
        "l_shoulder", "l_elbow", "r_shoulder", "r_elbow")
PLAYERS, WATCH = (7, 16), (13,)
PIECES = ("bach_minuet_g", "scale_moderate", "fink_10_piano")
BARRED = ("bach_prelude_c_wtc1", "beethoven_moonlight_1", "beethoven_sonata_op_13_2nd_movement",
          "chopin_nocturne_op9_no2", "chopin_waltz_op18_eb", "chopin_waltz_op64_no2",
          "prokofiev_toccata_op_11")
POINTS = dict(sky=42 + len(BODY), elise=20, mosa=18)
HANDS = dict(sky=21, elise=10, mosa=0)  # points per hand, left hand first
SWAP = dict(sky=[*range(21, 42), *range(21), 42, 43, 44, 45, 46, 49, 50, 47, 48],
            elise=[*range(10, 20), *range(10)],
            mosa=[1, 0, 3, 2, 4, 5, 6, 7, 13, 14, 15, 16, 17, 8, 9, 10, 11, 12])
REACH = np.array([-62, -30, 0, 30, 60])  # mm from the middle of the hand to each finger, right hand
FIELDS, NOTE = 8, 48
WINDOW, BATCH = 256, 24


def weights(kind):
    """How much each point counts."""
    if kind == "sky":
        one = [2.] + [1, 1, 1, 2]*5
        return torch.tensor(one + one + [.1, .1, .1, .3, .3, .3, .5, .3, .5])
    if kind == "elise":
        return torch.tensor([2.]*5 + [1.]*5 + [2.]*5 + [1.]*5)
    return torch.tensor([.1]*4 + [.3]*4 + [.3, .5, 1, 1, .5]*2)


def key_x(pitch):
    """Middle of a key along the keyboard. D4 is in the middle of the mirror."""
    octave, step = np.divmod(np.asarray(pitch) - 60, 12)
    white = np.array([0, .5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6])[step] + 7*octave
    shift = np.array([0, 2.08, 0, -2.08, 0, 0, 3.125, 0, 0, 0, -3.125, 0])[step]
    return 61.609 - white*23.58 + shift


MIDDLE = float(key_x(62))


def role(row):
    if row["piece_id"] in BARRED:
        return "barred"
    if int(row["participant_id"]) in PLAYERS:
        return "player"
    if row["piece_id"] in PIECES:
        return "piece"
    return "watch" if int(row["participant_id"]) in WATCH else "train"


# What decides the content of a cache. Raise the format when the conversion changes.
RULES = dict(format=1, rate=HZ, players=list(PLAYERS), watch=list(WATCH), pieces=list(PIECES),
             barred=list(BARRED))


def digest(*paths):
    value = hashlib.sha256()
    for path in paths:
        value.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return value.hexdigest()


def every_fourth(path, columns):
    import pandas as pd
    with gzip.open(path, "rb") as f:
        text = f.readline() + b"".join(itertools.islice(f, 0, None, 120//HZ))
    return pd.read_csv(io.BytesIO(text), usecols=columns, dtype="float32")[columns].to_numpy(copy=True)


def sky(task):
    import pandas as pd
    folder, _, out, about = task
    found = []
    for kind, names in (("hand", [h + m for h in "LR" for m in HAND]), ("body", BODY)):
        columns = [f"{n}_{a}" for n in names for a in "xyz"]
        value = every_fourth(folder/f"{kind}.csv.gz", columns)
        value[every_fourth(folder/f"{kind}_suspect_mask.csv.gz", columns) != 0] = np.nan
        found.append(value.reshape(len(value), -1, 3))
    size = min(map(len, found))
    y = np.concatenate([v[:size] for v in found], 1)
    y[(np.abs(y) > 1200).any(-1)] = np.nan
    n = pd.read_csv(folder/"fingering.csv.gz")
    rows = np.column_stack([n.onset, np.maximum(n.offset, n.onset + .001), n.pitch, n.hand == "L",
                            n.finger, n.velocity]).astype(float)
    np.savez_compressed(out, y=y.astype("f4"), rows=rows, about=json.dumps(about))


def elise(task):
    import mido
    source, labels, out, about = task
    with np.load(source) as z:
        size = int(z["frames"] if "frames" in z.files else min(z["frames_motion"], z["frames_keys"]))
        points = np.concatenate([z["tips"][:size], z["dips"][:size]], 2).astype("f4")/10
        points[~z["valid"][:size]] = np.nan
        midi = z["midi"].tobytes()
    now, loud = 0, {}
    for event in mido.MidiFile(file=io.BytesIO(midi)):
        now += event.time
        if event.type == "note_on" and event.velocity:
            loud[round(now, 4), event.note] = event.velocity
    rows = np.array([[*r, loud.get((round(r[0], 4), r[2]), 64)] for r in labels], float)
    # Metres from the left end, keys .0235 apart, to SKY-Piano's frame; .0126 is the middle of A0.
    along = float(key_x(21)) - (points[..., 1] - 12.6)*23.58/23.5
    points = np.stack([along, points[..., 0] - 140, points[..., 2]], -1).reshape(size, 20, 3)
    at = np.arange(int(size/59.94*HZ))/HZ*59.94
    low = np.floor(at).astype(int).clip(0, size - 2)
    part = (at - low)[:, None, None]
    y = points[low]*(1 - part) + points[low + 1]*part
    np.savez_compressed(out, y=y.astype("f4"), rows=rows, about=json.dumps(about))


def mosa(task):
    folder, _, out, about = task
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import body_train
    motion, align, note = body_train.find_trial_files(str(folder))
    try:
        y = body_train.read_body_gt(motion)[::120//HZ].reshape(-1, 18, 3)
    except ValueError as error:
        print("left out", folder, error, flush=True)
        return
    on, off, pitch, hand = body_train.read_notes(align, note)
    rows = np.column_stack([on, off, pitch, hand == "L", np.zeros(len(on)), np.full(len(on), 64)])
    np.savez_compressed(out, y=y.astype("f4"), rows=rows[np.argsort(on, kind="stable")].astype(float),
                        about=json.dumps(about))


def entry(files, labels, out, about):
    """What the manifest says of a converted recording; out is None if it could not be converted."""
    return dict(about=about, source=digest(*files), file=digest(out) if out.exists() else None,
                labels=hashlib.sha256(json.dumps(labels).encode()).hexdigest())


def convert(task):
    make, files, (source, labels, out, about), known = task
    if known and known == entry(files, labels, out, about):
        return known, False
    out.unlink(missing_ok=True)
    make((source, labels, out, about))
    return entry(files, labels, out, about), True


def manifest(folder):
    return folder/"manifest.json"


def seal(folder, entries):
    """Write the manifest: the rules, and an entry for each converted file by its name."""
    manifest(folder).write_text(json.dumps(dict(rules=RULES, recordings=entries), indent=1))


def recordings(folder):
    """(path, about) of a cache whose files, rules and splits are those of its manifest and this code."""
    if not manifest(folder).exists():
        raise ValueError(f"{folder} has no manifest.json: make it again with the cache command")
    saved = json.loads(manifest(folder).read_text())
    if saved["rules"] != RULES:
        raise ValueError(f"{folder} was made with other rules: make it again with the cache command")
    entries = {k: v for k, v in saved["recordings"].items() if v["file"]}
    if {p.name for p in folder.glob("*.npz")} != set(entries):
        raise ValueError(f"{folder} does not hold the files of its manifest")
    result = []
    for name, value in sorted(entries.items()):
        path, about = folder/name, value["about"]
        with np.load(path) as z:
            if digest(path) != value["file"] or json.loads(str(z["about"])) != about:
                raise ValueError(f"{path} is not the file of the manifest")
        wanted = "train"
        if about["kind"] == "sky":
            wanted = role(dict(participant_id=about["player"].removeprefix("sky"), piece_id=about["piece"]))
        if wanted == "barred" or wanted != about["split"]:
            raise ValueError(f"{path} is marked {about['split']}, but the rules say {wanted}")
        result.append((path, about))
    return result


def cache(options):
    options.cache.mkdir(parents=True, exist_ok=True)
    jobs = []  # converter, source files, its arguments
    if options.sky:
        with (options.sky/"metadata/performances.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if {"hand", "body", "fingering"} <= set(row["modalities"].split()) and role(row) != "barred":
                    name, folder = "sky_" + row["path"].removeprefix("data/").replace("/", "_"), options.sky/row["path"]
                    files = [folder/f"{n}.csv.gz" for n in (
                        "hand", "hand_suspect_mask", "body", "body_suspect_mask", "fingering")]
                    jobs.append((sky, files, (folder, None, options.cache/f"{name}.npz", dict(
                        kind="sky", split=role(row), player="sky" + row["participant_id"],
                        piece=row["piece_id"], take=row["source_take"]))))
    if options.elise:
        works = json.loads(options.works.read_text(encoding="utf-8"))
        labels = json.loads(options.labels.read_text(encoding="utf-8"))
        for key, work in sorted(works.items()):
            if key.startswith("fe") and work["train"]:
                source = options.elise/f"{int(key[2:])}.npz"
                jobs.append((elise, [source], (source, labels[key[2:]], options.cache/f"elise_{key[2:]}.npz", dict(
                    kind="elise", split="train", player=work["player"], piece=work["work"], take=key))))
    if options.mosa:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
        import body_train
        for folder in body_train.list_trials(str(options.mosa)):
            piece, player, take = Path(folder).parts[-3:]
            files = body_train.find_trial_files(str(folder))
            jobs.append((mosa, files, (Path(folder), None, options.cache/f"mosa_{piece}_{player}_{take}.npz", dict(
                kind="mosa", split="train", player=player, piece=piece, take=take))))
    names = [args[2].name for _, _, args in jobs]
    strange = {p.name for p in options.cache.glob("*.npz")} - set(names)
    if strange:
        raise ValueError(f"{options.cache} holds {len(strange)} files that these sources do not give, "
                         f"such as {min(strange)}: use an empty folder")
    old = {}
    if manifest(options.cache).exists():
        saved = json.loads(manifest(options.cache).read_text())
        old = saved["recordings"] if saved["rules"] == RULES else {}
        manifest(options.cache).unlink()  # until all of it is right again
    entries, made = {}, 0
    with ProcessPoolExecutor(options.jobs) as pool:
        waiting = [pool.submit(convert, (*job, old.get(name))) for name, job in zip(names, jobs)]
        for i, (name, job) in enumerate(zip(names, waiting), 1):
            entries[name], new = job.result()
            made += new
            if i % 100 == 0:
                print(i, flush=True)
    seal(options.cache, entries)
    print(f"{made} recordings converted, {len(names) - made} kept", flush=True)


@torch.no_grad()
def read_notes(trunk, rows, own):
    """Hand, finger and state of each note in time order. `own` takes the network's fingering
    everywhere; otherwise only where the data has none."""
    order = np.lexsort((rows[:, 2], rows[:, 0]))
    rows = rows[order]
    plain = [(r[0], r[1], int(r[2]), int(r[3]), int(r[4])) for r in rows]
    item = joint_model.prepare(plain, 0, False)
    size, kept = len(rows), []
    stride = joint_model.WINDOW - 2*joint_model.MARGIN
    for a in range(0, size, stride):
        low, high = max(0, a - joint_model.MARGIN), min(size, a + stride + joint_model.MARGIN)
        state = trunk.encode(*joint_model.collate([tuple(v[low:high] for v in item)]))[0]
        kept.append(state[a - low:min(size, a + stride) - low])
    state = np.empty((size, kept[0].shape[1]), "f4")
    state[item[2]] = torch.cat(kept).numpy()
    left, chosen, given = joint_model.predict(trunk, plain)
    hand = (left > 0).astype(int) if own else rows[:, 3].astype(int)
    finger = (chosen if own else given).argmax(1)
    if not own:
        finger = np.where(rows[:, 4] > 0, rows[:, 4].astype(int) - 1, finger)
    return rows, hand, finger, state


def frames(rows, hand, finger, state, count):
    """Per hand (left first): what the fingers do, the hand's place, the notes around each frame.

    Returns fields (time, 2, 5*FIELDS + 6), place (time, 2) and the numbers of the last and the
    next note of each hand (time, 2, 2), where len(rows) stands for none.
    """
    fields = np.zeros((count, 2, 5*FIELDS + 6), "f4")
    place, near = np.zeros((count, 2), "f4"), np.full((count, 2, 2), len(rows))
    now = np.arange(count)/HZ
    for h in (0, 1):
        sign = 1 if h == 0 else -1
        mine = np.flatnonzero(hand == 1 - h)
        moment, touch = np.zeros((count, 2)), np.zeros((count, 5, FIELDS), "f4")
        centre = key_x(rows[mine, 2].astype(int)) - sign*REACH[finger[mine]]
        for i, c in zip(mine, centre):
            a = round(rows[i, 0]*HZ)
            b = max(a + 1, round(rows[i, 1]*HZ))
            if a >= count:
                continue
            moment[a:b] += (c, 1)
            moment[a] += (3*c, 3)
            f = finger[i]
            touch[a:b, f, :3] = 1, rows[i, 5]/100, black(int(rows[i, 2]))
            touch[a:b, f, 3] = c
            touch[a, f, 4] = 1
            if b < count:
                touch[b, f, 5] = 1
            # Coming notes of a finger show before they sound.
            c0 = max(0, a - HZ//2)
            touch[c0:a, f, 6] = np.maximum(touch[c0:a, f, 6], np.exp(-(a - np.arange(c0, a))/(HZ*.12)))
            touch[a:b, f, 7] = np.exp(-(np.arange(a, b) - a)/(HZ*.2))[:max(0, count - a)]
        fine = gaussian_filter1d(moment, 2.2, axis=0, mode="constant")
        slow = gaussian_filter1d(moment, 11, axis=0, mode="constant")
        rest = (slow[:, 0] + .02*(MIDDLE + sign*180))/(slow[:, 1] + .02)
        place[:, h] = (fine[:, 0] + .08*rest)/(fine[:, 1] + .08)
        touch[:, :, 3] = (touch[:, :, 3] - place[:, h, None])*touch[:, :, 0]/50
        fields[:, h, :5*FIELDS] = touch.reshape(count, -1)
        wait = np.full((count, 2), 9.)
        if len(mine):
            on = rows[mine, 0]
            next_ = np.searchsorted(on, now, "right")
            some = next_ > 0
            near[some, h, 0], wait[some, 0] = mine[next_[some] - 1], (now - on[(next_ - 1).clip(0)])[some]
            some = next_ < len(mine)
            near[some, h, 1] = mine[next_[some]]
            wait[some, 1] = (on[next_.clip(max=len(mine) - 1)] - now)[some]
        fields[:, h, -6:] = np.column_stack([
            np.exp(-wait/.1), np.exp(-wait/.6), fine[:, 1:], (place[:, h] - MIDDLE)[:, None]/400])
    return fields, place, near


class Motion(nn.Module):
    def __init__(self, state=160, width=192, drop=.15):
        super().__init__()
        self.note = nn.Linear(state, NOTE)
        self.enter = nn.Linear(2*(5*FIELDS + 6) + 4*NOTE, width)
        self.along = nn.ModuleList(nn.Conv1d(width, 2*width, 3, padding=d, dilation=d)
                                   for d in (1, 2, 4, 8, 16, 32)*2)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.along)
        self.leave = nn.ModuleList(nn.Linear(width, width) for _ in self.along)
        self.drop = nn.Dropout(drop)
        self.last = nn.LayerNorm(width)
        self.heads = nn.ModuleDict({k: nn.Linear(width, 3*n) for k, n in POINTS.items()})
        for k, n in POINTS.items():
            self.register_buffer("mean_" + k, torch.zeros(n, 3))
            self.register_buffer("scale_" + k, torch.ones(n, 3))

    def forward(self, fields, notes, kind):
        """fields (batch, time, ...), notes (batch, time, 2, 2, state); standardised positions."""
        x = torch.cat([fields.flatten(2), torch.relu(self.note(notes)).flatten(2)], -1)
        x = self.enter(self.drop(x))
        for along, norm, leave in zip(self.along, self.norms, self.leave):
            h = nn.functional.glu(along(norm(x).transpose(1, 2)), 1).transpose(1, 2)
            x = x + self.drop(leave(h))
        return self.heads[kind](self.last(x)).unflatten(-1, (-1, 3))


def relative(y, place, kind, sign):
    """Hands seen from the place the fingering puts them (sign -1), or back (sign +1)."""
    y = y.copy()
    n = HANDS[kind]
    for h in (0, 1):
        y[:, h*n:(h + 1)*n, 0] += sign*place[:, h, None]
    return y


def mirrored(rows, y, kind):
    """The recording in a mirror at D4, or None if a key falls off the piano (above G7)."""
    if ((124 - rows[:, 2] < 21) | (124 - rows[:, 2] > 108)).any():
        return None
    rows, y = rows.copy(), y[:, SWAP[kind]].copy()
    rows[:, 2], rows[:, 3] = 124 - rows[:, 2], 1 - rows[:, 3]
    y[..., 0] = 2*MIDDLE - y[..., 0]
    return rows, y


def read(task):
    """Inputs and target of one recording, plain and mirrored for training."""
    path, trunk, own, both = task
    torch.set_num_threads(1)
    with np.load(path) as z:
        rows, y, about = z["rows"], z["y"], json.loads(str(z["about"]))
    rows = rows[(rows[:, 2] >= 21) & (rows[:, 2] <= 108) & (rows[:, 0]*HZ < len(y) - 1)]
    if len(rows) < 4 or len(y) < HZ:
        return about, []
    model = joint_model.restore(trunk)
    result = []
    for r, t in filter(None, [(rows, y), mirrored(rows, y, about["kind"]) if both else None]):
        notes = read_notes(model, r, own)
        fields, place, near = frames(*notes, len(t))
        result.append((fields, place, near, notes[3].astype("f2"), t))
    return about, result


def gather(cache, trunk, splits, own=False, both=False, jobs=4, kinds=POINTS):
    paths = [path for path, about in recordings(cache) if about["split"] in splits and about["kind"] in kinds]
    with ProcessPoolExecutor(jobs) as pool:
        found = pool.map(read, [(p, trunk, own, both) for p in paths], chunksize=4)
        return [(p.stem, about, item) for p, (about, item) in zip(paths, found) if item]


def distance(found, target, weight):
    """Robust distance and the same of the steps between frames."""
    seen = torch.isfinite(target)
    miss = found - target.nan_to_num()
    weight = weight[:, None]

    def mean(v, ok):
        ok = ok*weight
        return (torch.sqrt(v.square() + .01)*ok).sum()/ok.sum().clamp(min=1)
    return mean(miss, seen) + .4*mean(miss.diff(dim=1), seen[:, 1:] & seen[:, :-1])


def position(model, fields, near, state, place, kind, device):
    """Predicted mm of a whole recording."""
    notes = np.concatenate([state, np.zeros((1, state.shape[1]), "f2")])[near]
    with torch.no_grad():
        out = model(torch.from_numpy(fields)[None].to(device),
                    torch.from_numpy(notes.astype("f4"))[None].to(device), kind)[0]
        out = out*getattr(model, "scale_" + kind) + getattr(model, "mean_" + kind)
    return relative(out.cpu().numpy(), place, kind, 1)


def smooth(y, kind):
    n = 2*HANDS[kind]
    return np.concatenate([gaussian_filter1d(y[:, :n], .03*HZ, axis=0),
                           gaussian_filter1d(y[:, n:], .08*HZ, axis=0)], 1)


GROUPS = dict(hand=[*range(42)], wrist=[0, 21], tips=[*range(4, 21, 4), *range(25, 42, 4)],
              body=[*range(42, 51)], elbows=[48, 50], head=[42, 43, 44])


def limited(y, limits):
    """SKY-Piano points with both hands kept inside the joint ranges of hand_limits.py."""
    y = y.astype(float)
    for side in (0, 1):
        part = slice(21*side, 21*side + 21)
        y[:, part] = hand_limits.project(y[:, part], side, limits)[0]
    return y


def errors(model, data, device, limits=None, keep=False):
    """Of SKY-Piano: mean distance in mm over all seen points and frames, the same of speeds in
    mm/s, and how much the points move against how much they moved, as the ratio of the spreads
    within a recording. A model that hardly moves has a small distance too, but a small ratio.
    `seen` counts the observed points behind the distance; what was never observed is None.

    With limits also the share of hands with a joint outside its range, in the prediction and in
    the observed motion; with keep the prediction is put inside the ranges first."""
    total, count = np.zeros((2, 51)), np.zeros((2, 51))
    spread = np.zeros((2, 51))
    broken = [[], []]
    for name, _, item in data:
        fields, place, near, state, y = item[0]
        found = smooth(position(model, fields, near, state, place, "sky", device), "sky")
        if limits and keep:
            found = limited(found, limits)
        if not np.isfinite(found).all():
            raise ValueError(f"the model gives no position in {name}")
        for i, v in enumerate((found, y) if limits else ()):  # one person each
            for side in (0, 1):
                hand = v[:, 21*side:21*side + 21]
                hand = hand[np.isfinite(hand).all((1, 2))]
                if len(hand):
                    broken[i].append(hand_limits.outside(hand, side, limits).any(1))
        for i, v in enumerate((found - y, np.diff(found - y, axis=0)*HZ)):
            v = np.linalg.norm(v, axis=-1)
            total[i] += np.nansum(v, 0)
            count[i] += np.isfinite(v).sum(0)
        for i, v in enumerate((np.where(np.isnan(y), np.nan, found), y)):
            seen = np.isfinite(v).all(-1)
            mean = np.where(seen[..., None], v, 0).sum(0)/np.maximum(1, seen.sum(0))[:, None]
            spread[i] += np.nansum((v - mean)**2, (0, 2))

    def part(value, by):
        return float(value/by) if by > 0 else None
    result = {name: part(np.concatenate(v).sum(), len(np.concatenate(v)))
              for name, v in zip(("outside", "observed outside"), broken) if v}
    for name, g in GROUPS.items():
        among = spread[1][g].sum()
        result[name] = dict(mm=part(total[0][g].sum(), count[0][g].sum()),
                            mm_per_s=part(total[1][g].sum(), count[1][g].sum()),
                            spread=part(np.sqrt(spread[0][g].sum()), np.sqrt(among)),
                            seen=int(count[0][g].sum()))
    return result


DIGITS = dict(mm=2, mm_per_s=2, spread=3)


def rounded(result):
    """errors() for reading. The choice of a step uses the numbers as they are."""
    return {k: {n: v if v is None or n == "seen" else round(v, DIGITS[n]) for n, v in found.items()}
            if isinstance(found, dict) else found if found is None else round(found, 4)
            for k, found in result.items()}


def held_to_watch(data, players, pieces):
    """(training, watched): the SKY-Piano recordings of these players or pieces leave the training."""
    players = {f"sky{p}" for p in players}
    for given, found, what in ((players, {a["player"] for _, a, _ in data if a["kind"] == "sky"}, "players"),
                               (set(pieces), {a["piece"] for _, a, _ in data if a["kind"] == "sky"}, "pieces")):
        if given - found:
            raise ValueError(f"no training recordings of the {what} {sorted(given - found)}")
    out = [a["kind"] == "sky" and (a["player"] in players or a["piece"] in pieces) for _, a, _ in data]
    return [v for v, o in zip(data, out) if not o], [v for v, o in zip(data, out) if o]


def parts(watch, players):
    """The watched recordings as new players and new pieces; one of them may be empty."""
    names = {f"sky{p}" for p in (*WATCH, *players)}
    found = [[v for v in watch if (v[1]["player"] in names) == new] for new in (True, False)]
    return [v for v in found if v]


def fit(options):
    torch.manual_seed(options.seed)
    rng, device = np.random.default_rng(options.seed), options.device
    began = time.time()
    kinds = options.kinds
    data = gather(options.cache, options.trunk, ("train",), both=True, jobs=options.jobs, kinds=kinds)
    watch = gather(options.cache, options.trunk, ("watch",), jobs=options.jobs, kinds=("sky",))
    players = getattr(options, "watch_players", None) or []
    pieces = getattr(options, "watch_pieces", None) or []
    data, held = held_to_watch(data, players, pieces)
    watch += held
    if not data or not watch:
        raise ValueError(f"{len(data)} recordings for training and {len(watch)} to watch: both are needed")
    watched = parts(watch, players) if players or pieces else [watch]
    print(f"{len(data)} recordings for training, {len(watch)} to watch, {time.time() - began:.0f} s", flush=True)
    model = Motion(data[0][2][0][3].shape[1], options.width).to(device)
    pools = {}
    for name, about, item in data:
        kind = about["kind"]
        for fields, place, near, state, y in item:
            y = relative(y, place, kind, -1)
            state = np.concatenate([state, np.zeros((1, state.shape[1]), "f2")])
            pools.setdefault(kind, []).append((fields, near, state, y))
    for kind, items in pools.items():
        y = np.concatenate([v[3] for v in items])
        mean = np.nanmean(y, 0)
        scale = np.maximum(np.nanstd(y, 0), 20)
        getattr(model, "mean_" + kind).copy_(torch.from_numpy(mean))
        getattr(model, "scale_" + kind).copy_(torch.from_numpy(scale))
        for i, (fields, near, state, t) in enumerate(items):
            items[i] = fields, near, state, ((t - mean)/scale).astype("f4")
        print(kind, len(items), "sequences,", len(y), "frames", flush=True)
    # Share of the batches of each data set; SKY-Piano is the one that is scored.
    share = {k: dict(sky=.6, elise=.25, mosa=.15)[k] for k in pools}
    names, chance = list(share), np.array([*share.values()])/sum(share.values())
    chances = {k: np.array([len(v[3]) for v in items], float) for k, items in pools.items()}
    chances = {k: v/v.sum() for k, v in chances.items()}
    counted = {k: weights(k).to(device) for k in pools}
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.rate, weight_decay=.01)
    running = {k: [] for k in names}
    steady, best = copy.deepcopy(model).eval(), np.inf
    trunk = torch.load(options.trunk, map_location="cpu", weights_only=True)
    for step in range(options.steps):
        for part in optimizer.param_groups:
            part["lr"] = options.rate*min(1, step/300 + .05)*max(.02, .5 + .5*np.cos(np.pi*step/options.steps))
        kind = names[rng.choice(len(names), p=chance)]
        batch = [np.zeros((BATCH, WINDOW, 2, 5*FIELDS + 6), "f4"),
                 np.zeros((BATCH, WINDOW, 2, 2, model.note.in_features), "f4"),
                 np.full((BATCH, WINDOW, POINTS[kind], 3), np.nan, "f4")]
        for j, i in enumerate(rng.choice(len(pools[kind]), BATCH, p=chances[kind])):
            fields, near, state, y = pools[kind][i]
            a = rng.integers(max(1, len(y) - WINDOW + 1))
            part = slice(a, a + WINDOW)
            size = len(y[part])
            batch[0][j, :size], batch[1][j, :size], batch[2][j, :size] = (
                fields[part], state[near[part]], y[part])
        fields, notes, target = (torch.from_numpy(v).to(device) for v in batch)
        value = distance(model(fields, notes, kind), target, counted[kind])
        optimizer.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        running[kind].append(value.item())
        # The mean of the last weights is steadier than the weights, and it is what is kept.
        share_old = min(.999, (step + 1)/(step + 10))
        with torch.no_grad():
            for old, new in zip(steady.parameters(), model.parameters()):
                old.lerp_(new, 1 - share_old)
        if (step + 1) % options.every == 0 or step + 1 == options.steps:
            # Not rounded: it chooses the step.
            results = [errors(steady, v, device) for v in watched]
            found = results[0] if len(results) == 1 else errors(steady, watch, device)
            seen = [v["hand"]["mm"] for v in results]
            wrong = None if None in seen else float(np.mean(seen))
            better = wrong is not None and wrong < best
            print(f"step {step + 1}: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in running.items() if v),
                  json.dumps(rounded(found)), *([f"players, pieces {np.round(seen, 2).tolist()}"] if len(seen) > 1 else []),
                  f"{time.time() - began:.0f} s", "kept" if better else "", flush=True)
            running = {k: [] for k in names}
            if better:
                best = wrong
                torch.save(dict(model=steady.state_dict(), cache=digest(manifest(options.cache)),
                                width=options.width, state=model.note.in_features, trunk=trunk,
                                settings={k: v for k, v in vars(options).items()
                                          if isinstance(v, (int, float, str, list))},
                                step=step + 1, watched=rounded(found),
                                # What the step was chosen by: the mean of the hand errors of these groups.
                                chosen=wrong, groups=[dict(recordings=[name for name, *_ in group],
                                                           mm=r["hand"]["mm"], seen=r["hand"].get("seen"))
                                                      for group, r in zip(watched, results)]), options.out)
    if not np.isfinite(best):
        raise ValueError("no observed hand to watch the training with: nothing was saved")


def restore(path, device):
    """The motion model, its note network, and the digest of the cache it was trained on."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Motion(saved["state"], saved["width"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved["trunk"], saved.get("cache")


def score(options):
    model, trunk, trained = restore(options.model, options.device)
    limits = json.loads(options.limits.read_text()) if options.limits else None
    here = digest(manifest(options.cache))
    # None: the model is from before caches had a manifest, so nobody can tell.
    print(json.dumps(dict(model=digest(options.model), cache=here, trained_on=trained,
                          same_cache=None if trained is None else trained == here,
                          limits=digest(options.limits) if options.limits else None)), flush=True)
    with tempfile.TemporaryDirectory() as folder:
        kept = Path(folder)/"trunk.pt"
        torch.save(trunk, kept)
        for split in options.split:
            for own in (False, True):
                data = gather(options.cache, kept, (split,), own=own, jobs=options.jobs, kinds=("sky",))
                for keep in (False, True) if limits else (False,):
                    print(json.dumps(dict(split=split, recordings=len(data),
                                          fingering="network" if own else "data", kept_in_range=keep,
                                          errors=rounded(errors(model, data, options.device, limits, keep)))),
                          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("cache")
    c.add_argument("cache", type=Path)
    for name in ("sky", "elise", "labels", "works", "mosa"):
        c.add_argument("--" + name, type=Path)
    c = commands.add_parser("fit")
    for name in ("cache", "trunk", "out"):
        c.add_argument(name, type=Path)
    c.add_argument("--kinds", nargs="+", choices=tuple(POINTS), default=list(POINTS))
    c.add_argument("--steps", type=int, default=12000)
    c.add_argument("--every", type=int, default=1000)
    c.add_argument("--width", type=int, default=192)
    c.add_argument("--rate", type=float, default=1e-3)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--watch-players", type=int, nargs="+", help="more players to watch and not to learn")
    c.add_argument("--watch-pieces", nargs="+", help="pieces to watch and not to learn")
    c = commands.add_parser("score")
    c.add_argument("cache", type=Path)
    c.add_argument("model", type=Path)
    c.add_argument("--split", nargs="+", choices=("watch", "piece", "player"), default=["piece", "player"])
    c.add_argument("--limits", type=Path, help="file of hand_limits.py: also count joints outside their range")
    for c in commands.choices.values():
        c.add_argument("--jobs", type=int, default=4)
        c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    options = p.parse_args()
    {"cache": cache, "fit": fit, "score": score}[options.command](options)


if __name__ == "__main__":
    main()
