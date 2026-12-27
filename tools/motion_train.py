#!/usr/bin/env python3
"""Train the hand-motion model used by `bcno-apf motion` from SKY-Piano.

The model predicts, per hand and per frame, the wrist and five finger-base
markers from note events (hand, finger, onset, offset, pitch, velocity).
`bcno-apf motion` then solves each finger chain by IK so that a finger that
plays a note reaches the key contact point.

Requires Python 3 with numpy, pandas and torch (CPU or CUDA).

Example:
  python tools/motion_train.py --data O:/SKY-Piano --out models/sky-motion.model
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

FPS = 120.0
MARKERS = [
    "Wrist",
    "TC",
    "TM",
    "TD",
    "TF",
    "IM",
    "IP",
    "ID",
    "IF",
    "MM",
    "MP",
    "MD",
    "MF",
    "RM",
    "RP",
    "RD",
    "RF",
    "LM",
    "LP",
    "LD",
    "LF",
]
CHAIN = {
    1: ["TC", "TM", "TD", "TF"],
    2: ["IM", "IP", "ID", "IF"],
    3: ["MM", "MP", "MD", "MF"],
    4: ["RM", "RP", "RD", "RF"],
    5: ["LM", "LP", "LD", "LF"],
}
BASE = ["Wrist", "TC", "IM", "MM", "RM", "LM"]
LETTER = {"1": "T", "2": "I", "3": "M", "4": "R", "5": "L"}
FEATS = 77


def load_item(data, path):
    p = os.path.join(data, path)
    f = pd.read_csv(p + "/fingering.csv.gz")
    need = ["%sWrist_%s" % (h, a) for h in "LR" for a in "xyz"]
    need += ["%s%s_%s" % (h, n, a) for h in "LR" for n in MARKERS[1:] for a in "xyz"]
    h = pd.read_csv(p + "/hand_imputed.csv.gz", usecols=need)
    return f, h


def fit_xmap(data, items):
    """Fit key position x(pitch) = a * pitch + b from fingertips at note onset."""
    n = sp = sx = spp = spx = 0.0
    for it in items:
        f, h = load_item(data, it)
        for r in f.itertuples(index=False):
            k = int(round(r.onset * FPS)) + 6
            if k >= len(h):
                continue
            mk = "%s%sF_x" % (r.hand, LETTER[str(int(r.finger))])
            xv = h[mk].iloc[k]
            if np.isfinite(xv):
                p = float(r.pitch)
                n += 1
                sp += p
                sx += xv
                spp += p * p
                spx += p * xv
    den = n * spp - sp * sp
    a = (n * spx - sp * sx) / den
    b = (sx - a * sp) / n
    return float(a), float(b)


def notes_for(f, hand, keyx):
    d = {}
    ff = f[f.hand == hand]
    for fi in range(1, 6):
        g = ff[ff.finger == fi].sort_values("onset")
        d[fi] = (
            g.onset.values.astype(float),
            g.offset.values.astype(float),
            keyx[0] * g.pitch.values.astype(float) + keyx[1],
            g.velocity.values.astype(float),
        )
    return d


def feats_hand(notes, t):
    """Return (T, 77) features for one hand. Must match src/score/motion.rs."""
    n = len(t)
    cols = []
    acts, actxs = [], []
    hand_on, hand_off, hand_x = [], [], []
    for f in range(1, 6):
        on, off, x, vel = notes[f]
        hand_on.append(on)
        hand_off.append(off)
        hand_x.append(x)
        if len(on) == 0:
            cols.extend([np.zeros(n)] * 13)
            acts.append(np.zeros(n))
            actxs.append(np.zeros(n))
            continue
        idx = np.searchsorted(on, t, side="right") - 1
        valid = idx >= 0
        ii = np.clip(idx, 0, len(on) - 1)
        live = valid & (off[ii] > t)
        act = live.astype(float)
        actx = np.where(live, x[ii], 0.0)
        actv = np.where(live, vel[ii] / 127.0, 0.0)
        age = np.where(valid, t - on[ii], 9.0)
        k1 = np.exp(-np.maximum(age, 0) / 0.04) * valid
        k2 = np.exp(-np.maximum(age, 0) / 0.15) * valid
        xn_last = np.where(valid, x[ii], 0.0)
        ni = np.searchsorted(on, t, side="left")
        nv = ni < len(on)
        nii = np.clip(ni, 0, len(on) - 1)
        lead = np.where(nv, on[nii] - t, 9.0)
        n1 = np.exp(-np.maximum(lead, 0) / 0.08) * nv
        n2 = np.exp(-np.maximum(lead, 0) / 0.25) * nv
        xn_next = np.where(nv, x[nii], 0.0)
        oo = np.argsort(off)
        off_s = off[oo]
        x_s = x[oo]
        j = np.searchsorted(off_s, t, side="right") - 1
        has_e = j >= 0
        jj = np.clip(j, 0, len(on) - 1)
        rel = np.where(has_e, t - off_s[jj], 9.0)
        xe = x_s[jj] * has_e
        r1 = np.exp(-np.maximum(rel, 0) / 0.12) * has_e
        cols.extend(
            [
                act,
                actx,
                actv,
                k1,
                k1 * xn_last,
                k2,
                k2 * xn_last,
                n1,
                n1 * xn_next,
                n2,
                n2 * xn_next,
                r1,
                r1 * xe,
            ]
        )
        acts.append(act)
        actxs.append(actx)
    cnt = np.sum(acts, axis=0)
    sx = np.sum(actxs, axis=0)
    allon = np.concatenate(hand_on)
    allx = np.concatenate(hand_x)
    if len(allon):
        oo = np.argsort(allon)
        on_s = allon[oo]
        x_s = allx[oo]
        pos = np.searchsorted(on_s, t, side="left")
        posc = np.clip(pos, 0, len(on_s) - 1)
        dnext = np.where(pos < len(on_s), on_s[posc] - t, 1e9)
        xn = x_s[posc]
        dprev = np.where(pos > 0, t - on_s[np.clip(pos - 1, 0, len(on_s) - 1)], 1e9)
        xp = x_s[np.clip(pos - 1, 0, len(on_s) - 1)]
        nearest_x = np.where(dnext <= dprev, xn, xp)
        nearest_x = np.where((pos < len(on_s)) | (pos > 0), nearest_x, 0.0)
        hn = pos < len(on_s)
        hn1 = np.exp(-np.maximum(dnext, 0) / 0.10) * hn
        hn2 = np.exp(-np.maximum(dnext, 0) / 0.30) * hn
        hn_x = np.where(hn, xn, 0.0)
        idx = np.searchsorted(on_s, t, side="right") - 1
        hv = idx >= 0
        ii = np.clip(idx, 0, len(on_s) - 1)
        hage = np.where(hv, t - on_s[ii], 9.0)
        hk1 = np.exp(-np.maximum(hage, 0) / 0.08) * hv
        hk2 = np.exp(-np.maximum(hage, 0) / 0.25) * hv
        hk_x = np.where(hv, x_s[ii], 0.0)
        active_mean = np.where(cnt > 0, sx / np.maximum(cnt, 1), 0.0)
        cols.extend(
            [
                cnt,
                sx,
                active_mean,
                nearest_x,
                hn1,
                hn2,
                hn1 * hn_x,
                hn2 * hn_x,
                hk1,
                hk2,
                hk1 * hk_x,
                hk2 * hk_x,
            ]
        )
    else:
        cols.extend([np.zeros(n)] * 12)
    return np.column_stack(cols)


def targets(h, hand, names):
    return np.stack(
        [
            h["%s%s_%s" % (hand, nm, a)].values.astype(float)
            for nm in names
            for a in "xyz"
        ],
        axis=1,
    )


def collect(data, items, keyx, stride):
    D = {h: {"X": [], "Y": []} for h in "LR"}
    geo = {h: {f: {"len": [], "rest": []} for f in range(1, 6)} for h in "LR"}
    contact = {h: {f: [] for f in range(1, 6)} for h in "LR"}
    for path in items:
        f, h = load_item(data, path)
        T = len(h)
        t = np.arange(0, T, stride) / FPS
        for hand in "LR":
            X = feats_hand(notes_for(f, hand, keyx), t)
            Y = targets(h, hand, BASE).reshape(T, 18)[::stride]
            D[hand]["X"].append(X.astype(np.float32))
            D[hand]["Y"].append(Y.astype(np.float32))
            for fi in range(1, 6):
                cs = ["%s%s_%s" % (hand, x, a) for x in CHAIN[fi] for a in "xyz"]
                P = h[cs].values.astype(float).reshape(-1, 4, 3)
                P = P[np.isfinite(P).all((1, 2))]
                if len(P) < 10:
                    continue
                geo[hand][fi]["len"].append(
                    [
                        np.median(np.linalg.norm(P[:, i + 1] - P[:, i], axis=1))
                        for i in range(3)
                    ]
                )
                geo[hand][fi]["rest"].append(np.median(P[:, 1:] - P[:, 0:1], axis=0))
            # Contact point of the fingertip relative to the finger base marker at note onset + 50 ms.
            for r in f[f.hand == hand].itertuples(index=False):
                k = int(round(r.onset * FPS)) + 6
                if k >= T:
                    continue
                fi = int(r.finger)
                if not 1 <= fi <= 5:
                    continue
                tip = "%s%sF" % (hand, LETTER[str(fi)])
                base = "%s%s" % (hand, CHAIN[fi][0])
                ty = h["%s_y" % tip].iloc[k]
                tz = h["%s_z" % tip].iloc[k]
                by = h["%s_y" % base].iloc[k]
                bz = h["%s_z" % base].iloc[k]
                if (
                    np.isfinite(ty)
                    and np.isfinite(tz)
                    and np.isfinite(by)
                    and np.isfinite(bz)
                ):
                    contact[hand][fi].append((ty - by, tz - bz))
    for hand in "LR":
        D[hand]["X"] = np.concatenate(D[hand]["X"])
        D[hand]["Y"] = np.concatenate(D[hand]["Y"]).reshape(-1, 18)
    return D, geo, contact


def train_hand(X, Y, hidden, epochs, seed, device, batch=4096, lr=2e-3, wd=1e-4):
    ok = np.isfinite(Y).all(1)
    X, Y = X[ok], Y[ok]
    mu = X.mean(0).astype(np.float64)
    sd = X.std(0).astype(np.float64) + 1e-6
    ymu = Y.mean(0).astype(np.float64)
    ysd = Y.std(0).astype(np.float64) + 1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, 18),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(((Y - ymu) / ysd).astype(np.float32), device=device)
    n = len(xt)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            loss = ((net(xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        print(
            "  epoch %d rmse %.4f (normalized) rows %d"
            % (ep + 1, (total / n) ** 0.5, n),
            flush=True,
        )
    return net, mu, sd, ymu, ysd


def fmt(v):
    return "%.7g" % float(v)


def flatten(a):
    return " ".join(fmt(v) for v in np.asarray(a, dtype=np.float32).ravel())


def write_model(path, keyx, models, geo, contact):
    lines = ["SKY-MOTION-1"]
    lines.append("keyx %s %s" % (fmt(keyx[0]), fmt(keyx[1])))
    for hand in "LR":
        net, mu, sd, ymu, ysd = models[hand]
        st = net.state_dict()
        lines.append("hand %s" % hand)
        lines.append(
            "contact "
            + " ".join(
                fmt(v)
                for fi in range(1, 6)
                for v in np.median(np.array(contact[hand][fi]), axis=0)
            )
        )
        lines.append("mu " + flatten(mu))
        lines.append("sd " + flatten(sd))
        lines.append("ymu " + flatten(ymu))
        lines.append("ysd " + flatten(ysd))
        lines.append("w1 " + flatten(st["0.weight"].detach().cpu().numpy()))
        lines.append("b1 " + flatten(st["0.bias"].detach().cpu().numpy()))
        lines.append("w2 " + flatten(st["2.weight"].detach().cpu().numpy()))
        lines.append("b2 " + flatten(st["2.bias"].detach().cpu().numpy()))
        lines.append("w3 " + flatten(st["4.weight"].detach().cpu().numpy()))
        lines.append("b3 " + flatten(st["4.bias"].detach().cpu().numpy()))
        lens = [np.median(np.array(geo[hand][fi]["len"]), axis=0) for fi in range(1, 6)]
        rest = [
            np.median(np.array(geo[hand][fi]["rest"]), axis=0) for fi in range(1, 6)
        ]
        lines.append("lens " + flatten(lens))
        lines.append("rest " + flatten(rest))
    lines.append("end")
    with open(path, "w", newline="\n") as fp:
        fp.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data",
        required=True,
        help="SKY-Piano root folder (contains metadata/ and data/)",
    )
    ap.add_argument("--out", required=True, help="output model file")
    ap.add_argument(
        "--participants",
        default="",
        help="comma separated participant ids to use (default: all)",
    )
    ap.add_argument(
        "--exclude", default="", help="comma separated participant ids to leave out"
    )
    ap.add_argument(
        "--max-per-participant",
        type=int,
        default=0,
        help="limit performances per participant (0=all)",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=2,
        help="take every Nth 120 Hz frame while training (default 2)",
    )
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument(
        "--xmap-files",
        type=int,
        default=60,
        help="performances used to fit the key position map",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    t0 = time.time()
    meta = pd.read_csv(os.path.join(args.data, "metadata", "performances.csv"))
    sel = meta[
        meta.modalities.str.contains("hand_imputed")
        & meta.modalities.str.contains("midi")
    ].reset_index(drop=True)
    if args.participants:
        keep = {int(v) for v in args.participants.split(",") if v.strip()}
        sel = sel[sel.participant_id.isin(keep)]
    if args.exclude:
        drop = {int(v) for v in args.exclude.split(",") if v.strip()}
        sel = sel[~sel.participant_id.isin(drop)]
    items = []
    for r in sel.itertuples(index=False):
        p = os.path.join(args.data, r.path)
        if os.path.exists(p + "/fingering.csv.gz") and os.path.exists(
            p + "/hand_imputed.csv.gz"
        ):
            items.append(r.path)
    if args.max_per_participant > 0:
        kept, seen = [], {}
        for r in sel.itertuples(index=False):
            if r.path in items:
                c = seen.get(r.participant_id, 0)
                if c < args.max_per_participant:
                    kept.append(r.path)
                    seen[r.participant_id] = c + 1
        items = kept
    if not items:
        raise SystemExit("no performances with hand_imputed, fingering and midi")
    print(
        "performances: %d, participants: %s"
        % (
            len(items),
            sorted(sel[sel.path.isin(items)].participant_id.unique().tolist()),
        ),
        flush=True,
    )
    keyx = fit_xmap(args.data, items[: args.xmap_files])
    print(
        "key x(pitch) = %.4f * pitch + %.4f  (%.1f s)"
        % (keyx[0], keyx[1], time.time() - t0),
        flush=True,
    )
    D, geo, contact = collect(args.data, items, keyx, max(1, args.stride))
    print(
        "frames per hand: L %d, R %d; contact samples %d (%.1f s)"
        % (
            len(D["L"]["X"]),
            len(D["R"]["X"]),
            sum(len(v) for h in "LR" for v in contact[h].values()),
            time.time() - t0,
        ),
        flush=True,
    )
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    models = {}
    for hand in "LR":
        print("training hand %s on %s" % (hand, device), flush=True)
        models[hand] = train_hand(
            D[hand]["X"],
            D[hand]["Y"],
            args.hidden,
            args.epochs,
            args.seed + (0 if hand == "L" else 1),
            device,
        )
    write_model(args.out, keyx, models, geo, contact)
    print(
        "wrote %s (%.1f s, %.2f MB)"
        % (args.out, time.time() - t0, os.path.getsize(args.out) / 1e6)
    )


if __name__ == "__main__":
    main()
