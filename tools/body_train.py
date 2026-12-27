#!/usr/bin/env python3
"""Train the upper-body motion model used by `bcno-apf motion --body` from MOSA.

MOSA (Music-mOtion-and-Semantic-Annotation dataset) has 120 Hz full-body marker
motion of pianists, piano key-corner markers, and note timing aligned to the
motion (align_notetime.csv + note.csv). It has no hand/finger markers and no
MIDI, so this model predicts only the upper body: head, trunk, shoulders,
elbows, wrists and hand markers (18 markers) from note events per hand.

Markers are converted to the keyboard frame defined by the four piano markers
(Rightant, Rightpost, Leftant, Leftpost): origin at their centre, x along the
keyboard from the Rightant-Leftant pair toward the pianist's left (low pitches
positive), y across the key depth from the (Rightant, Leftant) midpoint to the
(Rightpost, Leftpost) midpoint (toward the pianist), z up from the key surface
(same axes as SKY-Piano `motion`). In two recordings Rightpost and Leftpost are
swapped; the pair midpoints used here do not depend on that swap.

Training targets are centered per performer, so the model learns note-driven motion
instead of each performer's static pose. The mean pose of the training performers
is stored as the model offset (ymu) and added at inference.

Requires Python 3 with numpy, pandas and torch (CPU or CUDA).

Example:
  python tools/body_train.py --data O:/MOSA_dataset --out models/mosa-body.model
"""

import argparse
import bisect
import glob
import os
import time

import numpy as np
import pandas as pd
import torch

FPS = 120.0
BODY_MARKERS = [
    "RFHD",
    "LFHD",
    "RBHD",
    "LBHD",
    "C7",
    "T10",
    "CLAV",
    "STRN",
    "RSHO",
    "RELB",
    "RWRA",
    "RWRB",
    "RFIN",
    "LSHO",
    "LELB",
    "LWRA",
    "LWRB",
    "LFIN",
]
PNO_MARKERS = ["Rightant", "Rightpost", "Leftant", "Leftpost"]
# Key x(pitch) in the keyboard frame: physical white-key width 13.62 mm/semitone,
# centred at MIDI 64.5 (keyboard centre).
KEYX_A = -13.6192
KEYX_B = 878.4384
FEATS_HAND = 17
FEATS = FEATS_HAND * 2 + 7  # 41
OUT = len(BODY_MARKERS) * 3  # 54
HIDDEN = 256


def find_trial_files(t):
    motion = glob.glob(os.path.join(t, "*_motion.csv"))
    align = glob.glob(
        os.path.join(t, "annotation", "annotations", "*_align_notetime.csv")
    )
    note = glob.glob(os.path.join(t, "annotation", "annotations", "*_note.csv"))
    if not (motion and align and note):
        return None
    return motion[0], align[0], note[0]


def list_trials(data, participants="", exclude=""):
    root = os.path.join(data, "yp")
    trials = sorted(glob.glob(os.path.join(root, "*", "*", "t*")))
    keep = {v.strip() for v in participants.split(",") if v.strip()}
    drop = {v.strip() for v in exclude.split(",") if v.strip()}
    out = []
    for t in trials:
        perf = os.path.basename(os.path.dirname(t))
        if keep and perf not in keep:
            continue
        if perf in drop:
            continue
        if find_trial_files(t):
            out.append(t)
    return out


def read_body_gt(motion_csv):
    """Return (T, 54) upper-body markers in the keyboard frame (T frames)."""
    body_cols = [m + "_" + a for m in BODY_MARKERS for a in "XYZ"]
    cols = body_cols + [m + "_" + a for m in PNO_MARKERS for a in "XYZ"]
    raw = pd.read_csv(motion_csv, usecols=cols)
    P = {
        m: raw[[m + "_X", m + "_Y", m + "_Z"]].values.astype(np.float64)
        for m in PNO_MARKERS
    }
    c = (P["Rightant"] + P["Rightpost"] + P["Leftant"] + P["Leftpost"]) / 4.0
    # x: Rightant and Leftant are the two ends of the keyboard.
    u = P["Rightant"] - P["Leftant"]
    # y: keyboard depth, forward (ant) row midpoint minus back (post) row midpoint.
    # The ant/post names are swapped in some recordings, so orient the depth axis
    # toward the body: the mean body marker must have negative projection on d.
    d = (P["Rightant"] + P["Leftant"]) / 2.0 - (P["Rightpost"] + P["Leftpost"]) / 2.0
    body = (
        raw[body_cols].values.astype(np.float64).reshape(len(raw), len(BODY_MARKERS), 3)
    )
    to_body = np.nanmean((body - c[:, None, :]) * d[:, None, :])
    if to_body > 0.0:
        d = -d
    # x: orient the along-key axis so the right shoulder is on the positive side.
    if np.nanmean((body[:, 8] - body[:, 13]) * u) < 0.0:
        u = -u
    span = np.linalg.norm(u, axis=1).mean()
    depth_raw = np.linalg.norm(d, axis=1).mean()
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    d -= (d * u).sum(1, keepdims=True) * u
    depth = np.linalg.norm(d, axis=1).mean()
    if not (1100.0 < span < 1350.0 and 100.0 < depth_raw < 250.0 and depth > 80.0):
        raise ValueError(
            "piano marker geometry out of range (span %.0f, depth %.0f)"
            % (span, depth_raw)
        )
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.cross(u, d)
    p = body - c[:, None, :]
    out = np.stack(
        [
            -(p * u[:, None, :]).sum(2),
            -(p * d[:, None, :]).sum(2),
            (p * n[:, None, :]).sum(2),
        ],
        axis=2,
    )
    return out.reshape(len(raw), -1)


def read_notes(align_csv, note_csv):
    """Return (on, off, pitch, hand) from MOSA note timing and score annotations.

    Staff 0 is the right hand and staff 1 is the left hand (checked from pitch
    ranges). Notes that cannot be matched to a score note are dropped (~0.6%).
    """
    a = pd.read_csv(align_csv)
    n = pd.read_csv(note_csv)
    a["sp"] = a.score_position.round(2)
    n["sp"] = n.Onset.round(2)
    nn = n.drop_duplicates(["sp", "MIDI number"])[["sp", "MIDI number", "Staff"]]
    m = a.merge(
        nn, left_on=["sp", "midi_number"], right_on=["sp", "MIDI number"], how="left"
    )
    k = m.Staff.isna()
    if k.any():
        for idx in m.index[k]:
            r = m.loc[idx]
            cand = nn[nn.sp == r.sp]
            if len(cand):
                j = (cand["MIDI number"] - r.midi_number).abs().idxmin()
                m.loc[idx, "Staff"] = cand.loc[j, "Staff"]
    m = m[m.Staff.notna()]
    hand = np.where(m.Staff.values == 0, "R", "L")
    on = m.onset.values.astype(np.float64)
    off = m.offset.values.astype(np.float64)
    pitch = m.midi_number.values.astype(np.int32)
    ok = (off > on) & (on >= 0) & (pitch >= 21) & (pitch <= 108)
    return on[ok], off[ok], pitch[ok], hand[ok]


def active_stats(on, off, x, t_all):
    """Per-frame active note count, sum x, min x, max x on the frame grid t_all."""
    T = len(t_all)
    cnt = np.zeros(T)
    sx = np.zeros(T)
    mn = np.zeros(T)
    mx = np.zeros(T)
    if len(on) == 0:
        return cnt, sx, mn, mx
    s = np.searchsorted(t_all, on, side="left")
    e = np.searchsorted(t_all, off, side="left")
    ev = []
    for i in range(len(on)):
        if s[i] < e[i]:
            ev.append((int(s[i]), 1, float(x[i])))
            ev.append((int(e[i]), -1, float(x[i])))
    ev.sort(key=lambda z: (z[0], z[1]))
    active = []
    c = 0
    sxs = 0.0
    cur = 0
    k = 0
    ne = len(ev)
    while cur < T:
        while k < ne and ev[k][0] <= cur:
            _, dlt, xv = ev[k]
            if dlt > 0:
                bisect.insort(active, xv)
                c += 1
                sxs += xv
            else:
                j = bisect.bisect_left(active, xv)
                active.pop(j)
                c -= 1
                sxs -= xv
            k += 1
        nxt = ev[k][0] if k < ne else T
        if nxt > cur:
            cnt[cur:nxt] = c
            sx[cur:nxt] = sxs
            mn[cur:nxt] = active[0] if c > 0 else 0.0
            mx[cur:nxt] = active[-1] if c > 0 else 0.0
            cur = nxt
    return cnt, sx, mn, mx


def kernel_last(on, x, t, tau):
    n = len(t)
    if len(on) == 0:
        return np.zeros(n), np.zeros(n)
    ub = np.searchsorted(on, t, side="right")
    valid = ub > 0
    ii = np.clip(ub - 1, 0, len(on) - 1)
    age = np.where(valid, t - on[ii], 9.0)
    xx = np.where(valid, x[ii], 0.0)
    kk = np.exp(-np.maximum(age, 0.0) / tau) * valid
    return kk, kk * xx


def kernel_next(on, x, t, tau):
    n = len(t)
    if len(on) == 0:
        return np.zeros(n), np.zeros(n)
    lb = np.searchsorted(on, t, side="left")
    valid = lb < len(on)
    jj = np.clip(lb, 0, len(on) - 1)
    lead = np.where(valid, on[jj] - t, 9.0)
    xx = np.where(valid, x[jj], 0.0)
    kk = np.exp(-np.maximum(lead, 0.0) / tau) * valid
    return kk, kk * xx


def kernel_rel(off_sorted, x_sorted, t, tau):
    n = len(t)
    if len(off_sorted) == 0:
        return np.zeros(n), np.zeros(n)
    ub = np.searchsorted(off_sorted, t, side="right")
    valid = ub > 0
    kk = np.clip(ub - 1, 0, len(off_sorted) - 1)
    rel = np.where(valid, t - off_sorted[kk], 9.0)
    xx = np.where(valid, x_sorted[kk], 0.0)
    w = np.exp(-np.maximum(rel, 0.0) / tau) * valid
    return w, w * xx


def stream(on, off, pitch, x):
    o = np.lexsort((off, pitch, on))
    on, off, pitch, x = on[o], off[o], pitch[o], x[o]
    oo = np.lexsort((pitch, on, off))
    return on, off, x, off[oo], x[oo]


def feats_trial(on, off, pitch, hand, T, stride):
    """Return (n_frames, 41) features. Must match src/score/motion.rs BodyState."""
    t_all = np.arange(T) / FPS
    idx = np.arange(0, T, stride)
    t = t_all[idx]
    cols = []
    cnts = []
    means = []
    for h in "LR":
        s = hand == h
        if s.any():
            onh, offh, xh, offs, xs = stream(
                on[s], off[s], pitch[s], KEYX_A * pitch[s] + KEYX_B
            )
        else:
            onh = offh = xh = offs = xs = np.zeros(0)
        cnt, sx, mn, mx = active_stats(onh, offh, xh, t_all)
        mean = np.where(cnt > 0, sx / np.maximum(cnt, 1.0), 0.0)
        spread = mx - mn
        k04, k04x = kernel_last(onh, xh, t, 0.04)
        k15, k15x = kernel_last(onh, xh, t, 0.15)
        n08, n08x = kernel_next(onh, xh, t, 0.08)
        n25, n25x = kernel_next(onh, xh, t, 0.25)
        r12, r12x = kernel_rel(offs, xs, t, 0.12)
        r30, r30x = kernel_rel(offs, xs, t, 0.30)
        dens = (
            np.searchsorted(onh, t, side="right")
            - np.searchsorted(onh, t - 0.5, side="right")
        ).astype(np.float64)
        cols.append(
            np.column_stack(
                [
                    cnt[idx],
                    sx[idx],
                    mean[idx],
                    spread[idx],
                    k04,
                    k04x,
                    k15,
                    k15x,
                    n08,
                    n08x,
                    n25,
                    n25x,
                    r12,
                    r12x,
                    r30,
                    r30x,
                    dens,
                ]
            )
        )
        cnts.append(cnt)
        means.append(mean)
    both = (cnts[0] > 0) & (cnts[1] > 0)
    g_both = both.astype(np.float64)
    g_diff = np.where(both, means[1] - means[0], 0.0)
    g_total = cnts[0] + cnts[1]
    all_on = np.concatenate([on[hand == "L"], on[hand == "R"]])
    all_off = np.concatenate([off[hand == "L"], off[hand == "R"]])
    all_pitch = np.concatenate([pitch[hand == "L"], pitch[hand == "R"]])
    all_x = KEYX_A * all_pitch + KEYX_B
    o = np.lexsort((all_off, all_pitch, all_on))
    all_on, all_off, all_x = all_on[o], all_off[o], all_x[o]
    g08, g08x = kernel_last(all_on, all_x, t, 0.08)
    g25, g25x = kernel_last(all_on, all_x, t, 0.25)
    cols.append(
        np.column_stack([g_both[idx], g_diff[idx], g_total[idx], g08, g08x, g25, g25x])
    )
    return np.concatenate(cols, axis=1).astype(np.float32)


def collect(trials, stride, max_trials=0):
    """Return (X, Y centered per performer, mean pose of all training frames)."""
    X, Y, perf = [], [], []
    if max_trials > 0:
        trials = trials[:max_trials]
    for ti, tdir in enumerate(trials):
        motion, align, note = find_trial_files(tdir)
        on, off, pitch, hand = read_notes(align, note)
        if len(on) < 10:
            continue
        gt = read_body_gt(motion)
        T = len(gt)
        y = gt[np.arange(0, T, stride)]
        ok = np.isfinite(y).all(1)
        if not ok.any():
            continue
        x = feats_trial(on, off, pitch, hand, T, stride)
        X.append(x[ok])
        Y.append(y[ok])
        perf.append(np.full(int(ok.sum()), os.path.basename(os.path.dirname(tdir))))
        if (ti + 1) % 20 == 0:
            print(
                ".. %d trials, %d frames" % (ti + 1, sum(len(a) for a in X)), flush=True
            )
    if not X:
        raise SystemExit("no usable trials")
    X = np.concatenate(X)
    Y = np.concatenate(Y).astype(np.float64)
    perf = np.concatenate(perf)
    base = Y.mean(0)
    for p in np.unique(perf):
        idx = perf == p
        Y[idx] -= Y[idx].mean(0)
    return X, Y, base


def train_body(
    X, Y, base_pose, hidden, epochs, seed, device, batch=4096, lr=2e-3, wd=1e-4
):
    mu = X.mean(0).astype(np.float64)
    sd = X.std(0).astype(np.float64) + 1e-6
    ymuc = Y.mean(0).astype(np.float64)
    ymu = base_pose + ymuc
    ysd = Y.std(0).astype(np.float64) + 1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, OUT),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(((Y - ymuc) / ysd).astype(np.float32), device=device)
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


def write_model(path, net, mu, sd, ymu, ysd):
    st = net.state_dict()
    lines = [
        "MOSA-BODY-1",
        "keyx %s %s" % (fmt(KEYX_A), fmt(KEYX_B)),
        "mu " + flatten(mu),
        "sd " + flatten(sd),
        "ymu " + flatten(ymu),
        "ysd " + flatten(ysd),
        "w1 " + flatten(st["0.weight"].detach().cpu().numpy()),
        "b1 " + flatten(st["0.bias"].detach().cpu().numpy()),
        "w2 " + flatten(st["2.weight"].detach().cpu().numpy()),
        "b2 " + flatten(st["2.bias"].detach().cpu().numpy()),
        "w3 " + flatten(st["4.weight"].detach().cpu().numpy()),
        "b3 " + flatten(st["4.bias"].detach().cpu().numpy()),
        "end",
    ]
    with open(path, "w", newline="\n") as fp:
        fp.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data", required=True, help="MOSA_dataset root folder (contains yp/)"
    )
    ap.add_argument("--out", required=True, help="output model file")
    ap.add_argument(
        "--participants",
        default="",
        help="comma separated MOSA piano performers to use, e.g. yp01,yp02 (default: all)",
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="comma separated MOSA piano performers to leave out, e.g. yp08",
    )
    ap.add_argument(
        "--max-trials", type=int, default=0, help="limit number of trials (0=all)"
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=4,
        help="take every Nth 120 Hz frame while training (default 4)",
    )
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    t0 = time.time()
    trials = list_trials(args.data, args.participants, args.exclude)
    if not trials:
        raise SystemExit(
            "no MOSA piano trials found under %s" % os.path.join(args.data, "yp")
        )
    print("trials: %d" % len(trials), flush=True)
    X, Y, base_pose = collect(trials, max(1, args.stride), args.max_trials)
    print(
        "frames: %d, features: %d, outputs: %d (%.1f s)"
        % (len(X), X.shape[1], Y.shape[1], time.time() - t0),
        flush=True,
    )
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print("training on %s" % device, flush=True)
    net, mu, sd, ymu, ysd = train_body(
        X, Y, base_pose, args.hidden, args.epochs, args.seed, device
    )
    write_model(args.out, net, mu, sd, ymu, ysd)
    print(
        "wrote %s (%.1f s, %.2f MB)"
        % (args.out, time.time() - t0, os.path.getsize(args.out) / 1e6)
    )


if __name__ == "__main__":
    main()
