"""Fine-tune the published ArLSTM and ArGNN on the recordings used for our own networks.

A lead over the published checkpoints alone could come from the data. The upstream
architecture and scheduled decoding (`forward_intermittent`) are used unchanged from a
local clone, starting at the published weights. Needs numpy and torch.
"""
import random
import sys

import numpy as np
import torch

from external import CHECKPOINTS, by_hand, verify_file
from recurrent_model import CHORD, parts

CHUNK, BATCH, EPOCHS, RATE = 64, 32, 4, 5e-4
LONGEST = 400  # notes decoded at once; ArGNN's graph grows with the square


def network(root, kind, hand):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from nns import common, seq2seq_model as s
    graph = kind == "ArGNN"
    model = s.seq2seq(common.emb_pitch() if graph else common.only_pitch(),
                      s.gnn_encoder(64) if graph else s.lstm_encoder(1), s.AR_decoder(64))
    file = root/"models"/f"{('right', 'left')[hand]}_{kind}.pth"
    verify_file(file, CHECKPOINTS[file.name])
    model.load_state_dict(torch.load(file, map_location="cpu",
                                     weights_only=False)["model_state_dict"])
    return model


def relations(onsets, size):
    """Adjacency of notes struck together or next, as external.neural builds it."""
    from nns.GGCN import edges_to_matrix
    at = {}
    for i, on in enumerate(onsets):
        at.setdefault(on, []).append(i)
    order = sorted(at)
    edges = [(i, j, "onset") for group in at.values() for i in group for j in group if i != j]
    edges += [(i, j, "next") for a, b in zip(order, order[1:]) for i in at[a] for j in at[b]]
    matrix, n = torch.zeros(4, size, size), len(onsets)
    matrix[:, :n, :n] = edges_to_matrix(edges, n) if edges else 0
    if not edges:
        matrix[2, :n, :n] = torch.eye(n)
    return matrix


def fit(task):
    """Weights of one network after fine-tuning on rows like those of recurrent_model."""
    root, kind, hand, recordings, epochs = task
    torch.manual_seed(0)
    random.seed(0)
    torch.set_num_threads(1)
    model = network(root, kind, hand)
    versions = [[([a for a, _, _ in notes], np.array([p for _, _, p in notes]) - 12*hand, y)
                 for rows in recordings
                 for mine, notes, y in parts(rows, chord) if rows[mine[0]][3] == hand]
                for chord in (0, CHORD)]
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = RATE*(1 - epoch/epochs)
        chunks = []
        for on, pitch, y in versions[epoch % 2]:
            for a in range(-random.randrange(CHUNK), len(y), CHUNK):
                cut = slice(max(a, 0), a + CHUNK)
                if len(y[cut]) > 4 and (y[cut] >= 0).sum() > 4:
                    chunks.append((on[cut], pitch[cut], y[cut]))
        random.shuffle(chunks)
        for i in range(0, len(chunks), BATCH):
            group = sorted(chunks[i:i + BATCH], key=lambda c: -len(c[2]))
            size = len(group[0][2])
            x, y = torch.zeros(len(group), size, 1), torch.full((len(group), size), -1)
            for j, (_, pitch, fingers) in enumerate(group):
                x[j, :len(pitch), 0] = torch.tensor(pitch/127)
                y[j, :len(pitch)] = torch.tensor(fingers)
            graph = (torch.stack([relations(on, size) for on, _, _ in group])
                     if kind == "ArGNN" else None)
            zero, lengths = torch.zeros_like(x), torch.tensor([len(c[2]) for c in group])
            scores = model.forward_intermittent(x, zero, zero, lengths, graph, y)
            value = torch.nn.functional.nll_loss(scores.flatten(0, 1), y.flatten(), ignore_index=-1)
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    return model.state_dict()


def predictor(root, kind, states=None, beam=10):
    """Predictor like external.neural, from fine-tuned weights or the published ones."""
    torch.set_num_threads(1)
    models = [network(root, kind, hand) for hand in (0, 1)]
    for hand, model in enumerate(models):
        if states:
            model.load_state_dict(states[hand])
        model.eval()

    def solve(notes, hand):
        found = []
        for i in range(0, len(notes), LONGEST):
            part = notes[i:i + LONGEST]
            pitch = [112 - n[2] if hand else n[2] for n in part]
            x = torch.tensor(pitch).float()[None, :, None]/127
            graph = relations([n[0] for n in part], len(part))[None] if kind == "ArGNN" else None
            zero = torch.zeros_like(x)
            with torch.no_grad():
                found += models[hand].decode_with_beam(
                    x, zero, zero, torch.IntTensor([len(part)]), graph, beam_k=beam)[0]
        return [f + 1 for f in found]
    return lambda notes: by_hand(notes, solve)
