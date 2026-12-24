# Learned choice of hands (2026-12-23)

`--hand-model` decides which hand plays each note from the whole passage, then solves
each hand like a fixed assignment. All results here are exploratory: the folds also served
to develop the model, and no unused test set was scored.

    python evaluation/hand_model.py run PIANOVAM LABELS works.json out.json --binary BINARY --fingers
    python evaluation/hand_model.py train PIANOVAM LABELS works.json model.hands

## Model

Two bidirectional LSTMs (two layers of 96 units each way) read all notes in onset, then
pitch order, with the neighbour inputs of the window network ([history.md](history.md)).
The mean of their log-odds gives the hand. `src/bem/hands.rs` then changes attacks that
one hand could not strike (over five keys or 15 semitones) at the least loss. It does not
look at held notes or at collisions between the hands.

## Comparison

221 recordings of PianoVAM and FürElise in four folds. No work is on both sides, and no
FürElise pianist; PianoVAM pianists do recur. Scales and exercises are left out. A note
is scored if it has a finger label; its hand comes from the same label. Labels are
automatic (PianoVAM) or derived from motion (FürElise), not human. Passages of 300 notes
go to the CLI as MIDI without hands. `--auto-hands` runs with `--beam 64
--cross-weight 20 --repair-midi --release-on-block`.

| | PianoVAM, 317,063 labels | FürElise, 266,807 labels |
|---|---:|---:|
| Hand, split at middle C | 78.3% | 81.0% |
| Hand, `--auto-hands`, no answer counts as wrong | 63.5% | 56.7% |
| Hand, `--hand-model` | **91.2%** | **94.9%** |
| Notes `--auto-hands` answers | 72.4% | 62.6% |
| Hand on those notes, `--auto-hands` | 87.7% | 90.5% |
| Hand on those notes, network of `--hand-model` | **90.7%** | **95.0%** |
| Hand and finger, `--auto-hands` + recurrent network | 43.6% | 40.6% |
| the same, on the notes it answers | 60.2% | 64.8% |
| Hand and finger, `--hand-model` + recurrent network | **65.0%** | **70.3%** |

95% paired intervals over works for the lead of the hand model: hand on the notes
`--auto-hands` answers, +1.2 to +4.4 points (PianoVAM) and +3.4 to +5.7 (FürElise);
hand and finger on all notes, +16.2 to +26.1 and +25.6 to +33.9. The hand model answered
every passage. Much of the last lead comes from passages where the beam search finds
nothing; wider beams or `--adaptive-beam` were not tried and may answer more.

The recurrent network was trained per fold on the same recordings as the hand model (one
network, seed 0; the hand model has seeds 0 and 1).

A performance of 1,000 notes took 0.18 s of CPU with an 8 MB hand model, 0.31 s with
`--auto-hands` and 0.01 s with a fixed split, without a fingering network (medians of 9
runs on a busy shared machine).

Limits:

- With the hands given, the recurrent network reaches more ([history.md](history.md)), so
  hand errors still cost accuracy.
- All material is performed MIDI. Scores with exact chords were seen in training only as
  grouped onsets, and were not scored.
- Both corpora are CC-BY-NC-4.0: keep a trained model private.
