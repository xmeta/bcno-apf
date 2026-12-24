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
--cross-weight 20 --release-on-block`; both ways use `--repair-midi` and one recurrent
fingering network per fold, trained on the same recordings as the two hand networks
(seeds 0 and 1). Both hands and fingers are read from the CLI's output.

| | PianoVAM, 317,063 labels | FürElise, 266,807 labels |
|---|---:|---:|
| Hand, split at middle C | 78.3% | 81.0% |
| Hand, `--auto-hands`, no answer counts as wrong | 63.5% | 56.7% |
| Hand, `--hand-model` | **91.2%** | **95.0%** |
| Labels answered, `--auto-hands` | 72.4% | 62.6% |
| Labels answered, `--hand-model` | 100% | 100% |
| Hand where `--auto-hands` answers, `--auto-hands` | 87.7% | 90.5% |
| the same labels, `--hand-model` | **90.6%** | **95.0%** |
| Hand and finger, `--auto-hands` | 43.6% | 40.5% |
| Hand and finger, `--hand-model` | **65.0%** | **70.2%** |
| Hand and finger where `--auto-hands` answers, `--auto-hands` | 60.2% | 64.7% |
| the same labels, `--hand-model` | **63.4%** | **69.3%** |

95% paired intervals over works for the lead of `--hand-model` over `--auto-hands`, in
points:

| | PianoVAM | FürElise |
|---|---:|---:|
| Hand, where `--auto-hands` answers | +1.6 to +4.1 | +3.4 to +5.7 |
| Hand and finger, where `--auto-hands` answers | +2.4 to +4.2 | +3.3 to +6.0 |
| Hand and finger, all labels | +16.3 to +26.1 | +25.6 to +33.9 |

Much of the last lead comes from passages where the beam search finds nothing; wider
beams or `--adaptive-beam` were not tried and may answer more.

## Repairs and relaxed limits

The network's own choice, on the same passages and times, has the same accuracy as the
CLI. The CLI gave 2 of 397,859 notes in PianoVAM and 14 of 326,601 in FürElise to the
other hand than the network in Python did. The causes were not told apart: splitting
impossible attacks again, MIDI repair, joining copies of a key, and the six digits that a
model file keeps of each weight can all change a hand. So all of these together, the split
included, hardly mattered in these performances. Exact chords of a score may be split
more often.

The hand choice does not look at held notes, and a hand often cannot hold every note for
as long as it sounds. The CLI then relaxes a limit, or fails with `--strict`:

| Passages of 300 notes | PianoVAM | FürElise |
|---|---:|---:|
| all | 1,365 | 1,162 |
| `--hand-model`: with a relaxed limit, or no answer with `--strict` | 926 (68%) | 826 (71%) |
| `--hand-model`: notes released early | 3,213 (0.8%) | 3,565 (1.1%) |
| `--hand-model`: pairs stretched too far | 1 | 1 |
| hands of the labels: with a relaxed limit | 1,083 (79%) | 533 (46%) |
| hands of the labels: notes released early | 12,488 (3.1%) | 1,955 (0.6%) |
| hands of the labels: pairs stretched too far | 133 | 0 |
| `--auto-hands`: no answer | 365 (27%) | 422 (36%) |

The hands of the labels were solved with one recurrent model trained on all recordings,
not per fold, so compare those rows only roughly. They show that relaxing is common even
with the hands given. On FürElise the hand model still causes more of it. `--auto-hands`
ran with `--release-on-block`, whose own early releases are not counted here.

A performance of 1,000 notes took 0.18 s of CPU with an 8 MB hand model, 0.31 s with
`--auto-hands` and 0.01 s with a fixed split, without a fingering network (medians of 9
runs on a busy shared machine).

Limits:

- With the hands given, the recurrent network reaches more ([history.md](history.md)), so
  hand errors still cost accuracy.
- All material is performed MIDI. Scores with exact chords were seen in training only as
  grouped onsets, and were not scored.
- Both corpora are CC-BY-NC-4.0: keep a trained model private.
