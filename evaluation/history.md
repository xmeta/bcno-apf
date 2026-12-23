# Finger-history model (2026-12-23)

`--history-model` adds the cost of an order-2 fingering HMM to BEM-1 inside the
same exact search. `src/bem/history.rs` defines the two tables. Costs are
natural-log probabilities with no fitted mixing weight: 100 units per nat, with
the BEM-1 weights multiplied by 10.

    python evaluation/history_cv.py ROOT split-audit.json target/release/bcno-apf out.json --chirality CLONE

The data are the 30 PianoVAM training recordings with automatic labels, split
into five folds by recording. Up to 12 random windows of at least 25 notes are
scored per recording: 28 recordings have such windows, 11,904 notes in total.

Results are exploratory (see Limits). "Relaxed" is the CLI default: a hand with
no fingering inside the hard limits is solved again with penalties. "Strict"
keeps the limits, and its failed windows count as incorrect.

| System | Agreement | Notes covered | Agreement where covered | Released notes / stretched pairs |
|---|---:|---:|---:|---:|
| BEM-1 strict | 63.4% | 10,058 | 75.0% | 0 / 0 |
| BEM-1 + history strict | 65.4% | 10,058 | 77.5% | 0 / 0 |
| BEM-1 relaxed | 74.4% | 11,904 | 74.4% | 107 / 1 (1 semitone) |
| BEM-1 + history relaxed | 76.9% | 11,904 | 76.9% | 108 / 0 |
| Nakamura HMM order 2 | 73.5% | 11,904 | 73.5% | not reported |

BEM-1 + history relaxed is +2.5 points over BEM-1 relaxed (95% paired recording
bootstrap +0.04 to +4.8, ahead on 20 of 28 recordings) and +3.4 over the HMM
(+0.1 to +6.4, 19 of 28). The HMM has no hand limits.

What is minimized: the BEM-1 cost times 10, plus the history cost, plus, only in
a relaxed solve, 10 times the BEM-1 penalty for each broken limit. The model
changes neither the hard limits nor when relaxation starts. Without `--beam`, the
search is exact for that objective. `test_oracle.py` checks this against a separate
Python enumeration of every path that reads the model file directly and covers
chords, held notes, both hands and relaxed cases. A second enumeration does the
same with all nine BEM-1 weights nonzero, using its own cost function.

Why combine them: on the same windows, BEM-1 is ahead on chords (80.3% against
74.6%) and the HMM on fast single notes (74.5% against 69.1%). One of the two is
right for 87.2% of notes.

Limits:

- The form of the model was chosen on these same folds, from about 20 variants
  and scales, without nested selection. The gain is therefore optimistic and the
  lower bounds are close to zero. Most history variants scored 76-77%.
- Labels are automatic. The 1,800 human labels have not been scored with this
  model, but they are not an untouched test: earlier systems were compared on
  them in [external.md](external.md). A final claim needs unused recordings
  whose compositions do not occur in training. None has been set aside yet.
- PianoVAM is CC-BY-NC-4.0. No trained model or corpus data is in this repository.
- `train-history` keeps only counts in memory besides the current score, and
  stops at 10 million notes.
- `history_cv.py` records the recordings and model hash of each fold. It needs a
  platform with `fork`, such as Linux.

## Refitting the BEM-1 weights: no gain

The default weights were set by hand before the history model existed. A nested
search tested whether they should change: in each outer fold, coordinate search
over the nine weights, scored on inner folds, then one score on the outer fold.
Refitted weights reach 77.1% against 76.9% (95% -0.5 to +0.9 points; ahead on 13
recordings, behind on 14), and each fold picked different weights. The defaults
stay.

## Quality of the automatic labels

On the 11 human-labelled recordings, 1,588 of the 1,800 human labels also have an
automatic label, and 95.7% of those agree exactly. This compares labels only; no
system was scored. Automatic labels are therefore good enough to show further
gains, and label noise explains only a small part of the remaining 23% error,
assuming the training recordings are labelled equally well.

## Speed

CPU time including process start and XML, median of 40 runs, one shared machine.
"Before" is the version that introduced the history model. Output is identical.

| Synthetic right-hand score | Model | Before | Now |
|---|---|---:|---:|
| 1,546 notes, chords and overlaps | none | 50.3 ms | 38.9 ms |
| 1,546 notes, chords and overlaps | history | 48.0 ms | 37.8 ms |
| 3,000 notes, single line | none | 22.7 ms | 23.5 ms |
| 3,000 notes, single line | history | 92.2 ms | 22.1 ms |

Search states now use a cheaper hash, and single lines with a model use the
dedicated monophonic search.
