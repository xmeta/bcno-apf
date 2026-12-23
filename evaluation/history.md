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

## Refitting the BEM-1 weights: no gain shown

    python evaluation/history_checks.py refit ROOT split-audit.json out.json --binary target/release/bcno-apf

The default weights were set by hand before the history model existed. A nested
search tests whether they should change: in each outer fold, coordinate search
over the nine weights, scored on inner folds, then one score on the outer fold.
Refitted weights reach 77.1% against 76.9% (95% -0.5 to +0.9 points; ahead on 13
recordings, behind on 14, 11,904 notes), and the folds picked these weights:

    4 2 16 3  2 24  0 4 20
    8 4 32 6  0 24 12 4 40
    4 4  0 0 20 12  6 0  0
    2 1  8 2  2  6  3 2  5
    4 2  0 3  2 12  6 2 10

The defaults stay. The outer folds are the same ones used to choose the history
model, so this is exploratory too.

## Agreement of automatic with human labels

    python evaluation/history_checks.py labels ROOT split-audit.json out.json

On the 11 human-labelled recordings, 1,588 of the 1,800 human labels also have an
automatic label, and 1,520 of those (95.7%) are equal. No system was scored.

This does not establish the quality of the training labels. The other 212 notes
have no automatic label and may be the harder ones, and the human-labelled
recordings may differ from the training recordings. How much of the remaining
disagreement in cross-validation is label error is unknown.

Both checks ran with audit SHA-256 `066ce65c187d...`, and refit with binary
`d1d355530905...`. The scripts write full hashes and per-fold results; those files
stay outside the repository with the corpus.

## Speed

    python evaluation/speed.py BASELINE CANDIDATE out.json --history-model MODEL

Baseline is commit 79ef9b2 (binary `a44b916908d8...`), candidate the version that
adds this section (binary `d1d355530905...`). CPU time includes process start and
XML: median of 40 alternating runs on one shared machine. Peak memory is the
largest of 5 runs. The driver stops if any pair of outputs is not byte-identical.

| Synthetic right-hand score | Model | CPU before | CPU now | Peak memory before / now |
|---|---|---:|---:|---:|
| 1,509 notes, chords and overlaps | none | 45.8 ms | 33.6 ms | 8.6 / 8.6 MiB |
| 1,509 notes, chords and overlaps | history | 78.7 ms | 54.1 ms | 8.8 / 8.7 MiB |
| 3,000 notes, single line | none | 28.4 ms | 29.1 ms | 11.4 / 11.4 MiB |
| 3,000 notes, single line | history | 153.4 ms | 32.9 ms | 11.6 / 11.5 MiB |

Search states now use a cheaper hash, and single lines with a model use the
dedicated monophonic search. The hash does not resist inputs crafted to collide,
which could make a search very slow. Do not expose the CLI to untrusted scores
without a time limit.
