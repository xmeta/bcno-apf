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

| System | Agreement | Notes covered | Agreement where covered | Released / stretched |
|---|---:|---:|---:|---:|
| BEM-1 strict | 63.4% | 10,058 | 75.0% | 0 / 0 |
| BEM-1 + history strict | 65.4% | 10,058 | 77.5% | 0 / 0 |
| BEM-1 relaxed | 74.4% | 11,904 | 74.4% | 107 / 1 |
| BEM-1 + history relaxed | 76.9% | 11,904 | 76.9% | 108 / 0 |
| Nakamura HMM order 2 | 73.5% | 11,904 | 73.5% | not checked |

BEM-1 + history relaxed is +2.5 points over BEM-1 relaxed (95% paired recording
bootstrap +0.04 to +4.8, ahead on 20 of 28 recordings) and +3.4 over the HMM
(+0.1 to +6.4, 19 of 28). The HMM has no hand limits.

What is minimized: the BEM-1 cost times 10, plus the history cost, plus, only in
a relaxed solve, 10 times the BEM-1 penalty for each broken limit. The model
changes neither the hard limits nor when relaxation starts. Without `--beam`, the
search is exact for that objective. `test_oracle.py` checks this against a separate
Python enumeration of every path that reads the model file directly and covers
chords, held notes, both hands and relaxed cases.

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
- The BEM-1 weights are the hand-set defaults, not refitted with the tables.
- PianoVAM is CC-BY-NC-4.0. No trained model or corpus data is in this repository.
- With a model the search is slower: 79 ms against 45 ms for a synthetic
  1,546-note right-hand score, including process start and XML (median of 7
  runs, one shared machine). Without a model, carrying the history field costs
  about 7% CPU time on that score (150 paired runs, noisy: interquartile range
  -7% to +19%); peak memory is unchanged at 14 MB.
- `train-history` keeps only counts in memory besides the current score, and
  stops at 10 million notes.
- `history_cv.py` records the recordings and model hash of each fold. It needs a
  platform with `fork`, such as Linux.
