# Finger-history model (2026-12-23)

`--history-model` adds the cost of an order-2 fingering HMM to BEM-1 inside the
same exact search. `src/bem/history.rs` defines the two tables. Costs are
natural-log probabilities with no fitted mixing weight: 100 units per nat, with
the BEM-1 weights multiplied by 10.

    python evaluation/history_cv.py ROOT split-audit.json target/release/bcno-apf out.json --chirality CLONE

The data are the 30 PianoVAM training recordings with automatic labels, split
into five folds by recording. Up to 12 random windows of at least 25 notes are
scored per recording: 28 recordings have such windows, 11,904 notes in total.

| System | Agreement | Gain of the history model (95%) | Recordings behind it |
|---|---:|---:|---:|
| BEM-1 + history | 76.9% | - | - |
| BEM-1 | 74.4% | +2.5 pt (+0.04 to +4.8) | 20 of 28 |
| Nakamura HMM order 2 | 73.5% | +3.4 pt (+0.1 to +6.4) | 19 of 28 |

Intervals are paired bootstrap over recordings.

Why combine them: on the same windows, BEM-1 is ahead on chords (80.3% against
74.6%) and the HMM on fast single notes (74.5% against 69.1%). One of the two is
right for 87.2% of notes.

Limits:

- The form of the model was chosen on these same folds, from about 20 variants
  and scales, so the gain is somewhat optimistic and the lower bounds are close
  to zero. Most history variants scored 76-77%.
- Labels are automatic. The human labels have not been scored with this model,
  to keep them for the final test. No SOTA claim.
- The BEM-1 weights are the hand-set defaults, not refitted with the tables.
- PianoVAM is CC-BY-NC-4.0. No trained model or corpus data is in this repository.
- The search is slower: 79 ms against 45 ms for a synthetic 1,546-note right-hand
  score, including process start and XML (median of 7 runs, one machine).
