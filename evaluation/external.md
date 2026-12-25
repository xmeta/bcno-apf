# External comparison and penalized fallback

## External systems on PianoVAM human labels (2026-12-23)

`external.py` gives every system the same labelled windows, hands and note
times, without finger labels. External code is imported at run time from local
clones; nothing from them is stored here (Chirality is AGPL-3.0-or-later,
PianoPlayer and ArGNN are MIT). Python needs numpy and torch.

    python evaluation/external.py ROOT split-audit.json target/release/bcno-apf out.json \
      --context-model MODEL --pianoplayer CLONE --chirality CLONE --rule-weights w.json --argnn CLONE

Repeat `--context-model` for multiple models. Reports use the file stem (the
filename without its final extension) as the model identity, with strict and
` relaxed` comparison labels. Use uniquely named model files whose generated
labels do not collide, including names such as `model` and `model relaxed`.
Ambiguous names are rejected before any corpus/model reads rather than silently
overwriting a comparison. Existing unambiguous labels and report format remain unchanged.

All 1,800 human labels (11 recordings) are the denominator; labels in failed or
excluded windows count as incorrect. "Where BEM-1 solves" covers the five
windows (900 labels) that BEM-1 solves. Intervals are paired bootstrap over the
11 recordings, difference from BEM-1 on all labels.

| System | All labels | Labels covered | Where BEM-1 solves | 95% interval vs BEM-1 | Onsets grouped (30 ms), all labels |
|---|---:|---:|---:|---|---:|
| BCNO classic | 41.1% | 1050 | 71.4% | -4.3 to +16.3 pt | 42.0% |
| BCNO BEM-1 strict | 37.9% | 900 | 75.9% | reference | 38.2% |
| BCNO BEM-2 strict, six trained models | 37.2-38.0% | 900 | 74.3-76.0% | see note | 35.9-38.4% |
| Nakamura HMM order 1 | 66.4% | 1798 | 76.0% | +11.7 to +47.7 pt | 66.8% |
| Nakamura HMM order 2 | 68.4% | 1798 | 77.3% | +13.6 to +49.6 pt | 69.1% |
| Nakamura HMM order 3 | 67.7% | 1798 | 75.9% | +12.7 to +49.2 pt | 68.4% |
| Parncutt rules, uniform weights | 66.6% | 1798 | 71.4% | +9.2 to +50.2 pt | 68.6% |
| Parncutt rules, PIG-learned weights | 67.4% | 1798 | 72.4% | +10.2 to +50.8 pt | 69.1% |
| ArLSTM, published checkpoints | 67.8% | 1798 | 72.0% | +10.2 to +52.2 pt | 68.2% |
| ArGNN, published checkpoints | 66.1% | 1798 | 69.3% | +8.2 to +50.8 pt | 66.6% |
| PianoPlayer 6fb0e21, hand size M | 45.7% | 1798 | 49.6% | -12.9 to +30.6 pt | 48.5% |

Note: this table uses the hard limits (`--strict`). There, no BEM-2 model is
distinguishable from BEM-1 except `complete`, which is lower (-1.8 to -0.1 pt).
Scores with the fallback are in the next section.

- The HMM implementation is Chirality cd9c54e, trained here on the 30 training
  recordings (automatic labels), with the hyperparameters published for PIG.
  It is not the authors' released parameter set.
- Parncutt weights are those published in Chirality `docs/experiments.md`.
  ArLSTM/ArGNN use d0d2f43 checkpoints and beam 10. These two
  systems were trained on other corpora, whose overlap with PianoVAM is unknown.
- The harness refuses clones that are not at the recorded commit and
  checkpoints or rule weights whose SHA-256 differs. Corpus files are checked
  against the audit hashes. Versions and hashes are written to the output.
- Chirality returns nothing for a hand part of at most `order` notes; the
  harness then uses the middle finger. No human label fell in such a part, so
  the HMM rows do not depend on this.
- Both onset treatments are reported because performed chords are not exactly
  simultaneous. Do not select a treatment per system from this table.
- These recordings have been scored in earlier exploratory runs, so this is a
  diagnostic baseline, not a fresh frozen test. No SOTA claim.
- Speed is not ranked here: BCNO time includes process start and XML, the others
  run in-process Python.

Training data only, 600 random windows of at least 25 notes: BEM-1 solves 497.
Grouping onsets and trimming every overlap with the next onset raises this to
531, so legato overlap alone does not explain most failures.

## Penalized fallback when no fingering satisfies the hard limits (2026-12-23)

When a hand has no path within the hard limits, the CLI now solves that hand
again with two penalties, in multiples of the weight sum: 4 for each earlier
note released early, 1 for each semitone beyond a practical span inside one
attack. Hands that were already feasible keep the same path and cost.
`--strict` restores the error; predict.py and pianovam_human.py use it, so the
earlier protocols are unchanged. Training and check-context keep hard limits.
Six or more simultaneous notes in one hand still fail.

The fallback runs only when the hard limits are shown to allow no path. If a
beam (`--beam N`) dropped states earlier, running out of states proves nothing,
so the CLI reports an error instead. Both searches share one transition budget
in the contextual model.

The written durations in the score are not edited, so a released note is an
instruction the score itself does not show. `--relaxation-report FILE.json`
lists each one: hand, pitch, finger, onset, written end and release tick, and
for stretches the two pitches, fingers and excess semitones. Times are in ticks,
with `ticks_per_quarter` given. The report names its input and output files by
FNV-1a 64 hash, which identifies them but is not tamper-proof. If the report
cannot be written, the score is removed and the command fails; if that removal
fails too, the error says so. This is not crash-atomic: a crash between the two
writes can leave a score without its report. The score is still marked, because
every relaxed output lists the same broken limits itself: in a leading XML
comment (`bcno-apf-relaxation-v1`) or, for MIDI input, in the JSON field
`relaxation`. Software that rewrites a score may drop comments. The list is
recomputed from note intervals without the search state, and the search result
is rejected if the two disagree. `test_oracle.py` checks it against a separate
Python enumeration, including that the total penalty is minimal.

Penalties were chosen on the 30 training recordings only (640 windows of at
least 25 notes, automatic labels). Of these, 111 had no hard solution; all 111
now return one, agreeing with 67.8% of labels. Agreement was 56.3% with release
penalty 0, 66.0% with 1, 67.5% with 2 and 67.7-67.8% with 4 and 16.

Human labels, same 1,800-label protocol as above, measured once afterwards:

| System | All labels | Labels covered | Onsets grouped (30 ms) |
|---|---:|---:|---:|
| BEM-1 strict | 37.9% | 900 | 38.2% |
| BEM-1 with fallback | 69.1% | 1798 | 69.4% |
| BEM-2 with fallback, six trained models | 68.4-69.7% | 1798 | 67.8-69.4% |
| Nakamura HMM order 2 | 68.4% | 1798 | 69.1% |

BEM-1 with fallback minus HMM order 2 is +0.6 points (95% paired recording
bootstrap -2.7 to +4.7); grouped, +0.4 (-4.1 to +4.9). This is parity within
uncertainty, not a win.

The six BEM-2 models span both sides of BEM-1. The highest raw score, 69.7%
(`combined-2b-150`), is +0.7 points over BEM-1 (-0.4 to +1.7) and the same model
is the lowest with grouped onsets (67.8%, -1.6 points, -5.9 to +1.2). So
training shows no demonstrated gain. Do not pick a model from this range: these
labels are not a validation set.

Across the human windows (1,940 notes) BEM-1 with fallback releases 11 notes
early and stretches no chord. The median shortening is 69 ms, but the longest is
3.2 s: a player would need the pedal there. Agreement with labels does not show
that a fingering is physically playable.

## Protocol v2 (2026-12-23)

The audit used here checks that the local files match its hashes and that no
human or training recording is missing. Its comparison with the upstream
release was by count only: the dataset host was not reachable from the
evaluation machine. `--verify-upstream` performs the full comparison on a
complete corpus copy. The binary and models are hashed before and after a run.

`external.py` was tightened after review: the output score must match the input
in every note id, pitch, duration, position and staff; predictions must have one
integer finger of the right sign per note; and intervals use every human label of each
recording, including two outside all windows. All systems except PianoPlayer
were scored again. Every accuracy is unchanged and interval ends move by at most
0.2 points. PianoPlayer is too slow to repeat within the time allowed; its
interval was recomputed from the saved v1 predictions' counts.
