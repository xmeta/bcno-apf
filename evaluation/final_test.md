# Final test

These rules were fixed before any of the test recordings was scored. The test is
`final_test.py`, and it is run once.

## Recordings

17 solo PianoVAM v1.2 recordings by four pianists who appear in no training
recording: 29,281 notes with automatic finger labels. They are all the solo recordings
by those pianists, except blurry ones and works that occur in a training or
human-labelled recording. They were chosen from metadata and label counts, without
looking at notes, labels or results. Each is a different work.

The list is private, like the corpus. The script checks its SHA-256 and refuses it if a
test recording was used before, a test work occurs in a training or human-labelled
recording, or a test pianist occurs in a training recording.

## Systems

| System | Trained on |
|---|---|
| BEM-1 + network, the system under test | 30 PianoVAM recordings |
| BEM-1 | nothing |
| BEM-1 + statistics | the same 30 |
| HMM order 2 (chirality) | the same 30 |
| ArLSTM, ArGNN (published checkpoints, beam 10) | other data, by their authors |

BCNO-APF runs with its default relaxation, so it always returns a fingering. All
settings are those of [history.md](history.md) and [external.md](external.md). The
script pins the SHA-256 of the binary (built from commit `8df32d1`), both models, the
recording list and the audit. The files are kept outside this repository.

## Scoring

- Every window of consecutive labelled notes is scored, with no sampling. Hands and
  timing are the same for all systems. Labels outside every window are not scored, and
  their number is reported for each recording.
- Agreement is correct notes divided by scored notes. A window a system fails on
  counts as incorrect.
- Differences get a 95% paired bootstrap interval over the 17 works (10,000 draws,
  seed 42). Agreement for each pianist is reported without an interval.

## What may be claimed

The network is called ahead of a system only if the lower end of that interval is above
zero, and ahead of all systems tested only if this holds for all five. Every result is
published, whatever it is.

Even then the claim is limited to agreement with PianoVAM's automatic labels, for these
17 works and four pianists. Two pianists have most of the notes, so the result
leans on them. ArLSTM and ArGNN were trained on other data, so a lead over them is not a
like-for-like comparison of methods. The labels come from hand tracking: they equal
95.7% of the 1,588 human labels that have one, on other recordings.

## Running it

    python evaluation/final_test.py ROOT split-audit.json recordings.json BINARY network.model statistics.model CHIRALITY ARGNN out.json

`--rehearse` scores five windows of each training recording instead, and never opens a
test recording. If the real run stops before it prints results, the fault may be fixed
and the run repeated, and this is stated with the result. After results are printed,
nothing is changed and scored again on these recordings.
