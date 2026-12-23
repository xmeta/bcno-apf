# Final test

These rules were fixed before any of the test recordings was scored. The test is
`final_test.py`, and it is run once.

## Recordings

17 solo PianoVAM v1.2 recordings by four pianists who appear in no training
recording: 29,281 notes with automatic finger labels. They are all the solo recordings
by those pianists, except blurry ones and works that occur in a training or
human-labelled recording. They were chosen from metadata and label counts, without
looking at notes, labels or results. Each is a different work.

The list is private, like the corpus. It also names every recording used before: the 30
training recordings, the 11 with human labels, and 27 that were added to training in one
experiment and then dropped ([history.md](history.md)). Works were assigned by hand; those of the 30
must equal the manifest behind the cross-validation. The script checks the size of the
test set (17 recordings and works, 4 pianists, 29,281 labels) and refuses it if a test
recording or work occurs among those used before, or a test pianist among those trained on.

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
script pins the SHA-256 of the binary (built from commit `8df32d1`), both models,
both lists and the audit, the commits of the outside code, the published checkpoints, and
the versions of Python, numpy and torch, and checks the files again after scoring. It
needs a clean checkout and records its commit. The private files are kept outside this repository.

## Scoring

- Every window of consecutive labelled notes is scored, with no sampling. Hands and
  timing are the same for all systems. Labels outside every window are not scored, and
  their number is reported for each recording. A recording with no such window
  contributes nothing and is named in the result, together with the numbers of works and
  pianists that were scored. It is not grounds to change the windows or replace it.
- Agreement is correct notes divided by scored notes. A window a system fails on
  counts as incorrect, as does output of the wrong length or with an invalid finger.
- Differences get a 95% paired bootstrap interval over the scored works (10,000 draws,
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

    python evaluation/final_test.py ROOT split-audit.json recordings.json works.json BINARY network.model statistics.model CHIRALITY ARGNN out.json

`--rehearse` scores five windows of each training recording instead. It makes the same
checks, reads the list of test recordings, and opens none of them.

Before it opens a test recording, the run creates a log next to the list, and it will not
start if there is one. The log stays locked while the run lasts, so two runs cannot
overlap. If a run stops before its scores are recorded, the fault may be fixed and the
run repeated with `--repeat REASON`. The log keeps every start and failure, and any repeat
is stated with the result. The scores go into the log before they are shown and before
the files are checked again. After that no run starts: if that check fails, the outcome is
published as an invalid test. Nothing is changed and scored again on these recordings.
