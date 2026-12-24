# Data augmentation on synthetic scores (Issue #274)

    cargo build --locked --release
    python evaluation/augment.py invariance target/release/bcno-apf invariance.json
    python evaluation/augment.py history target/release/bcno-apf history.json

[augment.py](augment.py) holds transforms that keep each note's hand and finger, the
order of attacks, the notes struck together and the attacks each note is held over:
shifting all pitches by semitones or octaves, scaling all times, and moving onset
groups by a few milliseconds. A tempo whose rounding to microseconds would merge
attacks or change which attacks a note is held over is refused. Whether the fingering is still right afterwards is
measured, not assumed.

No corpus can be read where this was run: Hugging Face, which serves PianoVAM and
FürElise, is not reachable there, PIG's eligibility is unconfirmed, and torch is not
installed. So both studies use random two-hand pieces in major keys drawn by
`piece()`, 48 notes per hand, fingered by the CLI's own models. **The teachers are
models, not pianists; nothing here measures agreement with human fingering.**
Results are in [augment_aggregate.json](augment_aggregate.json): protocol
`synthetic-augmentation-v2`, binary built from commit acbd04a (`85e9a7764d3c...`),
rustc 1.100.1, Python 3.13.18 on Linux x86_64. An earlier run with the binary of
b5759ca gave the same figures.

## Does the teacher keep its fingering?

100 pieces in random keys. Each teacher fingers a piece, then the transformed
piece; the table gives the share of notes whose finger changed. Shifts that leave
the 88 keys are skipped (22 pieces for an octave down, 1 for an octave up). No tempo
was refused, and no solve of an original or transformed piece needed relaxation.

| Transform | BEM-1 (`--strict`) | Classic |
|---|---:|---:|
| octave up or down | 0.0% | 0.0% |
| a fourth up or down (±5 semitones) | 14.0 to 15.2% | 13.0 to 13.3% |
| other semitone shifts | 25.2 to 44.0% | 21.8 to 33.0% |
| tempo ×0.8 or ×1.25 | 2.0 to 2.1% | 0.0% |
| tempo ×0.5 or ×2 | 2.4 to 6.5% | 0.0% |
| onsets moved by up to 10 / 30 ms | 0.2 / 1.1% | 0.0% |

Every original fingering still passed `check-context` after every transform, so
the hand limits cannot tell which transposed fingerings went wrong. An octave moves
absolute pitch without changing key colours and changed no finger, which is
consistent with key colours causing the changes under semitone shifts; this design
does not isolate colour from every other effect of a semitone shift. BEM-1 reads
time and the classic model does not, which fits only BEM-1 changing with tempo.

## Does augmentation help the finger statistics?

The statistics (`train-history`) are trained on 60 pieces in C major fingered by the
classic model, and BEM-1 with them fingers 60 pieces in the other eleven keys. The
classic model is the teacher so that BEM-1 is not scored against itself. Agreement
with the teacher, three seeds of new pieces:

| Training scores | Seed 0 | Seed 1 | Seed 2 | Versus none, 95% intervals |
|---|---:|---:|---:|---|
| BEM-1 alone, no statistics | 77.5% | 75.9% | 76.1% | |
| C major only (none) | 69.3% | 66.1% | 67.9% | |
| + an octave up and down | 69.5% | 66.6% | 68.9% | -0.6 to +1.1, -0.3 to +1.2, -0.1 to +1.9 |
| + the other 11 keys, fingers kept | 72.1% | 68.3% | 70.6% | +0.9 to +4.6, +0.7 to +3.6, +1.3 to +4.1 |
| + passages of those keys with no thumb or fifth finger moved onto a black key | 65.0% | 64.6% | 66.1% | -7.3 to -1.4, -3.8 to +0.8, -3.9 to +0.1 |
| + the other 11 keys, fingered again by the teacher | 78.3% | 76.5% | 78.0% | +7.1 to +10.9, +8.4 to +12.5, +8.2 to +11.9 |

Intervals are paired bootstrap over test pieces, 10,000 resamples, seed 42. BEM-1
runs relaxed, the CLI default, and the report counts every test piece that any
system fingered only by relaxing a limit: there were none, so the same table holds
for solves within the hard limits (`within_limits` in the report).

- Statistics learned in one key are worse than none in the others. Transposed
  copies with the original fingers recover 2.2 to 2.8 points, but the copies
  fingered again recover 9.0 to 10.4: most of the possible gain is lost to the
  fingers that transposition makes wrong.
- Octave copies add almost nothing, as expected: the statistics read only steps
  and key colours, which an octave does not change. The networks of
  `window_model.py` and `recurrent_model.py` also read absolute pitch, so an octave
  can matter to them; that is #271.
- Cutting transposed pieces where a thumb or fifth finger lands on a black key made
  things worse. The cut passages lose their ends and over-represent the remaining
  patterns. A rule this simple is not a usable filter.

## Limits and what is not established

- Synthetic music in major keys, fingered by models. Pianists may keep or change
  fingers under transposition differently; the share of wrong fingers, and with it
  the gain, is unknown for real scores.
- Only the finger statistics were trained. The window and recurrent networks need
  torch and a corpus; the comparison on PianoVAM folds is in the plan of #274.
- Left-hand mirroring and shifted training chunks are already part of the network
  training, and multiple annotations per piece exist only in PIG, so none of these
  was tested here.
- MIDI noise and pseudo-labels were not tried.
- Both studies were run twice by the same author with identical results; they have
  not been reproduced independently.
