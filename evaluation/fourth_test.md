# Fourth test: SKY-Piano performances

Status: rules, list and systems fixed. Not scored.

[SKY-Piano](https://huggingface.co/datasets/SKY-Piano/SKY-Piano) 0.4.8 has motion, MIDI and
a finger for each note. This test asks whether the lead seen in the
[third test](third_test.md) also shows on other pianists, recorded in another laboratory.

**It is a small check and gives no verdict.** Seven works are left, and an interval over
seven works is not reliable. The labels are automatic, from motion, not human. Whatever
the result is, it is reported as a description, not as a win or a loss.

## Systems

The ten systems of the third test, unchanged: the same files with the same SHA-256
(`models` in [third_test_corpus.json](third_test_corpus.json), committed on 2026-12-24).
The script refuses to run if that file differs from the one of commit `f6ffaeb`.
Under test is BEM-1 with the mixed networks.

Those files were fixed before this data set was available to the project, except for six
sample pieces, which are left out here. This matters because other work has used SKY-Piano since then:

- `tools/midi_fingering_model.pkl` learned from the finger labels of all graded pieces;
- `models/sky-motion.model` learned motion from 1,111 performances;
- `tools/fingering_eval.py` compares BEM-1 with the labels of the graded pieces, and joint
  models that are not in this repository learned from most performances.

**None of these, and no later version of the search, may be scored here.** For them the
data is not new. The systems here learned nothing from it and were not changed after it.

## Material

Works of the tasks `graded` and `free`. A work is left out if

1. it is one of the six [scored before](sky_piano.md);
2. a recording of it is in the training data of the systems, by title. For the graded works the
   melody check of the third test (5% limit) was run on the published scores as well. It
   finds the same works: 18% to 86% shared for four works in training, 2% or less for the
   five kept;
3. it has no finger labels.

The exercises, scales and five-second drills of the other tasks are not used, nor the
five free takes without a title. `excluded_works` in
[fourth_test_corpus.json](fourth_test_corpus.json) names every other work.

| Work | Performances | Labels |
|---|---:|---:|
| Bach, Prelude BWV 846 | 3 | 1,558 |
| Beethoven, op. 27 no. 2, 1st movement | 4 | 2,468 |
| Chopin, op. 9 no. 2 | 3 | 1,194 |
| Chopin, op. 18 | 2 | 1,300 |
| Chopin, op. 64 no. 2 | 1 | 608 |
| Beethoven, op. 13, 2nd movement, part | 1 | 412 |
| Prokofiev, op. 11, part | 1 | 466 |
| all | 15 | 8,006 |

Five professionals play the first five works and one amateur the last two. A PianoVAM
recording of Chopin's op. 18 was scored in the [first final test](final_test.md); it was
not used for training. The list has counts and hashes, no player and no path.

## Labels

A note is scored if its hand and finger were read from the motion (tiers A and B) without
an ambiguity flag: 8,006 of 8,639 attacks. Tier C is not scored, because a model filled it
in. Dropping it favours notes that are easy to see. Rows of one key in the same millisecond
are one attack, as in `sky_piano.py`. Every note is played; the hands are given.

## Scoring

- Passages, agreement, failures and the bootstrap are those of the third test, with the
  work as the group: all pianists of a work are drawn together. One table weights every label
  equally, the other every work.
- **How far pianists agree with each other:** for works played by several pianists, the
  share of score notes on which two different pianists used the same hand and finger, both
  labels scored. It shows how much disagreement is choice or label error. Every performance
  of a work here is by another pianist. A score note with two different labels in one
  performance is left out and counted. It is computed after the scores.
- One start, with a ledger in the project's shared folder. The inputs are hashed before the
  start, and again after all results are computed and before they are recorded. The code was tried with `--rehearse` on two performances of Mozart's K. 545,
  which is in training.

After scoring, these performances are used, and the data is free for training.
