# Fourth test: SKY-Piano performances

Status: scored once on 2026-12-28. The rules below were fixed before it and are unchanged.

[SKY-Piano](https://huggingface.co/datasets/SKY-Piano/SKY-Piano) 0.4.8 has motion, MIDI and
a finger for each note. This test asks whether the lead seen in the
[third test](third_test.md) also shows on other pianists, recorded in another laboratory.

**It is a small check and gives no verdict.** Seven works are left, and an interval over
seven works is not reliable. The labels are automatic, from motion, not human. Whatever
the result is, it is reported as a description, not as a win or a loss.

## Result (2026-12-28)

**No verdict, as fixed beforehand:** seven works, automatic labels. As a description, BEM-1
with the mixed networks has 78.9% and 78.0%, and no other method outside our own networks has
more than 73.2%. In brackets the lead of the mixed networks in points with its interval over
the seven works, which is not reliable for so few:

| System | Labels weighted equally | Works weighted equally |
|---|---:|---:|
| BEM-1 + mixed networks | 78.9% | 78.0% |
| BEM-1 | 73.1% (+5.8; +2.3 to +10.1) | 71.2% (+6.8; +3.6 to +9.8) |
| HMM order 2, same data | 73.2% (+5.7; -1.2 to +9.9) | 72.8% (+5.1; +0.4 to +9.1) |
| Parncutt rules, uniform | 70.5% (+8.4; +1.0 to +15.2) | 68.6% (+9.4; +3.1 to +14.6) |
| ArLSTM, published | 73.2% (+5.7; -1.2 to +10.7) | 72.4% (+5.5; +0.3 to +10.1) |
| ArGNN, published | 69.8% (+9.1; +0.4 to +14.7) | 69.3% (+8.7; +2.0 to +14.6) |
| ArLSTM, fine-tuned on same data | 70.8% (+8.1; +3.3 to +12.8) | 70.3% (+7.7; +2.3 to +12.4) |
| ArGNN, fine-tuned on same data | 72.5% (+6.4; -0.9 to +12.2) | 70.6% (+7.4; +1.3 to +12.6) |
| BEM-1 + recurrent | 78.9% (+0.0; -0.5 to +0.6) | 77.8% (+0.2; -0.4 to +0.7) |
| BEM-1 + window network, same data | 78.2% (+0.7; -1.5 to +2.1) | 77.2% (+0.8; -0.8 to +1.9) |

The last two rows are our own earlier networks. **No difference from
the recurrent networks could be shown (6,317 against 6,315 correct labels), nor from the much
smaller window network.** That does not prove them equal. With labels weighted equally, the
interval also includes zero against the HMM, the published ArLSTM and the fine-tuned ArGNN.

By work, with the share of score notes on which two pianists used the same hand and finger:

| Work | Mixed networks | BEM-1 | HMM | ArLSTM, published | Two pianists |
|---|---:|---:|---:|---:|---:|
| Bach, BWV 846 | 70.0% | 71.2% | 77.5% | 77.9% | 74.3% of 1,493 |
| Beethoven, op. 27 no. 2 | 87.6% | 83.1% | 77.7% | 79.0% | 87.4% of 3,376 |
| Chopin, op. 9 no. 2 | 73.3% | 66.2% | 65.1% | 59.2% | 81.3% of 1,062 |
| Chopin, op. 18 | 77.5% | 64.4% | 65.5% | 67.2% | 80.0% of 549 |
| Chopin, op. 64 no. 2 | 82.2% | 77.3% | 75.5% | 76.8% | - |
| Beethoven, op. 13 | 78.9% | 68.7% | 76.9% | 70.6% | - |
| Prokofiev, op. 11 | 76.4% | 67.4% | 71.7% | 76.4% | - |

- The lead is not on every work. On Bach's prelude the mixed networks are below BEM-1, the
  HMM, the rules, both published networks and the fine-tuned ArGNN. On Prokofiev the published
  ArGNN (78.3%) and the fine-tuned ArLSTM (81.5%) are ahead of them.
- On the four works played by several pianists, two pianists agree on 80.8% of the notes
  and the mixed networks agree with a pianist on 77.1%, both averaged over the works. The
  two shares are over different notes, and the first is **not an upper limit** for a method.
  It only shows that players themselves differ often.
- The hands were given. This says nothing about choosing hands or about body motion.

It ran once, from commit `0741647`, at 07:08 UTC, and finished on that start. No passage
failed for any system. Counts per performance are in
[fourth_test_aggregate.json](fourth_test_aggregate.json). An exact copy of the ledger, with
the start, the counts, the end and the hashes of the inputs, is in
[fourth_test_ledger.jsonl](fourth_test_ledger.jsonl), SHA-256
`3de44a263b2343a85e6ea34840d1eece4d12bc83652e79ac84f7cead535bf0d6`.
It shows one start. It is our own record, so it cannot prove that no other run was made.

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

These performances are now used, and the data is free for training.
