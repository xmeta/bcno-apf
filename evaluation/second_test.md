# Second final test

## Result (2026-12-23): retrospective and descriptive

This result is reported as a description of one run, not as a confirmatory test. The rules
below were fixed before scoring, but the protocol had gaps that were found in review only
after the run, so the run cannot show that it scored exactly the inputs intended:

- The SHA-256 of each input was computed and recorded when the run started, not fixed in
  the rules beforehand. The run is consistent with itself, not with a precommitted list.
- The recordings and label counts of each set were checked for separation from training,
  but not against a complete list fixed beforehand.
- The pianists set is scored against labels derived from motion, not human labels.
  [for_elise.py](for_elise.py) chooses each note's finger on its own, so two notes of one
  hand that sound together can get the same finger. `for_elise.py audit` counts such notes;
  they have not been counted for the copy used here. Agreement on this set is agreement
  with a proxy, not accuracy.
- The human set had been used before to score earlier systems, so it is not a fresh holdout.
- The fine-tuned rivals were read back with `pickle` from the file that `--fit` wrote on the
  same machine. Its SHA-256 is recorded with the others.

The material is spent. It will not be scored again, and nothing will be tuned on it.

By the rule fixed beforehand, BEM-1 with the recurrent networks is ahead of all eight other
systems on both sets, for both onset treatments. Agreement, and in brackets the lead of
the recurrent networks in points with its 95% interval:

| System | Human, as played | Human, grouped | Pianists, as played | Pianists, grouped |
|---|---:|---:|---:|---:|
| BEM-1 + recurrent | 77.8% | 78.9% | 79.0% | 77.6% |
| BEM-1 | 69.1% (+8.8; +5.1 to +12.7) | 69.4% (+9.4; +6.0 to +13.9) | 71.0% (+8.0; +7.0 to +8.9) | 70.2% (+7.4; +6.3 to +8.4) |
| BEM-1 + window network, same data | 74.9% (+2.9; +0.1 to +6.1) | 75.8% (+3.1; +0.9 to +5.5) | 76.4% (+2.6; +1.9 to +3.2) | 74.8% (+2.8; +2.1 to +3.4) |
| HMM order 2, same data | 68.8% (+9.1; +6.7 to +11.6) | 69.1% (+9.8; +6.6 to +13.5) | 69.1% (+9.8; +8.7 to +11.1) | 70.1% (+7.5; +5.5 to +9.2) |
| Parncutt rules, uniform | 66.6% (+11.3; +5.8 to +17.8) | 68.6% (+10.3; +5.0 to +17.1) | 68.0% (+11.0; +9.9 to +12.3) | 69.2% (+8.4; +6.6 to +10.0) |
| ArLSTM, published | 67.8% (+10.1; +6.3 to +15.2) | 68.2% (+10.7; +4.9 to +18.0) | 68.7% (+10.3; +9.4 to +11.5) | 69.7% (+7.9; +6.0 to +9.7) |
| ArGNN, published | 66.1% (+11.7; +7.6 to +15.5) | 66.6% (+12.3; +8.9 to +15.5) | 66.7% (+12.3; +11.3 to +13.3) | 68.0% (+9.6; +7.9 to +11.2) |
| ArLSTM, fine-tuned on same data | 67.8% (+10.0; +5.8 to +14.8) | 71.1% (+7.8; +4.1 to +12.2) | 67.7% (+11.3; +10.2 to +12.7) | 68.6% (+9.0; +7.1 to +10.8) |
| ArGNN, fine-tuned on same data | 68.2% (+9.7; +5.9 to +14.0) | 68.0% (+10.9; +7.8 to +14.2) | 68.0% (+11.0; +10.2 to +11.9) | 69.1% (+8.4; +6.7 to +9.9) |

| Pianists set, as played | 6 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|
| BEM-1 + recurrent | 79.6% | 78.5% | 75.7% | 81.3% |
| BEM-1 + window network | 77.1% | 75.8% | 74.0% | 78.0% |
| BEM-1 | 71.7% | 71.5% | 68.1% | 72.2% |
| ArGNN, fine-tuned | 69.1% | 66.4% | 65.2% | 70.7% |

What limits this result:

- It is not a result on PIG, the usual benchmark. It does not show the best system in the
  world, only the best of those tested here.
- The human set has 1,800 labels of 11 recordings. On it the lead over our own window
  network is barely above zero as played (+0.1 at the lower end). Its pianists were heard
  in training.
- The labels of the pianists set are derived from motion, by the same method as part of
  the training labels, so a bias of that method would favour every system trained on them.
- The published networks were made for scores. Their fine-tuning was tried with one setting
  on development data; it did not help everywhere, and a better recipe may exist.
- Whether the published networks saw these works in their own training is unknown.

With grouped onsets, 7 of the 362 passages of the pianists set failed, the same ones for
all three BEM-1 systems, and count as incorrect. Each holds six notes attacked together
in one hand, for which BEM-1 has no answer. The cause was looked up after the result.

The test ran once, from commit `e70c23d`, and scored everything on the first start. A
rehearsal on training recordings came before it. Counts per recording, without names, and
hashes are in [second_test_aggregate.json](second_test_aggregate.json). This material is
now used, and cannot serve as a final test again.

    python evaluation/second_test.py PIANOVAM FOR_ELISE works.json BINARY recurrent.model window.model rivals.pickle CHIRALITY ARGNN out.json --fit
    python evaluation/second_test.py (the same arguments)

The second command is now refused, since the material is spent. Only `--fit` and
`--rehearse` still run. The run log allowed a repeat after a run that never recorded
scores, and it recorded scores only once both sets were scored; the refusal closes that
path for this protocol. The run here scored both sets on its first start.

## Rules

Fixed before any system was scored for this test (commit `e093d16`). The script is `second_test.py`,
and it is run once.

### Material

| Set | Labels | Recordings | Made by |
|---|---:|---:|---|
| Human | 1,800 | 11 PianoVAM recordings | annotators, by hand |
| Pianists | about 81,000 | 52 FürElise pieces by four pianists | derived from 3D motion ([for_elise.py](for_elise.py)) |

- **Human.** Earlier systems, including BEM-1, the HMM and the published neural networks,
  were scored on these labels before ([external.md](external.md)). No learned model of ours
  since BEM-2 was, and nothing here was tuned on them. Their pianists do occur in training;
  their works do not.
- **Pianists.** Numbers 6, 12, 13 and 14 of the 15, drawn at random from the list before
  any label was made. Before this test only the yield of the labelling was seen for them.
  The piece "Scales" (46) is left out, since other pianists' scales are in training.
- FürElise has no finger labels. Its authors fitted the hands to the keys pressed in the
  MIDI. A note gets the finger that is within 4 mm of pressing its key, if the next finger
  is at least 4 mm further away; 82% of notes do. There is no human check of these labels.

### Training

All learned systems marked "same data" use the same 166 recordings: 67 of PianoVAM
(automatic labels) and 99 of FürElise by the other 11 pianists. No work of the test material
is among them, and the 17 recordings of the [first final test](final_test.md), now spent, are.
Choices (network type, size, epochs, the weight against BEM-1) were made on folds of these
166, split so that no work and no FürElise pianist is on both sides.

### Systems

BEM-1 with two recurrent networks (seeds 0 and 1 of
[recurrent_model.py](recurrent_model.py), costs averaged) is under test. The others are BEM-1; BEM-1 with the
window network, same data; HMM order 2, same data; Parncutt's rules; and ArLSTM and ArGNN,
each as published and fine-tuned on the same data ([retrain_ar.py](retrain_ar.py)).

### Scoring

- Hands and note times are given to every system. FürElise pieces are cut into passages of
  about 300 notes. Unlabelled notes are played but not scored.
- Agreement is correct labels divided by all labels. A passage a system fails on counts as
  incorrect.
- Every system is scored twice: on the played onsets, and with onsets within 30 ms grouped
  into chords.
- Differences get a 95% paired bootstrap interval over recordings (10,000 draws, seed 42).

### What may be claimed

The system is called ahead of all systems tested on a set only if the lower end of every
interval is above zero for both onset treatments. Both sets are reported, whatever the
outcome. This is not a result on PIG, the usual benchmark, which is not available here.
