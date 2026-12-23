# Second final test

## Rules

Fixed before any system in it was scored on this material. The script is `second_test.py`,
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
