# Third test: agreement with printed fingering

Status: corpus, scoring rules and systems are fixed. **Nothing has been scored.**

The first two tests ([final_test.md](final_test.md), [second_test.md](second_test.md)) used
labels made automatically from motion, except for 1,800 labels that had been used before.
This one uses fingering that people wrote into scores.

## What is measured

Agreement with the finger printed on a note, given the staff the note is on. This is not
the finger a pianist used, and a different finger can be just as good. The upper staff is
taken as the right hand and the lower as the left ([scores.py](scores.py)).

## Material

[PDMX](https://zenodo.org/records/15571083) has 254,077 scores that MuseScore users
published as public domain or CC0 (dataset licence CC BY 4.0). The candidates are the 218
solo piano scores in its subsets without licence conflict and without duplicates in which
at least 10% of the notes have a fingering: 29,092 labels. They were found by counting;
no fingering was looked at. The scores themselves stay out of this repository.

A candidate is left out, in this order, if

1. [scores.py](scores.py) cannot read it with certainty. It refuses rather than guesses,
   for example at unmatched ties or a key struck by both hands;
2. fewer than 20 notes have a label;
3. more than 5% of its melody, as runs of 12 intervals between the top right-hand notes,
   occurs in one training recording, or the other way round;
4. its title names a work that is in training, checked by hand (`TITLES` in the script);
5. it shares more than 5% of its melody with a candidate that has more labels.

The 5% limit was set on the training recordings: copies of one work usually share more, and
different works less, except those with scales. The melody check misses some copies
(recordings of different movements or excerpts), which is why titles are checked too.

| | Scores | Labels in PDMX |
|---|---:|---:|
| kept | 123 | 14,095 |
| 1. not on one part with two staves | 4 | 354 |
| 1. a key struck by both hands | 14 | 4,110 |
| 1. a key struck while another voice holds it | 11 | 2,017 |
| 1. ties that do not match | 14 | 4,571 |
| 2. fewer than 20 labels | 25 | 295 |
| 3. melody found in training | 19 | 3,033 |
| 4. title found in training | 2 | 284 |
| 5. melody found in another candidate | 6 | 333 |

Of the kept 14,095, [scores.py](scores.py) reads 13,754 as a certain finger from 1 to 5. These are
scored, in 88 groups.

`third_test_corpus.json` lists every candidate with its SHA-256 and the reason if it is
left out. Its `group` joins scores of one collection, such as the studies of one opus,
because one editor's fingering makes them alike. `third_test.py select` makes the whole list again
from the candidates and the training files.

What this leaves is not a fair sample of piano music. The strict reader drops many of the
harder pieces, among them Chopin's op. 25; many of the kept ones are short and easy; the
longest has 16% of all labels; and rule 3 also drops scale studies, since scales occur in
training.

## Systems

The learned systems of the second test are used again. Its trained files were not available, so they
were trained again with the same code and settings, on material that is
all spent: 74 PianoVAM recordings (automatic labels) and all 153 FürElise pieces (labels
from [for_elise.py](for_elise.py)). The 11 human-labelled PianoVAM recordings are not in
it. No result was used to choose between versions of a model.

Under test is BEM-1 with **mixed networks**: the mean of a bidirectional LSTM and a graph
Transformer with convolution that also reads the notes of the other hand. It was chosen on
folds of the training recordings, split by work, and trained on the same 227 recordings.
On those folds it had 77.68% against 77.48% for the two recurrent networks.

The others are BEM-1; HMM order 2, same data; Parncutt's rules; ArLSTM and ArGNN, each as
published and fine-tuned on the same data; and our own two earlier models, the recurrent
and the window networks, same data.

`models` in the corpus list has the SHA-256 of every model, the binary, the training list,
the FürElise labels and the PianoVAM files that training and the HMM read. It also has the
training record of the networks under test, whose digests of all 227 recordings must equal
those of the recordings loaded here. The script refuses to score with any other file. The
binary was built with `cargo build --locked --release` from commit `f031c2e`.

The published ArLSTM and ArGNN were trained by their authors partly on scores from the
site PDMX comes from, so they may have seen some of these scores. This could not be checked,
and its effect on their agreement is not known. It is a limit of the comparison with them.

## Scoring

- Scores have no tempo here: a quarter note lasts half a second. Repeats are not played.
- Scores are cut into passages of about 300 notes. Unlabelled notes are played, not scored.
- Agreement is correct labels divided by all labels. A passage a system fails on counts as
  incorrect.
- Agreement is given twice: with every label weighted equally, and with every group
  weighted equally. Differences get a 95% paired bootstrap interval over groups (10,000
  draws, seed 42).
- One start. Everything is loaded and checked against the committed corpus list first. Then
  the start is written to the one ledger of this test, in the project's shared folder, and
  no second start is possible, whether or not the first one finished. If a run breaks off,
  that is reported, and any further use of these scores needs a new, reviewed protocol.
- The inputs are checked again after the predictions. If one changed, the scores are invalid.

BEM-1 with the mixed networks is called ahead of the other methods tested only if the lower
end of every interval against BEM-1, the HMM, the rules, ArLSTM and ArGNN is above zero in
both weightings. Its differences from our own two earlier networks are a separate question,
reported with their intervals: the gain expected from the folds is too small to show on 88
groups. The result is reported whatever it is, with the number of candidates left out for each reason.
