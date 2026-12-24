# Third test: agreement with printed fingering

Status: scored once on 2026-12-24. The rules below were fixed before it and are unchanged.

The first two tests ([final_test.md](final_test.md), [second_test.md](second_test.md)) used
labels made automatically from motion, except for 1,800 labels that had been used before.
This one uses fingering that people wrote into scores.

## Result (2026-12-24)

By the rule fixed beforehand, BEM-1 with the mixed networks is ahead of the seven rivals named
in it: BEM-1, the HMM, the rules, and ArLSTM and ArGNN, each published and fine-tuned. It is
not shown to be the best of all ten systems. Agreement with the printed finger on 13,754 labels in 123 scores, and in brackets
the lead of the mixed networks in points with its 95% interval over 88 groups:

| System | Labels weighted equally | Groups weighted equally |
|---|---:|---:|
| BEM-1 + mixed networks | 68.3% | 67.3% |
| BEM-1 | 62.1% (+6.2; +4.2 to +7.7) | 63.4% (+3.9; +1.1 to +6.5) |
| HMM order 2, same data | 58.1% (+10.1; +7.6 to +13.0) | 58.1% (+9.2; +6.7 to +11.5) |
| Parncutt rules, uniform | 62.0% (+6.3; +4.8 to +8.1) | 60.8% (+6.5; +4.2 to +8.9) |
| ArLSTM, published | 63.0% (+5.3; +3.7 to +6.9) | 61.9% (+5.3; +2.8 to +7.9) |
| ArGNN, published | 63.2% (+5.1; +3.6 to +6.6) | 61.4% (+5.8; +3.7 to +8.0) |
| ArLSTM, fine-tuned on same data | 55.6% (+12.7; +10.2 to +15.7) | 54.5% (+12.8; +10.1 to +15.5) |
| ArGNN, fine-tuned on same data | 61.0% (+7.3; +5.6 to +9.0) | 60.7% (+6.6; +3.8 to +9.4) |
| BEM-1 + recurrent | 67.4% (+0.9; +0.1 to +1.9) | 66.1% (+1.2; +0.2 to +2.2) |
| BEM-1 + window network, same data | 66.2% (+2.1; +0.7 to +3.5) | 67.6% (-0.3; -2.1 to +1.4) |

The last two rows are our own earlier networks, which the rule leaves out.

- **The new network is not clearly better than all our earlier ones.** It leads the recurrent
  networks by about one point. With groups weighted equally the much smaller window network
  agrees as often (67.6% against 67.3%, zero inside the interval).
- Fine-tuning ArLSTM and ArGNN on our motion-derived labels made them worse here than as
  published. The published versions are the stronger rivals.
- These numbers cannot be compared with those of the second test, because the labels differ
  in kind: editors mark only some notes, and other fingers may be as good.
- One score, Liszt's Gnomenreigen, has 16% of the labels. The second column does not depend
  on it to that degree.
- This is agreement on public scores that lean towards short, easy pieces, and not a result
  on PIG, the usual benchmark. It shows a lead over those seven rivals only.

It ran once, from commit `f6ffaeb`, started 07:01 UTC and finished on that start. No passage
failed for any system. Before it, the files matched the committed hashes and the ledger did
not exist. Counts per score are in [third_test_aggregate.json](third_test_aggregate.json).
The scores are now used, and cannot serve as a final test again.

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
