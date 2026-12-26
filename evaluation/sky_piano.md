# Six SKY-Piano pieces (2026-12-24)

    python evaluation/sky_piano.py freeze SKYPIANO record.json --binary BINARY --hands HANDS --networks NETWORKS --recurrent RECURRENT --works WORKS --same SAME
    python evaluation/sky_piano.py score SKYPIANO record.json out.json (the same files)

Six sample pieces of SKY-Piano (CC BY-NC-ND 4.0; five professional pianists) were scored
with models and settings fixed beforehand. Nothing was trained or chosen on them.

**This is a development check, not an untouched test.** The six pieces had been scored
before this run (see below), two of them, Chopin and Schubert, also earlier in the project.
Three are works of the training data: Clementi op. 36, Mozart K. 545 and Chopin op. 28
no. 4. For this check all learned models were trained without those works, on 221
recordings; see "Training". Labels are automatic, and six pieces cannot show how good a method is in general.

Only attacks whose hand and finger the data set gives are scored: 2,465 of 3,355. All
columns have this denominator. Hand and finger together, from MIDI without hands, and the
finger alone with the hands of the labels given:

| Piece | Labels | Both, `--auto-hands` + two LSTMs | Both, `--hand-model` + pair | Finger, BEM-1 | Finger, two LSTMs | Finger, pair |
|---|---:|---:|---:|---:|---:|---:|
| Bach, Minuet in G | 189 | 78.3% | 84.1% | 69.3% | 84.1% | 84.1% |
| Bądarzewska, Maiden's Prayer | 453 | 69.1% | 69.8% | 76.2% | 70.6% | 71.7% |
| Clementi, op. 36 no. 1 | 260 | 65.4% | 73.5% | 65.0% | 71.5% | 75.0% |
| Mozart, K. 545 | 430 | 73.3% | 73.7% | 73.3% | 76.3% | 80.2% |
| Chopin, op. 28 no. 4 | 489 | 60.1% | 70.1% | 67.9% | 72.0% | 72.0% |
| Schubert, op. 90 no. 4 | 644 | 69.3% | 73.3% | 70.2% | 71.0% | 72.8% |
| all | 2,465 | 68.4% | 72.9% | 70.8% | 73.1% | 74.8% |

The hand alone is right for 97.8% of the labels with `--hand-model`, 95.8% with
`--auto-hands` and 77.5% with a split at middle C. Every method answered every attack.

The pair is the LSTM and the graph Transformer of [history.md](history.md), "Two kinds of
network in the CLI". On the Maiden's Prayer BEM-1 without a network has the best fingers.

## Rows of one attack

The data lists seven notes twice, with equal labels. Before any method runs, rows of one key in the
same millisecond become one attack, held until the latest release. If their labels differ,
the attack is played but not scored. A key struck again while held ends there. Every method
then gets the same attacks in the same passages.

This way of counting came with the third scoring. The first failed on four passages with given hands because of
the notes listed twice. The second joined them for given hands only, so a copy could count
as unanswered in the other columns, and the passages of the columns differed. The third
replaced both, in all columns. Models and options are the same in all three; the total of
each column moved by about 0.3 points or less from the second.

## Training

The training code writes next to each model what it was trained on
([training_record.py](training_record.py)): the SHA-256 of the model and of the works file, the
work of each recording used, a digest of its notes and labels, and the settings. `freeze`
and `score` stop unless every model here was trained on exactly the 221 training recordings
of the works file, all with the same notes, and none on a scored work. The models scored before had no such record,
so all four networks and the hand model were trained again with it. Every file came out identical, bit
for bit, and a fourth scoring through the check gave the same counts.

What the check cannot show: which recordings are the same work was found by title and is
an input to it (six recordings), and the record is the trainer's own statement. By title, the training
data still holds other preludes of Chopin's op. 28 and Schubert's op. 90 no. 3.

## Record

`freeze` writes the SHA-256 of each file by role, the options and the commit of the code
before anything is scored. `score` refuses other files, options or code, and logs the run
next to the record, which can be scored once. This stops a repeat with the same record; it
cannot show that no other record was made. The record of the last run has SHA-256
`3f8fdedf094503338afefb710c80227a4ddec5cf5ca9d90b9b4f631662041fe7`, made at commit `7e72fd724e40` of PR 215.

| Role | SHA-256 |
|---|---|
| binary | `3ddae2cdebf9b1872357226323582ae4ba8ef92d882e3a82b7d2c8725bd976ce` |
| hands | `5aab3c6703cde8b67416bb3ce2bff51c76f06c09f041f0d758ee1877a94db126` |
| networks | `a4f4fac7a5d3185e3471853995e6f4afe9fb16421572d0deb33f78b5cb39a8a9` |
| recurrent | `0eb37e206273dbdb3786cfeef021bbc71f87346454381991832e6d0cdbb6adfc` |
| works | `3833eb9191591951bf975bce33288fa975e35c9d7d9223644d2d6259c7a2e7bd` |
| same | `53c1142f664a5d4cc0e44379ed0867a1b7f9b7d730f5bae1c3e42c398526ce9a` |
| training record, hands | `9621016ab686ac821f429e3234d7ba6eb594e7ea43b5d829d01fa12d450201f7` |
| training record, networks | `d15fab0ff0429c0ee105f31c619079160225f0708dc70244626e566cb823d464` |
| training record, recurrent | `2902f6ab870ddda633dbe2f9a1a5bacebfe0ab2d24e9ef8baaf23f5e6a5fe2bd` |
| input 240828_C0_N4_T2_Clementi_Op36_No1 | `3c431bf8f26b37094485a97b82130dfcc997fc0fa456c337b05959e47e976d50` |
| input 240828_C0_N5_T2_Bach_MinuetG | `8698cc63e3df0c29a7d71b3042060d1b4cc4af5703bbf638b34f84154b228546` |
| input 240828_C0_N6_T2_Schubert_Op90_No4 | `22c15d4d4a181cacdb1e7213c8cb435c1a428aaec0fad5ebc7e38875e1c59b6c` |
| input 240828_C0_N7_T2_Badarzewska_MaidensPrayer | `920ea465d237d221ff597105736756460500bf29b247d6f7b25afc26314479e9` |
| input 240828_C0_N7_T2_Chopin_Prelude_Op28_No4 | `6d64c795f3cdbe4ff944b37fb8ffed068a92ed87bb2ff606af40007824c8a4bf` |
| input 240828_C0_N8_T2_Mozart_K545 | `ffb875801acdf4eb324aaca1ab1f263324df51ee052edf74cffab0a930ebe673` |
