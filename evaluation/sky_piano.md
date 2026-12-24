# Six SKY-Piano pieces (2026-12-24)

    python evaluation/sky_piano.py SKYPIANO BINARY out.json --hands HANDS --networks NETWORKS --recurrent RECURRENT

Six sample pieces of SKY-Piano (CC BY-NC-ND 4.0; five professional pianists) were scored
with models and settings fixed by SHA-256 beforehand. Nothing was trained or chosen on them.
Six pieces with automatic labels cannot show how good a method is in general.

- Only notes whose hand and finger the data set gives are scored: 2,470 of 3,362.
- The training recordings hold works of three pieces: Clementi op. 36, Mozart K. 545 and
  Chopin op. 28 no. 4. All learned models were trained without those six recordings, on 221.
- Chopin and Schubert had been scored in this project before. Bach and Bądarzewska had not.

Hand and finger together, from MIDI without hands, and the finger alone with the hands of
the labels given:

| Piece | Labels | Both, `--auto-hands` + two LSTMs | Both, `--hand-model` + pair | Finger, BEM-1 | Finger, two LSTMs | Finger, pair |
|---|---:|---:|---:|---:|---:|---:|
| Bach, Minuet in G | 190 | 77.9% | 83.7% | 69.5% | 84.2% | 84.2% |
| Bądarzewska, Maiden's Prayer | 454 | 68.9% | 69.6% | 76.0% | 70.7% | 71.8% |
| Clementi, op. 36 no. 1 | 260 | 67.3% | 73.1% | 65.0% | 73.5% | 75.8% |
| Mozart, K. 545 | 430 | 73.3% | 73.7% | 73.3% | 76.3% | 80.2% |
| Chopin, op. 28 no. 4 | 489 | 59.7% | 69.9% | 67.9% | 72.0% | 72.0% |
| Schubert, op. 90 no. 4 | 647 | 69.1% | 72.3% | 70.3% | 71.4% | 73.0% |
| all | 2,470 | 68.4% | 72.6% | 70.8% | 73.4% | 75.0% |

The hand alone is right for 97.6% of the labels with `--hand-model`, 95.6% with
`--auto-hands` and 77.5% with a split at middle C.

The pair is the LSTM and the graph Transformer of [history.md](history.md), "Two kinds of
network in the CLI". On the Maiden's Prayer BEM-1 without a network has the best fingers.

**The columns with given hands were scored twice.** The data lists eight notes twice, and the
score reader refuses such a passage, so the first run counted every note of four passages
as wrong for all three methods. The script now joins copies of a note. Models, settings and
the other columns did not change.

| File | SHA-256 |
|---|---|
| hand model | `5aab3c6703cd...` |
| pair | `a4f4fac7a5d3...` |
| two LSTMs | `0eb37e206273...` |
| binary | `3ddae2cdebf9...` |
