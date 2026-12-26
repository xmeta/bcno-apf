# Learned models added to BEM-1 (2026-12-23)

Three models can be given to `--history-model`: a table of finger statistics, a small
network over neighbouring notes, and a recurrent network over the whole score. Each adds
costs inside the same exact search.

## Finger statistics

The first adds the cost of an order-2 fingering HMM. `src/bem/history.rs` defines the two tables. Costs are
natural-log probabilities with no fitted mixing weight: 100 units per nat, with
the BEM-1 weights multiplied by 10.

    python evaluation/history_cv.py ROOT split-audit.json works.json target/release/bcno-apf out.json --chirality CLONE

The data are the 30 PianoVAM training recordings with automatic labels, split
into five folds by work. Up to 12 random windows of at least 25 notes are
scored per recording: 28 recordings of 13 works have such windows, 11,970
notes in total.

`works.json` is a private manifest that names the work of each recording. It was
checked by hand against the metadata, and any missing, extra or differently
spelled entry stops the run; nothing is matched automatically. This run used
SHA-256
`848f69e1ab710c69e28d06a249ab7c3858ccbfb3cc80bc4f76dc19650db19fc2`. The notes agree with it:

    python evaluation/history_checks.py works ROOT split-audit.json out.json --works works.json

Of 435 recording pairs, no two assigned to different works share more than 1.7% of
their eight-note pitch sequences (3 of 178), while pairs of one work share up to
41%. Some pairs of one work share none, such as separate improvisations by one
player, so low overlap alone does not prove that works differ. "New work" below
means new according to this manifest.

**Correction.** Until this version the folds split recordings, not works.
Pieces recorded several times, such as one with six recordings, were then in both
training and scoring. That protocol gave 76.9% for BEM-1 + history, 74.4% for
BEM-1 and 73.5% for the HMM, and a gain of +2.5 points that is not a gain on new
pieces. Do not cite those figures.

"Relaxed" is the CLI default: a hand with no fingering inside the hard limits is
solved again with penalties. "Strict" keeps the limits, and its failed windows
count as incorrect.

| System | Agreement | Notes covered | Agreement where covered | Released notes / stretched pairs |
|---|---:|---:|---:|---:|
| BEM-1 strict | 60.5% | 9,631 | 75.2% | 0 / 0 |
| BEM-1 + history strict | 60.8% | 9,631 | 75.6% | 0 / 0 |
| BEM-1 relaxed | 74.2% | 11,970 | 74.2% | 129 / 0 |
| BEM-1 + history relaxed | 74.6% | 11,970 | 74.6% | 130 / 0 |
| Nakamura HMM order 2 | 70.7% | 11,970 | 70.7% | not reported |

No gain is shown on new works: BEM-1 + history relaxed is +0.4 points over
BEM-1 relaxed (95% paired bootstrap over works -2.0 to +2.9, ahead on 7 of 13
works). Against the HMM it is +3.9 (-0.8 to +7.1, ahead on 8 of 13). The
HMM has no hand limits.

What is minimized: the BEM-1 cost times 10, plus the history cost, plus, only in
a relaxed solve, 10 times the BEM-1 penalty for each broken limit. The model
changes neither the hard limits nor when relaxation starts. Without `--beam`, the
search is exact for that objective. `test_oracle.py` checks this against a separate
Python enumeration of every path that reads the model file directly and covers
chords, held notes, both hands and relaxed cases. A second enumeration does the
same with all nine BEM-1 weights nonzero, using its own cost function.

Limits:

- The form of the model was chosen among about 20 variants on the earlier
  recording folds, which favoured memorizing pieces.
- Performers are not separated: one pianist plays 21 of the 30 recordings. See
  "Pianists held out" below.
- Labels are automatic. The 1,800 human labels have not been scored with this
  model, but they are not an untouched test: earlier systems were compared on
  them in [external.md](external.md). A final claim needs unused recordings
  whose compositions do not occur in training; see [final_test.md](final_test.md).
- PianoVAM is CC-BY-NC-4.0. No trained model or corpus data is in this repository.
- `train-history` keeps only counts in memory besides the current score, and
  stops at 10 million notes.
- `history_cv.py` records the recordings and model hash of each fold. It needs a
  platform with `fork`, such as Linux.

## Network over neighbouring notes

    python evaluation/history_cv.py ROOT split-audit.json works.json target/release/bcno-apf out.json --window --seed 0 --chirality CLONE

For each note, a network of three layers (98 inputs, 96 and 48 hidden units) reads
the four notes on each side: intervals, time gaps, overlaps and key colours. It
gives a cost to each pair of previous finger and finger. Two tables add costs for
the interval to the last note and to the one before it. `src/bem/window.rs` defines
the model; `evaluation/window_model.py` trains it as a conditional random field, so
it learns to rank whole fingerings instead of counting transitions.

Same folds, windows and labels as above:

| System | Agreement | Notes covered | Agreement where covered | Released notes / stretched pairs |
|---|---:|---:|---:|---:|
| BEM-1 + network strict | 64.5% | 9,631 | 80.1% | 0 / 0 |
| BEM-1 + network relaxed | 79.2% | 11,970 | 79.2% | 129 / 0 |

BEM-1 + network relaxed is +5.0 points over BEM-1 relaxed (95% paired bootstrap over
works +3.6 to +6.7, ahead on all 13 works), +4.6 over the statistics (+2.5 to +7.2,
10 of 13) and +8.5 over the HMM (+4.5 to +11.6, 12 of 13). These are for training
seed 0, fixed in advance; seeds 1 and 2 gave 78.9% and 79.2%, again ahead of BEM-1
on all 13 works.

Limits:

- Exploratory. Two network types and one directly trained table were compared on
  these folds without BEM-1, and the best one was kept. The number of epochs, the
  learning rate and the other training settings were set once, not searched.
- The weight of BEM-1 against the network keeps the earlier factor of 10. A scan on
  the same folds gave 78.6% to 80.0% for factors 0 to 20, highest at 3 and with no
  clear difference, so it was not changed. Without BEM-1's costs, but with its hand
  limits, the network alone gets 79.6%.
- One pianist plays 21 of the 30 recordings, so these folds favour that player's
  habits. The next section holds pianists out.
- It has not been scored on the human labels, or against the neural systems in
  [external.md](external.md) on these folds.

### Pianists held out

With `--hold-pianists`, each of the five training pianists is scored by models that
saw neither that pianist nor any work in the fold. 11,502 notes, relaxed:

| System | Agreement |
|---|---:|
| BEM-1 + network | 78.7% |
| BEM-1 | 74.6% |
| BEM-1 + statistics | 74.6% |
| HMM order 2 | 69.9% |

The network is +4.1 points over BEM-1 (+2.7 to +5.7, ahead on 12 of 13 works), and is
ahead of it for each of the five pianists. The interval resamples works, not pianists,
and five pianists are too few to say how it does on pianists in general.

Adding 27 more recordings by the same pianists (68,401 notes) to training did not help
consistently: -0.2 points (-1.1 to +0.5) on work folds and +0.9 (+0.1 to +1.7) on
pianist folds. They are not used.

### Implementation notes

Training and search differ in two ways. Training charges crossed fingers inside one
attack 6 nats, so that labels which cross stay possible; the search forbids them,
and the model file does not hold the charge. The search rounds each cost to 1/100 nat
and bounds it to 50 nats. Without `--beam` it is exact for the rounded costs.

`test_window.py` checks that exactness with its own implementation of the network and
an enumeration of every path, over chords, held notes, both hands, relaxed cases,
fixed fingers, tempo changes and costs at the bound. The training loss and its gradient
are checked against an enumeration of every path in padded batches, and the training
code's inputs and file against the same separate network. These need torch and run in
a CI job of their own.

Seed 0 ran with Python 3.13.18, numpy 2.5.5, torch 2.16.0 on x86_64, and binary
`57d944815555f0da68fae48750845fee79657b0c8957ccf5cdccf38fccbb226e`. Seeds 1 and 2 ran
with an earlier build (`6b0ec29f7176...`), which gives seed 0 the same models and
results. SHA-256 of the seed 0 models, by fold:

    bb76148141b7bafb2b7a5b059eb397685f605ced8627d4b93cb978a8dc758d5e
    759e94f9ce1354282c4758e227175c0f4d4b3bdab4db20b6a0cedcc6143fef2b
    473f61c4558be5c5a72c500aea7ad81584aa395e35ddedabd75f9f662b322e9d
    673158c35a04c917a6219d47841e54f95d399078245481e76c0d9dddd3d1ab13
    d092985b66b4c250925477e707cf5978471c294c3f7a29db16f0982cc9b882ae

Cost of each model with that binary, medians of 40 runs and sampled peaks:

| Synthetic right-hand score | Model | CPU | Sampled peak |
|---|---|---:|---:|
| 1,509 notes, chords and overlaps | none | 28.0 ms | 8.7 MiB |
| 1,509 notes, chords and overlaps | statistics | 34.8 ms | 8.8 MiB |
| 1,509 notes, chords and overlaps | network | 37.0 ms | 9.1 MiB |
| 3,000 notes, single line | none | 20.1 ms | 11.4 MiB |
| 3,000 notes, single line | statistics | 22.0 ms | 11.5 MiB |
| 3,000 notes, single line | network | 28.5 ms | 11.9 MiB |

The general search has since become faster with byte-identical output. It works out each
hand posture once for all states that hold the same notes, and numbers states instead of
hashing them. On the chord score, against the build before:

| Model | Instructions, before | after | CPU, before | after |
|---|---:|---:|---:|---:|
| none | 211 M | 126 M | 40.5 ms | 27.1 ms |
| statistics | | | 54.5 ms | 35.5 ms |
| network | 304 M | 199 M | 58.9 ms | 39.3 ms |

The machine was slower on this run than for the table above, so compare only within a row.
Instruction counts do not depend on that. The single line needs 3 to 4% fewer
instructions, and its timings show no clear change. The target of 10 ms per 1,000 notes is
still missed with chords: 18 ms without a model on this run. Reading the MusicXML takes 45 M of the
126 M instructions that are left. The CPU times are from a build just before the posture
cache was changed to grow only as needed, which costs 3 to 4% more instructions. Peak
memory is unchanged, also on a dense score of 1,605 notes held over up to 24 attacks, with
beams of 1, 1,000 and none (9.4 to 9.9 MiB, before 9.4 to 10.3).

The network stores 58 bytes per note and refuses more than 1,000,000 notes in one
hand. The statistics store nothing per note: against the build before this change,
outputs are byte-identical and the peak for 10,000 notes is 30.2 MiB in both.

## Refitting the BEM-1 weights: no gain shown

    python evaluation/history_checks.py refit ROOT split-audit.json out.json --binary target/release/bcno-apf --works works.json

The default weights were set by hand before the history model existed. A nested
search tests whether they should change: in each outer fold, coordinate search
over the nine weights, scored on inner folds, then one score on the outer fold.
Inner and outer folds both split works. Refitted weights reach 74.7%
against 74.6% (95% paired bootstrap over works -1.2 to +1.2 points; ahead on 8
works, behind on 5; 11,970 notes). The folds picked these weights:

    2 1  8  2  0 12 0 2 20
    4 4 16  3  5 12 0 2 10
    4 0  0  0 10 24 0 4 10
    8 4 32  6  4 24 0 4 20
    8 8 32 12 10  0 6 4 20

The defaults stay. This is exploratory: the same recordings served to
choose the history model.

## Recurrent network over the whole score

    python evaluation/for_elise.py fetch FOR_ELISE
    python evaluation/for_elise.py label FOR_ELISE
    python evaluation/recurrent_model.py PIANOVAM FOR_ELISE works.json model.recurrent

A bidirectional LSTM (two layers of 128 units each way) reads all notes of a hand and
scores each finger and each pair of successive fingers; tables add the interval to the
last note and the one before it. `src/bem/recurrent.rs` runs it. The search does not use
these scores as they are: it pays for the probability that the finger is wrong, given the
fixed fingers in the score, plus BEM-1's costs, under BEM-1's hand limits.

Training adds FürElise, whose finger labels [for_elise.py](for_elise.py) derives from
hand motion. Agreement on the 166 training recordings in four folds, which share no work
between training and scoring and no FürElise pianist (PianoVAM pianists do recur). The
network alone, without BEM-1:

| Trained on | PianoVAM, 265,944 labels | FürElise, 193,702 labels |
|---|---:|---:|
| PianoVAM | 69.8% | 74.8% |
| both | 71.7% | 79.3% |
| both, mean of two networks | 72.0% | 79.6% |

These cover every labelled note, so they are not comparable with the 79.2% above, which
is for passages without a missing label. On one of the folds, the CLI and the published
networks (the networks only on the first 300 notes of each recording):

| System | PianoVAM | FürElise |
|---|---:|---:|
| BEM-1 + recurrent network | 78.4% | 80.6% |
| BEM-1 | 69.6% | 71.2% |
| ArGNN, published / fine-tuned on the same data | 61.2% / 68.0% | 71.1% / 71.9% |
| ArLSTM, published / fine-tuned on the same data | 64.7% / 66.8% | 67.8% / 69.6% |

A synthetic score of 1,000 notes takes 0.37 s with two networks (13 MB), 0.02 s with the
window network and 0.01 s without a model, on one core of a shared machine.

All of this is exploratory: the same folds served to choose the network. The final test
is in [second_test.md](second_test.md).

### Other encoders

    python evaluation/encoder_study.py run PIANOVAM LABELS works.json OUT --encoder mixed --width 128 --epochs 10 --rate 1e-3 --warm 200
    python evaluation/encoder_study.py report works.json OUT lstm-0 mixed-0 lstm-0+mixed-0

Does a Transformer do better than the LSTM? [encoder_study.py](encoder_study.py) swaps
only the encoder and keeps the inputs, CRF, loss and data. Networks alone, without BEM-1,
seed 0, on four folds of 221 recordings that share no work and no FürElise pianist.
**This is a historical comparison, not verified:** only the LSTM was run again with a record of
its notes, labels and folds. The Transformers of this table were run before such records existed.

| Encoder | Parameters | PianoVAM, 317,063 labels | FürElise, 266,807 labels | Lead over the LSTM, all labels |
|---|---:|---:|---:|---:|
| LSTM | 0.66 M | 74.0% | 79.0% | |
| Graph Transformer: attention sees interval, time gap and overlap | 0.57 M | 73.4% | 78.8% | -0.6 to -0.1 |
| the same with a convolution in each block | 0.77 M | 74.0% | 79.1% | -0.2 to +0.3 |
| mean of LSTM and Graph Transformer | | 74.6% | 79.7% | +0.5 to +0.9 |
| mean of LSTM and Graph Transformer with convolution | | 74.7% | 79.8% | +0.6 to +0.9 |

The leads are 95% paired intervals over works, in points. No Transformer beat the LSTM
alone, although they trained for 10 epochs against 6. Averaging two networks helps;
whether it helps more than two LSTMs is not settled by this table. Settings of the
Transformers were set once, not searched. The folds and recordings differ from the table
above, so compare only within this one.

### Two kinds of network in the CLI

    python evaluation/encoder_study.py run PIANOVAM LABELS works.json OUT --encoder lstm --name lstm-0
    python evaluation/encoder_study.py run PIANOVAM LABELS works.json OUT --encoder mixed --across --width 128 --epochs 10 --rate 1e-3 --warm 200 --name mixacross-0
    python evaluation/encoder_study.py cli PIANOVAM LABELS works.json OUT BINARY lstm-0 lstm-0+lstm-1 lstm-0+mixacross-0

The format `BEM-1-networks-v1` ([networks.rs](../src/bem/networks.rs)) holds LSTMs and
graph Transformers with convolution, and averages their finger probabilities. With
`--across` a network also reads the two notes the other hand struck last and the next two.
On the same folds, networks alone, all 583,870 labels:

| Networks | Agreement | Lead over the LSTM |
|---|---:|---:|
| LSTM | 76.2% | |
| Graph Transformer with convolution and the other hand | 76.6% | -0.1 to +0.7 |
| two LSTMs | 76.5% | +0.2 to +0.4 |
| LSTM and that Transformer, the chosen pair | 77.3% | +0.8 to +1.3 |

Each run of this table recorded its notes, labels, works and folds, and `report` refuses runs
that differ in any of them. The LSTM of seed 0 and the Transformer were trained a second
time for that record; both gave the networks or probabilities of the first run bit for bit.

Two other pairs were compared in runs without such a record, so their figures are historical and not
verified: the LSTM with the Transformer that does not read the other hand (77.0%), and
both networks with the other hand (77.3%).

BEM-1's own terms already make up for part of the pair's lead. Fingers
of the CLI with the hands given, in passages of about 300 notes:

| Networks in the CLI | PianoVAM | FürElise | All | Lead over two LSTMs, all |
|---|---:|---:|---:|---:|
| one LSTM | 74.8% | 80.3% | 77.3% | |
| two LSTMs, as `recurrent_model.py` trains | 74.9% | 80.5% | 77.5% | |
| LSTM and Transformer, the chosen pair | **75.2%** | **80.6%** | **77.7%** | +0.1 to +0.3 |

So the pair is ahead by 0.2 points of the model used so far, not by one. On FürElise alone
the interval (-0.1 to +0.3) includes zero. No passage failed. 1,000 notes take 0.44 s of
CPU with the pair, 0.25 s with two LSTMs and 0.01 s without a network. These times are from
before the change under [Vector instructions and threads](#vector-instructions-and-threads).

Before a hand is computed, the multiply-adds of all networks of the file are added up and checked
against one limit, and so is the memory of the largest network with the mean. The pair
takes up to about 75,000 notes per hand.

The CLI table uses the networks of the recorded runs.

The pair was then scored on six pieces of another data set: [sky_piano.md](sky_piano.md).

## Agreement of automatic with human labels

    python evaluation/history_checks.py labels ROOT split-audit.json out.json

On the 11 human-labelled recordings, 1,588 of the 1,800 human labels also have an
automatic label, and 1,520 of those (95.7%) are equal. No system was scored.

This does not establish the quality of the training labels. The other 212 notes
have no automatic label and may be the harder ones, and the human-labelled
recordings may differ from the training recordings. How much of the remaining
disagreement in cross-validation is label error is unknown.

Both checks ran with audit SHA-256 `066ce65c187d...`, and refit with binary
`d1d355530905...`. The scripts write full hashes and per-fold results; those files
stay outside the repository with the corpus.

## Speed

    python evaluation/speed.py BASELINE CANDIDATE out.json --history-model MODEL

Baseline is commit 79ef9b2 (binary `a44b916908d8...`), candidate the version that
added this section (binary `d1d355530905...`). CPU time includes process start and
XML: median of 40 alternating runs on one shared 4-CPU Xeon 2.8 GHz machine. Peak
memory is the largest value sampled in 5 runs, so a lower bound. The driver stops
if any pair of outputs is not byte-identical.

| Synthetic right-hand score | Model | CPU before | CPU now | Sampled peak before / now |
|---|---|---:|---:|---:|
| 1,509 notes, chords and overlaps | none | 47.3 ms | 35.1 ms | 8.6 / 8.6 MiB |
| 1,509 notes, chords and overlaps | history | 51.3 ms | 37.5 ms | 8.8 / 8.7 MiB |
| 3,000 notes, single line | none | 30.4 ms | 28.5 ms | 11.4 / 11.4 MiB |
| 3,000 notes, single line | history | 143.3 ms | 32.8 ms | 11.6 / 11.6 MiB |

Absolute times vary with the load on the machine: an earlier session measured 78.7
and 54.1 ms for the second row. Compare only times from the same session.

Search states now use a cheaper hash, and single lines with a model use the
dedicated monophonic search. The hash does not resist inputs crafted to collide,
which could make a search very slow. Do not expose the CLI to untrusted scores
without a time limit.

### Recurrent model

The same driver with a recurrent model (`BEM-1-recurrent-v1`). The trained model is
private, so the model was drawn by `random_model` in `test_recurrent.py` at the usual
size: two networks, 128 hidden units, two layers, 10.9 MB of text. Its weights do not
change the size of the products, but zero inputs are skipped, so the share of zeros
after the first layer changes the work and the time a little. Both binaries were
built by `cargo build --locked --release` with rustc 1.97.0 (2d8144b78 2026-07-07),
the profile of `Cargo.toml` and no `RUSTFLAGS`, so for baseline x86-64 without AVX.
Median of 20 alternating runs on a shared 4-CPU Xeon 2.3 GHz under Linux 6.18. Every
pair of outputs was byte-identical. SHA-256:

    baseline, commit 706d2af  21abd357bb3c78d088d1c5374135bc1352ada1f4cf18e209d83fe1647416cfc6
    candidate                 bc4ddb9adb51dec0ec3cedf90b860b66a763968771091e726f4e0a21493feecd
    model                     cbadc37d51e56c51ff6e7bc3edaf69a816882bf1f0bd9832d753cc5196425db6

| Synthetic right-hand score | Model | CPU before | CPU now | Sampled peak before / now |
|---|---|---:|---:|---:|
| 1,509 notes, chords and overlaps | none | 15.3 ms | 15.8 ms | 8.8 / 8.8 MiB |
| 1,509 notes, chords and overlaps | recurrent | 359.9 ms | 310.9 ms | 19.2 / 19.1 MiB |
| 3,000 notes, single line | none | 15.5 ms | 15.9 ms | 11.6 / 11.6 MiB |
| 3,000 notes, single line | recurrent | 612.7 ms | 509.3 ms | 21.0 / 21.1 MiB |

A 1,000-note line from `line(1000)` takes about 6 ms without a model and 198 ms with
it (230 ms before; median of 9 runs). Before this change, with timers added to a test
build, the time of that line split into about 40 ms to read and parse the model file,
60 ms for the products of inputs and weights, 50 ms for those of states and weights,
65 ms for sigmoid and tanh, and a few ms for the marginals and the search. This
change makes only the products faster. The usual model needs about 1.3 million
multiply-adds per note, so it cannot reach #16's target of 10 ms per 1,000 notes on
one core of this machine. Getting there would need a smaller model, which changes the
results.

Only the loops of the products changed: a block of 32 outputs is held in a local
array while every input is added, in the same order as before, so the sums are the
same to the bit (`accumulate_keeps_every_bit`). Whether the block stays in registers,
and so how much time is saved, depends on the compiler and the target.

### Vector instructions and threads

The networks now use the widest vectors the processor has (AVX-512 or AVX2 with fused
products, SSE2 or NEON otherwise), chosen when the program runs
([kernel.rs](../src/bem/kernel.rs)). Sequences are multiplied several notes at a time,
sigmoid, tanh and exp are computed in vectors, the chain is summed without logarithms, and
the last block of the Transformer skips the notes that only give context. The networks, the
two directions of an LSTM and the windows of the Transformer run on up to 8 threads.

Baseline is commit 66f9c20 (binary `100d4a96cd1c...`), candidate commit f7f1614 (binary
`ebeafc680696...`), with the chosen pair (model `c8c960feb041...`, private). Wall time of
the whole program, with reading the model: median of 15 alternating runs on a shared 4-CPU
Xeon 2.3 GHz with AVX-512, whose timings vary by 20% and more between sessions.

| Input | Model | 1 CPU before | 1 CPU now | 4 CPUs before | 4 CPUs now |
|---|---|---:|---:|---:|---:|
| `line(1000)` | pair | 386 ms | 111 ms | 362 ms | 58 ms |
| `line(3000)` | pair | 1,367 ms | 286 ms | 1,219 ms | 115 ms |
| `line(1000)` | its LSTM alone | 125 ms | 42 ms | 125 ms | 35 ms |
| 8 notes: mostly reading the model | pair | 74 ms | 35 ms | 71 ms | 27 ms |

CPU time and memory of `speed.py` (20 runs, 4 CPUs, every pair of outputs byte-identical):

| Synthetic right-hand score | Model | CPU before | CPU now | Sampled peak before / now |
|---|---|---:|---:|---:|
| 1,509 notes, chords and overlaps | none | 15.7 ms | 15.5 ms | 9.1 / 9.1 MiB |
| 1,509 notes, chords and overlaps | pair | 565.0 ms | 199.5 ms | 22.9 / 34.0 MiB |
| 3,000 notes, single line | none | 18.8 ms | 19.6 ms | 11.6 / 11.8 MiB |
| 3,000 notes, single line | pair | 1,333.8 ms | 339.9 ms | 22.9 / 41.9 MiB |

**No finger changed on the recordings below. That is a measurement, not a guarantee for every
score**, because the networks' numbers are not the same to the bit:

- `exp` is a polynomial instead of the system's, and stops at `e^-87` and `e^88`. GELU keeps
  its approximate formula and takes this `exp`.
- Sums over a row are taken in 16 parts, so in another order.
- Products are rounded once with their sum where the processor can (AVX2, AVX-512, NEON), and
  twice where it cannot (SSE2).
- The probabilities of the fingers come from scaled products instead of sums of logarithms.

On 238 recordings of PianoVAM and FürElise with both hands (281 scores, 770,371 notes) every
output file was byte-identical to the baseline's. The probabilities of the fingers differed by
at most 7.9e-7. The search takes them as costs in whole thousandths, and 91 of 3,851,855 costs
fell on the other side of a boundary, each by one unit. None of these changed a finger here,
but where two fingerings cost almost the same, one could. A test holds probabilities at such
boundaries: a cost moves by at most one unit, the other fingering found costs at most two units
per note more, and some fingerings do change.

On a sixth of the scores (139,556 notes), builds held to AVX2 and to SSE2 also changed no
finger. No label was read. With NEON, under emulation (qemu), the 24 shortest scores (6,112
notes) had the same output files; its speed was not measured. Unit tests run each set of
instructions that the processor has, against sums with that set's rounding. They also pass on
an emulated processor without AVX and FMA (qemu, Nehalem).

Before a hand is computed, the bytes of all buffers are counted, with those of a fixed size and
those that threads hold at the same time. A test compares the count with the bytes in use,
for sizes around those of a window.

#16's target of 10 ms per 1,000 notes is still missed. It needs a smaller model, which
changes the results. Measured on that sixth, against the pair:

| Change | 1,000 notes, 1 CPU, fastest of 60 runs | Fingers that change |
|---|---:|---:|
| none | 99 ms | |
| Transformer windows with 32 notes of context instead of 64 | 86 ms | 1.0% |
| the LSTM alone (77.3% instead of 77.7% [in cross-validation](#two-kinds-of-network-in-the-cli)) | 36 ms | 4.6% |

So neither reaches it. About 30 ms of the first row, and 15 ms of the last, are spent reading
the model from text; see below. The default is unchanged.

### Packed model files

`bcno-apf pack-model` writes a text model with networks in binary form
([packed.rs](../src/bem/packed.rs)), with the same numbers to the bit; it reads the result
back and compares every bit of the numbers before it writes. The chosen pair shrinks from 14.8 to 5.7 MB.
Wall time of the whole program on the machine above, median of 25 alternating runs:

| Input | 1 CPU, text | 1 CPU, packed | 4 CPUs, text | 4 CPUs, packed |
|---|---:|---:|---:|---:|
| 8 notes: mostly reading the model | 26 ms | 7 ms | 22 ms | 7 ms |
| `line(1000)` | 113 ms | 90 ms | 56 ms | 40 ms |

The output files of the 281 scores above are byte-identical with the packed model too.

Lines of either form are read one at a time, and a line with the wrong count of numbers is
refused before they are stored. So a damaged file takes little memory beyond its own bytes: 128
MiB of line breaks, the largest file accepted, peak at 131 MiB.

Models beyond these sizes are refused, in either form:

| Part | Limit |
|---|---|
| file | 128 MiB |
| line with a format name or sizes | 256 bytes, since `pack-model` was added |
| networks in a `networks` file | 8 |
| LSTM | 4 layers, 512 hidden units; 16 members in a `recurrent` or `hands` file |
| mixed network | 16 layers, width 512, 16 heads |
