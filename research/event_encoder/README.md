# Event-aware multiscale encoders for automatic piano fingering

Development research report, 2026-12-25. Related #256, #259, #260.

## Abstract

We investigate whether grouping notes by simultaneous onset improves fixed-hand fingering prediction. On four work-disjoint development folds, the event-aware Fast-GraphConformer-inspired prototype achieved 70.517% and 70.808% marginal label agreement in two seeds. These are not independent test scores or PIG metrics.

## Methods

The encoder projects note features, applies local depthwise convolution, pools notes sharing an onset with learned sigmoid weights, applies graph-relative coarse attention and convolution, gathers event features back to notes and fuses them through a sigmoid gate and layer normalization. Each note retains its own output. The existing second-order CRF supplies marginal probabilities. Inspired by Zipformer (arXiv:2310.11230) and FastConformer (arXiv:2305.05084), not reproductions.

## Experimental protocol

PianoVAM v1.2 training-role subset: 30 recordings, 13 work groups, 201932 notes, 157218 known automatic labels. Four work-disjoint folds; fixed hands; no spent final-test reuse. Score = correct marginal argmax labels / known labels, pooled across folds. Width 128, six epochs, chunk 128, learning rate .003, warmup 50, no cross-hand features. Windows can split chords; equality of float32 onsets is local to a window. Windows 11, RTX 2070 SUPER, PyTorch 2.11.0+cu128.

## Results

| Run | Model | Correct | Total | Agreement (%) | Parameters | Fit seconds | Score seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | graph | 106599 | 157218 | 67.803 | 301882 | 124.24 | 24.84 |
| baseline | lstm | 104925 | 157218 | 66.739 | 214146 | 119.02 | 24.22 |
| baseline | mixed | 106467 | 157218 | 67.719 | 404026 | 125.07 | 27.34 |
| fixed_hybrid | fastgraph | 106309 | 157218 | 67.619 | 337466 | 129.26 | 26.98 |
| fixed_hybrid | zipconformer | 105931 | 157218 | 67.378 | 404626 | 130.96 | 28.48 |
| event | fastgraph | 110865 | 157218 | 70.517 | 370491 | 127.32 | 27.79 |
| event | zipconformer | 109765 | 157218 | 69.817 | 437651 | 131.25 | 29.15 |
| seed1 | fastgraph | 111323 | 157218 | 70.808 | 370491 | 127.80 | 28.37 |
| ablation | fixed | 106300 | 157218 | 67.613 | 370491 | 122.08 | 28.12 |
| ablation | mean | 110804 | 157218 | 70.478 | 370491 | 124.43 | 28.08 |
| ablation | nogate | 110454 | 157218 | 70.255 | 370491 | 121.90 | 26.95 |
| checkpoint | fastgraph | 110891 | 157218 | 70.533 | 370491 | 127.68 | 35.71 |

Per-fold counts and timings are in [aggregate.json](aggregate.json). Checkpoint score timing includes reload and a representative-recording parity check, so is not directly comparable. Ablations retain unused parameters.

## Mathematical formulation

For note embeddings h_i and onset event g(i), define a_i = sigmoid(w^T h_i + b) and z_j = sum_{i:g(i)=j} a_i h_i / sum_{i:g(i)=j} a_i over valid notes. Event attention transforms z into u using relative pitch, time and overlap features. The output is LayerNorm(h_i + sigmoid(W[h_i;u_g(i)] + c) elementwise-multiplied by u_g(i)). The event representation uses minimum onset, maximum offset and floored mean pitch. Padding is masked. With N notes and E events, coarse dense attention has O(E^2) pair count rather than O(N^2); E <= N, so no asymptotic gain is guaranteed for monophony. This is not a measured runtime bound.

## Paired uncertainty analysis

Resample the 13 work groups with replacement, 10000 draws, NumPy RNG seed 42. Each draw computes the difference in pooled label agreement, weighting by known label counts. Percentile intervals are descriptive, not adjusted for model selection or multiple comparisons.

| Comparator | Difference (pp) | 95% interval (pp) | Improved works |
|---|---:|---:|---:|
| lstm | 3.778 | [2.626, 4.909] | 13/13 |
| graph | 2.713 | [1.556, 3.792] | 12/13 |
| mixed | 2.797 | [1.858, 3.841] | 12/13 |
| mean | 0.039 | [-0.026, 0.103] | 10/13 |
| nogate | 0.261 | [0.103, 0.432] | 10/13 |
| fixed | 2.904 | [1.814, 4.169] | 13/13 |

## Interpretation and limitations

Fixed four-note pooling loses about 2.90 percentage points versus event pooling; mean pooling loses 0.039 and removing the gate loses 0.261. This supports event grouping, but does not establish mean-pooling noninferiority. Two seeds are insufficient to characterize training variance. CUDA scatter operations may be nondeterministic. The prototype layers argument does not control its fixed two-stage depth. Automatic labels are not independent human judgments. Development model selection introduces optimism. No peak memory measurement, constrained decoding result for the event model, or WASM result is available. The baseline process returned exit 1 despite complete saved results; cause unknown.

## Reproducibility status

Baseline implementation: evaluation/encoder_study.py at 578bf0fc386d263d1b20770b514ef49e12844a5e. Prototype scripts and checkpoints remain private; this report is an aggregate record, not a complete runnable reproduction. Public synthetic fixtures and export parity are planned in #259. No recording identities, labels or checkpoints are included.

## Rust inference integration (issue #259)

The EventV1 network container retains the existing second-order CRF and constrained decoder. The exporter emits one network with 58 encoder parameter rows and two chain tables. Packed storage preserves float32 weights without quantization.

### Constrained decoding on development folds

| Model | Correct / known | Agreement (%) | CLI seconds |
|---|---:|---:|---:|
| LSTM | 110029 / 157218 | 69.985 | 41.402 |
| Mixed | 110551 / 157218 | 70.317 | 45.342 |
| LSTM + Mixed | 111006 / 157218 | 70.606 | 46.783 |
| Event, text | 111764 / 157218 | 71.089 | 62.335 |
| Event, packed | 111764 / 157218 | 71.089 | 52.746 |
| Event, parallel windows | 111764 / 157218 | 71.089 | 46.812 |

All 30 recording counts remained unchanged across Event optimizations; no inference failures in 690 passages. Timings are single runs including CLI overhead, not controlled latency distributions. The parallel version is not demonstrated faster than the ensemble. The Event gain over the ensemble is 0.482 percentage points (paired work bootstrap descriptive 95% interval [0, 1.016], 9/13 improved works). The data are development folds with automatic labels, not an independent final test.

### Numerical and resource validation

Four private checkpoints exported identically to the evaluated text models (line-wise comparison). Synthetic 256-note checkpoint comparisons against PyTorch give maximum encoder error 2.385e-6 and maximum logits error 1.669e-6, below the 2e-4 tolerance. The public synthetic fixture gives maximum encoder error 6.557e-7.

Isolated allocator tests passed 16 conditions. At 1024 notes with up to eight workers, width 128 / eight heads used 21918968 additional heap bytes versus 81811304 counted; width 512 / sixteen heads used 58166520 versus 232019816 counted. These measurements exclude preloaded weights, thread stacks and process overhead; they do not prove a universal memory bound. The work estimate counts neural operations, not all tempo-map processing.

Native release regression suite at de83e6f: 261 passed, zero failed, nine ignored (private checkpoint test and isolated allocator child run separately). A wasm32-unknown-unknown cargo check passed before the test-only dimension extensions; browser execution remains unverified.

The earlier limitations and reproducibility status above describe the prototype study at publication. This section updates the constrained decoding, export, and allocation evidence. No private checkpoints, recording identities or labels are included.

### Real-passage optimization parity

All 690 passages (202, 205, 111, 172 per fold) produced identical fingering sequences between de83e6f and a derived reference using per-note tempo integration, sequential windows and fresh per-window workspace. Both used identical packed checkpoints. Relation-table optimization was retained on both sides; this is not a comparison against the original historical binary. All 30 recording counts matched the earlier parallel evaluation.

### Repeated CLI timing

Five repetitions of four folds for both models, alternating order by repetition and fold, yielded identical per-recording counts across repetitions and no failures. Full-fold sums in seconds:

- event: 48.304, 47.906, 48.244, 47.774, 47.651; median 47.906.
- lstm+mixed: 52.724, 53.112, 54.217, 52.910, 51.701; median 52.910.

Median paired speedup: 1.107x. The ensemble used its existing text container while Event used packed storage; this is an end-to-end configuration comparison, not an isolated encoder benchmark.

### Matched packed-container timing

Both models used packed float32 containers in a second five-repetition alternating-order experiment. All 40 fold-level recording counts matched the preceding experiment. Full-fold sums in seconds:

- event: 46.838, 52.864, 47.392, 47.093, 45.798; median 47.093.
- lstm+mixed: 47.443, 52.246, 47.902, 47.771, 46.489; median 47.771.

Median paired speedup: 1.013x. Packed model size is about 1736229 bytes for Event versus 2448442 for the ensemble. This comparison includes CLI overhead and does not establish an isolated encoder speedup.

### Review follow-up

EventV1 preserves the training-time float32 onset grouping convention. If distinct integer attack ticks collapse to the same float32 onset, inference rejects the input rather than silently pooling different attacks. This is a deliberate domain restriction, not an integer-time redesign.

Regenerate the public synthetic fixture with `python research/event_encoder/generate_fixture.py <new-output-path>` (PyTorch 2.11). The generator uses no private data. The Rust fixture test checks finite encoder outputs, 210 logits and 35 CRF marginals against exhaustive enumeration of 15625 paths with one pinned finger and synthetic nonzero finger-dependent pair and triple transition tables (constant across pitch contexts). The public encoder maximum absolute error is 6.557e-7; all comparisons use absolute tolerance 2e-4.

The CLI test compares text and packed output for Event alone and an Event/LSTM/Mixed ensemble in fixed-staff and automatic hand assignment modes, checking the first note's pinned finger by parsing XML. Event-specific admission rejects an artificially oversized resource estimate before inference. WASM builds explicitly select one worker; browser execution remains unverified.

The post-review development regression used the same four packed fold checkpoints and 690 passages (30 recordings, 13 works, 157218 labelled notes per model). All eight fold/model recording-count dictionaries exactly matched the previous run. Event: 111764 correct, zero failures, 49.078457 s; LSTM+Mixed: 111006 correct, zero failures, 49.640251 s. Binary SHA-256: 19083b723cf6279cb50e733467249b1b3409dd24d6a3604fe5ee37215aba8aa8. This is a single repeat, not a new independent accuracy or speed claim.
