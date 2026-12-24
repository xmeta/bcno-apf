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

## Interpretation and limitations

Fixed four-note pooling loses about 2.90 percentage points versus event pooling; mean pooling loses 0.039 and removing the gate loses 0.261. This supports event grouping, but does not establish mean-pooling noninferiority. Two seeds are insufficient to characterize training variance. CUDA scatter operations may be nondeterministic. The prototype layers argument does not control its fixed two-stage depth. Automatic labels are not independent human judgments. Development model selection introduces optimism. No peak memory measurement, constrained decoding result for the event model, or WASM result is available. The baseline process returned exit 1 despite complete saved results; cause unknown.

## Reproducibility status

Baseline implementation: evaluation/encoder_study.py at 578bf0fc386d263d1b20770b514ef49e12844a5e. Prototype scripts and checkpoints remain private; this report is an aggregate record, not a complete runnable reproduction. Public synthetic fixtures and export parity are planned in #259. No recording identities, labels or checkpoints are included.
