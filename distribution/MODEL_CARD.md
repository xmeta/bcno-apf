# EventV1 deployment model
Training source: PianoVAM v1.2, 30 development recordings, 201932 notes.
Dataset metadata license: CC BY-NC 4.0; this is not a determination of the license of trained weights.
Architecture: Fast-GraphConformer, width 128, 8 heads, CRF, seed 1.
Training: 12 epochs, chunk 128, AdamW, initial LR 0.003, warmup 50, CUDA.
Source revision: 61c5e342d1c9a9a634ad76a0651d6388fb3dd757.
No source recordings or private evaluation data are distributed.
The 71.089% development CV result refers to earlier fold models, not this checkpoint.
Independent held-out accuracy of this checkpoint has not been measured.
