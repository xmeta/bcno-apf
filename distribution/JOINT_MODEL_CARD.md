# Joint-all4 web model

Full-development checkpoint `trunk-all.pt`, SHA-256 `c882cc249680426a9c17b5882d8be25a980053a3fea2b537dfec33ee2c20fbe9`.
Export: `python evaluation/export_joint.py trunk-all.pt export-dir`.
Packed model SHA-256: `458f516e67b1b281012efbcfb55711cfd535e41d5c98a748f7d825427becad33`.
1,939,973 float32 parameters; 7,759,910 bytes including format header.
Width 160, 3 blocks, 8 epochs, learning rate 0.002, seed 0, CUDA, MOSA and SKY initialization. See `docs/published-results.md` for development cross-validation, which does not evaluate this exact full-development checkpoint.

## Development diagnostics (not independent evaluation)
Two SKY-Piano work examples, 1,130 uniquely matched MIDI notes (same pitch, onset within 3 ms; six ambiguous matches excluded). Work overlap with training is known; performance overlap is unconfirmed.
EventV1: 775/1130 exact hand and finger. Joint guided search: 801/1130 with one candidate, 806/1130 with eight candidates. Candidate count differs from baseline. These are exploratory results, not a generalization claim. Independent held-out comparison remains outstanding.

Owner authorized publication of model weights; source recordings and private evaluation data are not included. The historical EventV1 model card remains available in the repository.

## Public inference regression

Run `python evaluation/joint_golden.py` with NumPy and PyTorch (reference generated with PyTorch 2.11.0+cu128 on CPU). The script reconstructs the Python model from the SHA-256-pinned public packed weights and uses only synthetic notes. `cargo test --release --locked public_golden_predict` checks all 18 reference arrays (1, 7, 33, 385, 513, 769 notes; 18,788 scalar values), including automatic and fixed hands and window boundaries, with absolute tolerance 1e-4. No private checkpoint or Python installation is needed for the Rust test.
