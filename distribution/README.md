# BCNO-APF pretrained package

Extract the entire archive. No Python, Rust or GPU is required for inference.
The launcher explicitly selects the bundled EventV1 model; the original executable
retains its existing default behavior.

Windows PowerShell:

    .\finger.ps1 input.mxl output.mxl
    .\finger.ps1 input.mid output.json --auto-hands

Linux x64 and macOS arm64 (extract with `unzip` so that the executable bit is kept):

    sh ./finger.sh input.mxl output.mxl
    sh ./finger.sh input.mid output.json --auto-hands

Use the executable directly with --history-model FILE to select another model.
MusicXML uses staff-based hands by default. MIDI requires an explicit hand
assignment option. Existing outputs are not overwritten. Review generated
fingerings before performance. See MODEL_CARD.md for the actual checkpoint
provenance and limitations. Verify SHA256SUMS.txt before use.

Package targets are Windows x64, Linux x64 (glibc) and macOS arm64 (Apple silicon).
The Native packages CI workflow builds all three from the same revision, converts the
same MusicXML and MIDI inputs with each, and requires the Linux and macOS outputs to be
byte-identical to the Windows outputs. The Linux executable needs a glibc at least as new
as the one on the CI build machine (the workflow summary shows the newest glibc symbol it
uses). The macOS executable is not signed or notarized, so macOS may refuse to open it.
If PowerShell blocks scripts, use the executable directly with --history-model models/event.packed rather than changing system policy.
Maintainers: run python distribution/package.py --target windows-x64|linux-x64|macos-arm64 --model PATH --revision FULL_SHA --output NEW_ZIP from the source checkout (the default target is windows-x64). Packaging builds a fresh executable for that target using Cargo and requires its Rust target (MSVC on Windows). Build each target on its own platform. Python and Rust are not needed for inference.
