# BCNO-APF pretrained package

Extract the entire archive. No Python, Rust or GPU is required for inference.
The launcher explicitly selects the bundled EventV1 model; the original executable
retains its existing default behavior.

Windows PowerShell:

    .\finger.ps1 input.mxl output.mxl
    .\finger.ps1 input.mid output.json --auto-hands

Linux/macOS:

    sh ./finger.sh input.mxl output.mxl
    sh ./finger.sh input.mid output.json --auto-hands

Use the executable directly with --history-model FILE to select another model.
MusicXML uses staff-based hands by default. MIDI requires an explicit hand
assignment option. Existing outputs are not overwritten. Review generated
fingerings before performance. See MODEL_CARD.md for the actual checkpoint
provenance and limitations. Verify SHA256SUMS.txt before use.
