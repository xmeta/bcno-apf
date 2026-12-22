# PIG evaluation

Use Python 3.10+ from the repository root.

    python evaluation/pig.py estimate.txt reference1.txt reference2.txt
    python -B -m unittest discover -s evaluation

Input is aligned eight-column PIG text with unique IDs, positive durations,
spelled pitches and signed finger labels. IDs, order, pitch spelling and
times must match exactly. No implicit alignment or dropping failed notes.
Output is per-piece fractions. General compares full fingering strings.
Other scores compare key presses, split by predicted hand, with the published
switch penalties. Highest can select different references for each hand.

Reference: Nakamura, Saito and Yoshii, [Statistical Learning and Estimation of
Piano Fingering](https://doi.org/10.1016/j.ins.2019.12.068), 2020.
For differential testing obtain the [official software](https://statpianofingering.github.io/demo.html)
SourceCode_v190921.zip (SHA256 e2c15638794a71ab8e4aed0ffaa89d38bf86b56f6c64c602b54531673eeaf26c).
From the extracted SourceCode directory on Linux:

    mkdir -p Binary
    g++ -O2 Code/Evaluate_MultipleGroundTruth.cpp -o Binary/Evaluate_MultipleGroundTruth
    g++ -O2 Code/FingeringHMM1_Run_v181122.cpp -o Binary/FingeringHMM1_Run
    export PIG_SOURCE="$PWD"

Run the unittest command again from the repository. The optional check
uses 32 synthetic two-hand scores (seed 42), including one first-order HMM
prediction with the supplied parameters. The official evaluator assumes
both hands are populated. No dataset or external code is bundled. The
[PIG dataset](https://beam.kisarazu.ac.jp/saito/research/PianoFingeringDataset/)
is restricted to nonprofit academic use. These tests establish no held-out
accuracy, training split, or pianist preference.
