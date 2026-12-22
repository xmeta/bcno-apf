use std::{fs, process::Command};

#[test]
fn train_and_apply_on_synthetic_repetitions() {
    let root = std::env::temp_dir().join(format!(
        "apf-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("input.xml"),
        include_str!("../examples/repeat.musicxml"),
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(!run(&["train", "incomplete", "input.xml"]));
    assert!(!root.join("incomplete").exists());
    assert!(run(&["input.xml", "default.xml"]));
    assert!(run(&["input.xml", "teacher.xml", "--classic"]));
    assert!(run(&["train", "model", "teacher.xml"]));
    assert!(!run(&["train", "model", "teacher.xml"]));
    assert!(run(&["input.xml", "result.xml", "--weights", "model"]));
    let read = |name: &str| fs::read_to_string(root.join(name)).unwrap();
    assert!(read("model").starts_with("BEM-1-semitone-v2 "));
    fs::write(root.join("legacy"), "BEM-1 2 2 16 3 5 12 6 2 10").unwrap();
    assert!(!run(&["input.xml", "legacy.xml", "--weights", "legacy"]));
    assert!(!root.join("legacy.xml").exists());
    fs::remove_file(root.join("legacy")).unwrap();
    assert_ne!(read("default.xml"), read("teacher.xml"));
    assert_eq!(read("teacher.xml"), read("result.xml"));
    assert!(!run(&["train-crf", "missing", "input.xml"]));
    assert!(!root.join("missing").exists());
    assert!(run(&["train-crf", "multi", "default.xml", "teacher.xml"]));
    assert!(run(&[
        "train-crf",
        "dedup",
        "teacher.xml",
        "default.xml",
        "teacher.xml"
    ]));
    assert!(read("multi").starts_with("BEM-1-semitone-v2 "));
    assert_eq!(read("multi"), read("dedup"));
    assert!(run(&["input.xml", "crf.xml", "--weights", "multi"]));
    assert!(!run(&["train-crf", "multi", "teacher.xml"]));
    assert!(run(&[
        "train-crf",
        "separate",
        "teacher.xml",
        "--next",
        "default.xml"
    ]));
    assert!(run(&["input.xml", "default.mxl"]));
    assert!(run(&["default.mxl", "roundtrip.xml"]));
    assert_eq!(read("default.xml"), read("roundtrip.xml"));
    assert!(run(&["default.mxl", "again.mxl"]));
    assert!(run(&["again.mxl", "again.xml"]));
    assert_eq!(read("default.xml"), read("again.xml"));
    assert!(run(&["train", "mxl-model", "default.mxl"]));
    assert!(run(&["train-crf", "mxl-crf", "default.mxl"]));
    assert!(!run(&["input.xml", "default.mxl"]));
    fs::write(root.join("bad.mxl"), b"invalid zip").unwrap();
    assert!(!run(&["bad.mxl", "bad.xml"]));
    assert!(!root.join("bad.xml").exists());
    for name in [
        "default.mxl",
        "roundtrip.xml",
        "again.mxl",
        "again.xml",
        "mxl-model",
        "mxl-crf",
        "bad.mxl",
        "multi",
        "dedup",
        "crf.xml",
        "separate",
        "input.xml",
        "default.xml",
        "teacher.xml",
        "model",
        "result.xml",
    ] {
        fs::remove_file(root.join(name)).unwrap()
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn context_model_cli_contract() {
    let root = std::env::temp_dir().join(format!(
        "apf-context-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("input.xml"),
        include_str!("../examples/scale.musicxml"),
    )
    .unwrap();
    let model = concat!(
        "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150\n",
        "span displacement non_thumb_crossing thumb_pass short_black rapid_repetition three_note speed_excess same_finger_pitch\n",
        "single_normal 2 2 16 3 5 12 6 2 10\n",
        "chord_normal 2 2 16 3 5 12 6 2 10\n",
        "single_short 2 2 16 3 5 12 6 2 10\n",
        "chord_short 2 2 16 3 5 12 6 2 10\n"
    );
    fs::write(root.join("model.bem2"), model).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap()
    };
    assert!(run(&["input.xml", "bem1.xml"]).status.success());
    let out = run(&["input.xml", "bem2.xml", "--context-model", "model.bem2"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        fs::read_to_string(root.join("bem1.xml")).unwrap(),
        fs::read_to_string(root.join("bem2.xml")).unwrap()
    );

    let before = fs::read_to_string(root.join("bem2.xml")).unwrap();
    assert!(
        !run(&["input.xml", "bem2.xml", "--context-model", "model.bem2"])
            .status
            .success()
    );
    assert_eq!(fs::read_to_string(root.join("bem2.xml")).unwrap(), before);

    fs::write(
        root.join("weights"),
        "BEM-1-semitone-v2 2 2 16 3 5 12 6 2 10\n",
    )
    .unwrap();
    for args in [
        vec![
            "input.xml",
            "bad-classic.xml",
            "--context-model",
            "model.bem2",
            "--classic",
        ],
        vec![
            "input.xml",
            "bad-weights.xml",
            "--context-model",
            "model.bem2",
            "--weights",
            "weights",
        ],
        vec![
            "input.xml",
            "bad-auto.xml",
            "--context-model",
            "model.bem2",
            "--auto-hands",
        ],
        vec![
            "dummy.mid",
            "bad-midi.json",
            "--left",
            "--context-model",
            "model.bem2",
        ],
    ] {
        let out = run(&args);
        assert!(!out.status.success(), "unexpected success: {args:?}");
        assert!(!root.join(args[1]).exists(), "created output: {args:?}");
    }
    fs::write(
        root.join("bad.bem2"),
        model.replace("context-v1", "context-v2"),
    )
    .unwrap();
    fs::write(root.join("large.bem2"), " ".repeat(4097)).unwrap();
    for args in [
        vec!["input.xml", "bad1.xml", "--context-model", "bad.bem2"],
        vec!["input.xml", "bad2.xml", "--context-model", "large.bem2"],
        vec!["input.xml", "bad3.xml", "--context-model", "missing.bem2"],
    ] {
        let out = run(&args);
        assert!(!out.status.success(), "unexpected success: {args:?}");
        assert!(!root.join(args[1]).exists(), "created output: {args:?}");
    }
    let wide = r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>1</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    fs::write(root.join("wide.xml"), wide).unwrap();
    let out = run(&["wide.xml", "wide-out.xml", "--context-model", "model.bem2"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("tick=0") && err.contains("pitches"), "{err}");
    assert!(!root.join("wide-out.xml").exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn context_model_cli_context_selection_and_paths() {
    let root = std::env::temp_dir().join(format!(
        "apf-context-paths-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap()
    };
    let fingerings = |name: &str| -> String {
        let text = fs::read_to_string(root.join(name)).unwrap();
        text.split("<fingering>")
            .skip(1)
            .map(|part| part.split('<').next().unwrap())
            .collect()
    };
    // single_normal has zero weights; single_short penalizes a changed pitch on
    // the same finger. Two notes at 150 ms must use single_short, not normal.
    let model = concat!(
        "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150\n",
        "span displacement non_thumb_crossing thumb_pass short_black rapid_repetition three_note speed_excess same_finger_pitch\n",
        "single_normal 0 0 0 0 0 0 0 0 0\n",
        "chord_normal 0 0 0 0 0 0 0 0 0\n",
        "single_short 0 0 0 0 0 0 0 0 100\n",
        "chord_short 0 0 0 0 0 0 0 0 0\n"
    );
    fs::write(root.join("timed.bem2"), model).unwrap();
    let two_notes = |divisions: &str, tempo: Option<&str>| {
        let direction = tempo
            .map(|t| format!("<direction><sound tempo=\"{t}\"/></direction>"))
            .unwrap_or_default();
        format!(
            r#"<score-partwise><part><measure><attributes><divisions>{divisions}</divisions></attributes>{direction}<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration></note><note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration></note></measure></part></score-partwise>"#
        )
    };
    fs::write(root.join("boundary150.xml"), two_notes("1", Some("400"))).unwrap();
    fs::write(root.join("boundary151.xml"), two_notes("1", Some("397"))).unwrap();
    fs::write(root.join("bpm.xml"), two_notes("4", None)).unwrap();

    let out = run(&[
        "boundary150.xml",
        "boundary150-out.xml",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fingerings("boundary150-out.xml"), "12");
    let out = run(&[
        "boundary151.xml",
        "boundary151-out.xml",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fingerings("boundary151-out.xml"), "11");
    // Default 120 BPM at divisions 4 is 125 ms (short); --bpm 100 is exactly 150 ms.
    for (name, extra, expected) in [
        ("bpm-default.xml", &[][..], "12"),
        ("bpm-100.xml", &["--bpm", "100"][..], "12"),
        ("bpm-50.xml", &["--bpm", "50"][..], "11"),
    ] {
        let mut args = vec!["bpm.xml", name, "--context-model", "timed.bem2"];
        args.extend_from_slice(extra);
        let out = run(&args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(fingerings(name), expected);
    }

    // MXL input/output roundtrip, two-parts, split-midi and --left paths.
    fs::write(
        root.join("scale.xml"),
        include_str!("../examples/scale.musicxml"),
    )
    .unwrap();
    assert!(run(&[
        "scale.xml",
        "scale-ctx.xml",
        "--context-model",
        "timed.bem2"
    ])
    .status
    .success());
    assert!(run(&[
        "scale.xml",
        "scale-ctx.mxl",
        "--context-model",
        "timed.bem2"
    ])
    .status
    .success());
    let out = run(&[
        "scale-ctx.mxl",
        "scale-round.xml",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        fs::read_to_string(root.join("scale-ctx.xml")).unwrap(),
        fs::read_to_string(root.join("scale-round.xml")).unwrap()
    );
    let out = run(&[
        "scale.xml",
        "split.xml",
        "--split-midi",
        "60",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fingerings("split.xml").len(), 11);
    let out = run(&[
        "bpm.xml",
        "left.xml",
        "--left",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fingerings("left.xml").len(), 2);
    let two_parts = r#"<score-partwise><part id="R"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note></measure></part><part id="L"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>2</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    fs::write(root.join("two-parts.xml"), two_parts).unwrap();
    let out = run(&[
        "two-parts.xml",
        "two-parts-out.xml",
        "--two-parts",
        "--context-model",
        "timed.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fingerings("two-parts-out.xml").len(), 2);
    fs::remove_dir_all(root).unwrap();
}
