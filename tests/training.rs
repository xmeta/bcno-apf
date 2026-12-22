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
