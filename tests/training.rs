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
    let args = ["wide.xml", "wide-out.xml", "--context-model", "model.bem2"];
    let out = run(&[&args[..], &["--strict"]].concat());
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("tick=0") && err.contains("pitches"), "{err}");
    assert!(!root.join("wide-out.xml").exists());
    // Without --strict the span limit becomes a reported penalty.
    let out = run(&args);
    assert!(out.status.success());
    assert!(!out.stderr.is_empty());
    assert!(root.join("wide-out.xml").exists());
    // The score and its report are created together or not at all.
    let model = ["--context-model", "model.bem2", "--relaxation-report"];
    let with_report = |out: &str, report: &str| {
        let result = run(&[&["wide.xml", out], &model[..], &[report]].concat());
        result.status.success()
    };
    let read = |name: &str| fs::read(root.join(name)).ok();
    let kept = read("wide-out.xml");
    assert!(!with_report("wide-out.xml", "orphan.json"));
    assert_eq!(
        (read("orphan.json"), read("wide-out.xml")),
        (None, kept.clone())
    );
    for alias in ["same.xml", "./same.xml"] {
        assert!(!with_report("same.xml", alias));
        assert_eq!(read("same.xml"), None);
    }
    assert!(with_report("a.xml", "a.json"));
    assert_eq!(read("a.xml"), kept);
    let report = read("a.json");
    assert!(!with_report("b.xml", "a.json"));
    assert_eq!((read("b.xml"), read("a.json")), (None, report));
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

#[test]
fn context_training_cli_contract() {
    let root = std::env::temp_dir().join(format!(
        "apf-context-train-{}-{}",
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
    let xml_score = |fingers: &[Option<&str>], tempo: Option<&str>| -> String {
        let mut body = String::from("<attributes><divisions>4</divisions></attributes>");
        if let Some(tempo) = tempo {
            body.push_str(&format!(
                "<direction><sound tempo=\"{tempo}\"/></direction>"
            ));
        }
        for (i, step) in ["C", "D", "E"].iter().enumerate() {
            let fingering = fingers
                .get(i)
                .copied()
                .flatten()
                .map(|f| {
                    format!(
                        "<notations><technical><fingering>{f}</fingering></technical></notations>"
                    )
                })
                .unwrap_or_default();
            body.push_str(&format!(
                "<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>1</duration>{fingering}</note>"
            ));
        }
        format!("<score-partwise><part><measure>{body}</measure></part></score-partwise>")
    };
    fs::write(
        root.join("partial.xml"),
        xml_score(&[Some("1"), None, None], None),
    )
    .unwrap();
    fs::write(
        root.join("complete.xml"),
        xml_score(&[Some("1"), Some("2"), Some("3")], None),
    )
    .unwrap();
    fs::write(
        root.join("complete2.xml"),
        xml_score(&[Some("2"), Some("3"), Some("4")], None),
    )
    .unwrap();
    fs::write(
        root.join("fast.xml"),
        xml_score(&[Some("1"), Some("2"), Some("3")], Some("60")),
    )
    .unwrap();
    fs::write(root.join("free.xml"), xml_score(&[None, None, None], None)).unwrap();
    fs::write(
        root.join("score2.xml"),
        r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><notations><technical><fingering>1</fingering></technical></notations></note></measure></part></score-partwise>"#,
    )
    .unwrap();
    let diag = |out: &std::process::Output| -> String {
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        err.lines()
            .find(|line| line.starts_with("CONTEXT "))
            .unwrap_or_else(|| panic!("missing CONTEXT diagnostic: {err}"))
            .to_string()
    };

    let out = run(&["train-context", "partial.bem2", "partial.xml"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = diag(&out);
    assert!(line.ends_with('}'));
    for field in [
        "\"model_version\":\"BEM-2-context-v1\"",
        "\"binary\":\"bcno-apf\"",
        "\"initial_objective\":",
        "\"final_objective\":",
        "\"quantized_objective\":",
        "\"updates\":",
        "\"stop\":\"",
        "\"projected_residual\":",
        "\"resources\":{\"transitions\":",
        "\"quantized_resources\":{\"transitions\":",
        "\"data_id\":\"fnv1a64:",
        "\"scores\":1",
        "\"weights\":[[",
    ] {
        assert!(line.contains(field), "missing {field}: {line}");
    }
    assert!(line.contains(&format!(
        "\"binary_version\":\"{}\"",
        env!("CARGO_PKG_VERSION")
    )));
    assert!(line.contains(&format!(
        "\"binary_commit\":\"{}\"",
        env!("BCNO_GIT_COMMIT")
    )));
    let model = fs::read_to_string(root.join("partial.bem2")).unwrap();
    assert!(model.starts_with("BEM-2-context-v1 "), "{model}");
    let single_data_id = line
        .split("\"data_id\":\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string();

    let out = run(&[
        "partial.xml",
        "inferred.xml",
        "--context-model",
        "partial.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        fs::read_to_string(root.join("inferred.xml"))
            .unwrap()
            .matches("<fingering>")
            .count(),
        3
    );
    assert!(!run(&["train-context", "partial.bem2", "partial.xml"])
        .status
        .success());
    assert_eq!(
        fs::read_to_string(root.join("partial.bem2")).unwrap(),
        model
    );

    for args in [
        vec![
            "train-context",
            "bad-partial.bem2",
            "partial.xml",
            "complete.xml",
        ],
        vec![
            "train-context",
            "bad-tempo.bem2",
            "complete.xml",
            "fast.xml",
        ],
        vec!["train-context", "bad-free.bem2", "free.xml"],
        vec![
            "train-context",
            "bad-dup-partial.bem2",
            "partial.xml",
            "partial.xml",
        ],
        vec!["train-context", "bad-missing.bem2", "missing.xml"],
        vec!["train-context", "bad-group.bem2", "--next", "partial.xml"],
    ] {
        let out = run(&args);
        assert!(!out.status.success(), "unexpected success: {args:?}");
        assert!(!root.join(args[1]).exists(), "created output: {args:?}");
    }

    let out = run(&[
        "train-context",
        "multi.bem2",
        "complete.xml",
        "complete2.xml",
        "complete2.xml",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let multi_line = diag(&out);
    assert!(multi_line.contains("\"scores\":1"));
    assert_ne!(multi_line, line);
    assert!(run(&[
        "train-context",
        "multi-reversed.bem2",
        "complete2.xml",
        "complete.xml",
    ])
    .status
    .success());
    assert_eq!(
        fs::read(root.join("multi.bem2")).unwrap(),
        fs::read(root.join("multi-reversed.bem2")).unwrap()
    );
    let single_out = run(&["train-context", "single-complete.bem2", "complete.xml"]);
    assert!(
        single_out.status.success(),
        "{}",
        String::from_utf8_lossy(&single_out.stderr)
    );
    let dedup_out = run(&[
        "train-context",
        "multi-dedup.bem2",
        "complete.xml",
        "complete.xml",
    ]);
    assert!(
        dedup_out.status.success(),
        "{}",
        String::from_utf8_lossy(&dedup_out.stderr)
    );
    let data_id = |line: &str| -> String {
        line.split("\"data_id\":\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(data_id(&diag(&dedup_out)), data_id(&diag(&single_out)));
    assert_eq!(
        fs::read(root.join("multi-dedup.bem2")).unwrap(),
        fs::read(root.join("single-complete.bem2")).unwrap()
    );

    let out = run(&[
        "train-context",
        "two.bem2",
        "partial.xml",
        "--next",
        "score2.xml",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::write(root.join("scores.txt"), "partial.xml\nscore2.xml\n").unwrap();
    let listed = run(&["train-context", "listed.bem2", "--score-list", "scores.txt"]);
    assert!(
        listed.status.success(),
        "{}",
        String::from_utf8_lossy(&listed.stderr)
    );
    assert_eq!(
        fs::read(root.join("listed.bem2")).unwrap(),
        fs::read(root.join("two.bem2")).unwrap()
    );
    assert_eq!(data_id(&diag(&listed)), data_id(&diag(&out)));
    fs::write(root.join("empty.txt"), "").unwrap();
    assert!(
        !run(&["train-context", "empty.bem2", "--score-list", "empty.txt"])
            .status
            .success()
    );
    let check = run(&["check-context", "partial.xml"]);
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&check.stdout).trim(),
        "CONTEXT_CHECK feasible"
    );
    assert!(!run(&["check-context", "missing.xml"]).status.success());
    for hand in 1..=2 {
        for (octave, stage) in [(4, "reference 1"), (6, "free")] {
            let xml = format!(
                r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><staff>{hand}</staff><notations><technical><fingering>1</fingering></technical></notations></note><note><chord/><pitch><step>E</step><octave>{octave}</octave></pitch><duration>1</duration><staff>{hand}</staff><notations><technical><fingering>1</fingering></technical></notations></note></measure></part></score-partwise>"#
            );
            fs::write(root.join("bad-check.xml"), xml).unwrap();
            let result = run(&["check-context", "bad-check.xml"]);
            assert!(!result.status.success());
            assert!(
                String::from_utf8_lossy(&result.stderr)
                    .contains(&format!("{stage} hand {hand}: no feasible training path")),
                "{:?}",
                result
            );
        }
    }
    for hand in 1..=2 {
        for (step, octave) in [("C", 8), ("A", 0)] {
            let xml = format!(
                r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>1</duration><staff>{hand}</staff><notations><technical><fingering>1</fingering></technical></notations></note></measure></part></score-partwise>"#
            );
            fs::write(root.join("endpoint.xml"), xml).unwrap();
            let result = run(&["check-context", "endpoint.xml"]);
            assert!(result.status.success(), "{:?}", result);
        }
    }
    let two_line = diag(&out);
    assert!(two_line.contains("\"scores\":2"));
    let two_data_id = two_line
        .split("\"data_id\":\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert_ne!(two_data_id, single_data_id);
    let out = run(&[
        "partial.xml",
        "two-inferred.xml",
        "--context-model",
        "two.bem2",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn release_context_cli_contract() {
    let root = std::env::temp_dir().join(format!(
        "apf-release-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let xml = |octave: u8| {
        format!(
            r#"<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>4</divisions><staves>2</staves></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff><notations><technical><fingering>1</fingering></technical></notations></note>
<note><chord/><pitch><step>E</step><octave>{octave}</octave></pitch><duration>4</duration><staff>1</staff><notations><technical><fingering>1</fingering></technical></notations></note>
<backup><duration>4</duration></backup>
<note><pitch><step>A</step><octave>0</octave></pitch><duration>4</duration><staff>2</staff><notations><technical><fingering>5</fingering></technical></notations></note>
</measure></part></score-partwise>"#
        )
    };
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap()
    };
    let input = xml(4);
    fs::write(root.join("ref.xml"), &input).unwrap();
    let out = run(&["release-context", "ref.xml"]);
    assert!(out.status.success(), "{:?}", out);
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        r#"CONTEXT_RELEASE {"version":1,"hands":[{"hand":1,"notes":2,"labelled":2,"released":1,"indices":[1]},{"hand":2,"notes":1,"labelled":1,"released":0,"indices":[]}]}"#
    );
    assert_eq!(fs::read_to_string(root.join("ref.xml")).unwrap(), input);
    assert!(run(&["export-partial-context", "ref.xml", "partial.xml"])
        .status
        .success());
    let partial = fs::read_to_string(root.join("partial.xml")).unwrap();
    assert_eq!(partial.matches("<fingering>").count(), 2);
    assert!(run(&["check-context", "partial.xml"]).status.success());
    assert!(!run(&["export-partial-context", "ref.xml", "partial.xml"])
        .status
        .success());
    assert_eq!(
        fs::read_to_string(root.join("partial.xml")).unwrap(),
        partial
    );
    assert_eq!(fs::read_to_string(root.join("ref.xml")).unwrap(), input);
    let mark = "<fingering>1</fingering>";
    let second = input.match_indices(mark).nth(1).unwrap().0;
    let mut expected = input.clone();
    expected.replace_range(second..second + mark.len(), "");
    assert_eq!(partial, expected);
    // Left-hand normalized pitch order reverses the physical chord order.
    let left = input
        .replace("<staff>1</staff>", "<staff>2</staff>")
        .replace(
            "<step>A</step><octave>0</octave>",
            "<step>A</step><octave>5</octave>",
        )
        .replace(
            "<staff>2</staff><notations><technical><fingering>5",
            "<staff>1</staff><notations><technical><fingering>5",
        )
        .replace(
            "<fingering>1</fingering>",
            "<fingering>1</fingering><up-bow/>",
        );
    fs::write(root.join("left.xml"), &left).unwrap();
    assert!(run(&["export-partial-context", "left.xml", "left-out.xml"])
        .status
        .success());
    assert_eq!(
        fs::read_to_string(root.join("left-out.xml")).unwrap(),
        left.replacen(mark, "", 1)
    );
    let zero = input.replacen(mark, "<fingering>2</fingering>", 1);
    let zero = zero.replacen("<fingering>2</fingering>", "<fingering>1</fingering>", 1);
    let mut zero = zero;
    zero.replace_range(second..second + mark.len(), "<fingering>2</fingering>");
    fs::write(root.join("zero.xml"), &zero).unwrap();
    assert!(run(&["export-partial-context", "zero.xml", "zero-out.xml"])
        .status
        .success());
    assert_eq!(fs::read_to_string(root.join("zero-out.xml")).unwrap(), zero);
    let tied = input.replacen(
        "<duration>4</duration><staff>",
        "<duration>4</duration><tie type=\"start\"/><staff>",
        1,
    );
    fs::write(root.join("tie.xml"), &tied).unwrap();
    assert!(!run(&["export-partial-context", "tie.xml", "tie-out.xml"])
        .status
        .success());
    assert!(!root.join("tie-out.xml").exists());
    let out = run(&[
        "train-context",
        "budget.model",
        "--budget",
        "20000000",
        "zero.xml",
    ]);
    assert!(out.status.success(), "{:?}", out);
    assert!(String::from_utf8_lossy(&out.stderr).contains(r#""training_budget":20000000"#));
    assert!(run(&["train-context", "default.model", "zero.xml"])
        .status
        .success());
    assert_eq!(
        fs::read(root.join("budget.model")).unwrap(),
        fs::read(root.join("default.model")).unwrap()
    );
    for args in [
        &[
            "train-context",
            "bad-budget.model",
            "--budget",
            "0",
            "zero.xml",
        ][..],
        &[
            "train-context",
            "bad-budget.model",
            "--budget",
            "-1",
            "zero.xml",
        ],
        &[
            "train-context",
            "bad-budget.model",
            "--budget",
            "1",
            "zero.xml",
        ],
        &["train-context", "bad-budget.model", "--budget"],
        &[
            "train-context",
            "bad-budget.model",
            "--budget",
            "200",
            "--budget",
            "200",
            "zero.xml",
        ],
    ] {
        assert!(!run(args).status.success());
        assert!(!root.join("bad-budget.model").exists());
    }
    fs::write(root.join("list.txt"), "zero.xml\n").unwrap();
    let out = run(&[
        "train-context",
        "one.model",
        "--iterations",
        "1",
        "--budget",
        "20000000",
        "--score-list",
        "list.txt",
    ]);
    assert!(out.status.success(), "{:?}", out);
    let diagnostic = String::from_utf8_lossy(&out.stderr);
    assert!(diagnostic.contains(r#""iteration_limit":1"#));
    assert!(diagnostic.contains(r#""updates":1,"stop":"iteration_limit""#));
    for args in [
        &[
            "train-context",
            "bad-iterations.model",
            "--iterations",
            "0",
            "zero.xml",
        ][..],
        &[
            "train-context",
            "bad-iterations.model",
            "--iterations",
            "1.5",
            "zero.xml",
        ],
        &[
            "train-context",
            "bad-iterations.model",
            "--iterations",
            "999999999999999999999999999999",
            "zero.xml",
        ],
        &[
            "train-context",
            "bad-iterations.model",
            "--iterations",
            "1",
            "--iterations",
            "2",
            "zero.xml",
        ],
        &[
            "train-context",
            "bad-iterations.model",
            "zero.xml",
            "--iterations",
            "1",
        ],
    ] {
        assert!(!run(args).status.success());
        assert!(!root.join("bad-iterations.model").exists());
    }
    let impossible = xml(7);
    fs::write(root.join("bad.xml"), &impossible).unwrap();
    assert!(!run(&["export-partial-context", "bad.xml", "bad-out.xml"])
        .status
        .success());
    assert!(!root.join("bad-out.xml").exists());
    let out = run(&["release-context", "bad.xml"]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no feasible training path"));
    assert_eq!(
        fs::read_to_string(root.join("bad.xml")).unwrap(),
        impossible
    );
    for args in [
        &["release-context"][..],
        &["release-context", "missing.xml"],
        &["release-context", "ref.xml", "extra"],
    ] {
        let out = run(args);
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stdout).contains("CONTEXT_RELEASE"));
    }
    fs::remove_dir_all(root).unwrap();
}
