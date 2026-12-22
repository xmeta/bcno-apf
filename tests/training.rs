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
