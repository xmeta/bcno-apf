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
    for name in [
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
