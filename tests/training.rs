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
    for name in [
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
