use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn rejects_invalid_opt_in_arguments_before_input_access() {
    let root = std::env::temp_dir().join(format!(
        "bcno-repair-args-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("absent.musicxml");
    let output = root.join("out.musicxml");
    let model = root.join("opaque.hands");
    // Pure artificial zero coefficients with scalar bias, not trained weights.
    let z = |n| vec!["0"; n].join(" ");
    let mut rows = vec!["BEM-1-hands-v1".to_string(), "1 1 1".to_string()];
    rows.extend([
        z(98 * 96),
        z(96),
        z(96 * 4),
        z(4),
        z(4),
        z(96 * 4),
        z(4),
        z(4),
        z(2),
        "-1".to_string(),
    ]);
    fs::write(&model, rows.join("\n")).unwrap();
    let path = model.to_str().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["--repair-learned-hands", "0"], "requires integer"),
        (&["--repair-learned-hands", "100000001"], "requires integer"),
        (
            &["--repair-learned-hands", "1", "--repair-learned-hands", "2"],
            "duplicate --repair-learned-hands",
        ),
        (
            &["--repair-learned-hands", "10", "--strict"],
            "requires --hand-model",
        ),
        (
            &["--repair-learned-hands", "10", "--hand-model", path],
            "requires --hand-model",
        ),
        (
            &[
                "--repair-learned-hands",
                "10",
                "--strict",
                "--hand-model",
                path,
                "--beam",
                "1",
            ],
            "without --beam",
        ),
    ];
    for &(flags, reason) in cases {
        let run = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .arg(&input)
            .arg(&output)
            .args(flags)
            .output()
            .unwrap();
        assert!(!run.status.success());
        assert!(
            String::from_utf8_lossy(&run.stderr).contains(reason),
            "{flags:?}"
        );
        assert!(!output.exists());
        assert!(!input.exists());
    }
    fs::remove_dir_all(root).unwrap();
}
