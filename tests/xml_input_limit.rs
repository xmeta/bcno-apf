use std::{fs, process::Command};

#[test]
fn oversized_plain_score_rejected_before_output() {
    let dir = std::env::temp_dir().join(format!("bcno-xml-input-cli-{}",
                                              std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("too-large.musicxml");
    let output = dir.join("output.musicxml");
    // Sparse non-musical invalid XML bytes: only the size boundary matters.
    let limit = 64 * 1024 * 1024;
    fs::File::create_new(&input).unwrap().set_len(limit + 1).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .args([&input, &output])
        .output()
        .unwrap();
    let output_exists = output.exists();
    let input_len = fs::metadata(&input).unwrap().len();
    fs::remove_dir_all(&dir).unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(!output_exists);
    assert_eq!(input_len, limit + 1);
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("MusicXML input exceeds size limit"));
}
