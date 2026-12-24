use std::{fs, process::Command};

#[test]
fn oversized_plain_xml_rejected_before_output() {
    let dir = std::env::temp_dir().join(format!("bcno-xml-limit-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("oversized.musicxml");
    let output = dir.join("out.json");
    fs::write(&input, "<score-partwise/>").unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&input)
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .args([input.as_os_str(), output.as_os_str()])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("MusicXML input exceeds 64 MiB"));
    assert!(!output.exists());
    fs::remove_dir_all(dir).unwrap();
}
