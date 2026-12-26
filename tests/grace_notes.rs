//! Grace notes are read, left without fingering and reported on every output.
use std::{fs, path::PathBuf, process::Command};

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-grace-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// A grace D4 before C4, then E4, in one staff.
const SCORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="7"><attributes><divisions>1</divisions></attributes><note><grace/><pitch><step>D</step><octave>4</octave></pitch><voice>1</voice></note><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note><note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note></measure></part></score-partwise>"#;

const NOTICE: &str = "注意: 装飾音1個には指番号を付けていません（小節 7）";

fn bcno(args: &[&std::path::Path], extra: &[&str]) -> std::process::Output {
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .args(args)
        .args(extra)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    result
}

#[test]
fn every_output_reports_the_grace_note() {
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, SCORE).unwrap();

    // Fixed hands, MusicXML out; then MXL out, which is read back as input.
    let xml = root.join("out.musicxml");
    let result = bcno(&[&input, &xml], &[]);
    assert!(String::from_utf8_lossy(&result.stderr).contains(NOTICE));
    assert!(String::from_utf8_lossy(&result.stdout).contains("指番号を2個追加しました"));
    let mxl = root.join("out.mxl");
    let result = bcno(&[&input, &mxl], &[]);
    assert!(String::from_utf8_lossy(&result.stderr).contains(NOTICE));
    let again = root.join("again.musicxml");
    let result = bcno(&[&mxl, &again], &["--auto-hands"]);
    assert!(String::from_utf8_lossy(&result.stderr).contains(NOTICE));

    // --auto-hands, JSON out.
    let json = root.join("out.json");
    let result = bcno(&[&input, &json], &["--auto-hands"]);
    assert!(String::from_utf8_lossy(&result.stderr).contains(NOTICE));
    let text = fs::read_to_string(&json).unwrap();
    assert!(text.contains(r#""grace_notes_skipped":1"#), "{text}");
    assert_eq!(text.matches(r#""pitch":"#).count(), 2, "{text}");

    // The grace keeps no fingering in the written score.
    let written = fs::read_to_string(&xml).unwrap();
    let grace = &written[written.find("<grace/>").unwrap()..];
    assert!(!grace[..grace.find("</note>").unwrap()].contains("<fingering>"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_score_without_grace_notes_has_no_notice() {
    let root = temp_root();
    let input = root.join("in.musicxml");
    let plain = SCORE.replace(
        r#"<note><grace/><pitch><step>D</step><octave>4</octave></pitch><voice>1</voice></note>"#,
        "",
    );
    fs::write(&input, plain).unwrap();
    for (name, extra) in [
        ("out.musicxml", &[][..]),
        ("out.json", &["--auto-hands"][..]),
    ] {
        let result = bcno(&[&input, &root.join(name)], extra);
        assert!(!String::from_utf8_lossy(&result.stderr).contains("装飾音"));
    }
    let json = fs::read_to_string(root.join("out.json")).unwrap();
    assert!(!json.contains("grace_notes_skipped"));
    fs::remove_dir_all(&root).unwrap();
}
