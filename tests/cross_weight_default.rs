//! `--auto-hands` uses a cross weight of 20 unless `--cross-weight` is given.
use std::{fs, path::PathBuf, process::Command};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-cross-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// Two staves: G4 and B4 above, G3 below.
const SCORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note><note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note><backup><duration>2</duration></backup><note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note></measure></part></score-partwise>"#;

/// Type 0, PPQN 480: G3 held while G4 and B4 follow each other.
const MIDI: &[u8] = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0\
MTrk\x00\x00\x00\x1e\x00\x90\x37\x40\x00\x90\x43\x40\x83\x60\x80\x43\x00\x00\x90\x47\x40\x83\x60\x80\x47\x00\x00\x80\x37\x00\x00\xff\x2f\x00";

fn cross_weight(input: &str, contents: &[u8], extra: &[&str]) -> String {
    let root = temp_root(input);
    let file = root.join(input);
    fs::write(&file, contents).unwrap();
    let output = root.join("out.json");
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&file)
        .arg(&output)
        .arg("--auto-hands")
        .args(extra)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let json = fs::read_to_string(&output).unwrap();
    fs::remove_dir_all(&root).unwrap();
    let field = json
        .split(r#""cross_weight":"#)
        .nth(1)
        .expect("cross_weight field");
    field[..field.find(',').unwrap()].to_string()
}

#[test]
fn musicxml_defaults_to_twenty() {
    assert_eq!(cross_weight("score.musicxml", SCORE.as_bytes(), &[]), "20");
    let explicit = ["--cross-weight", "0"];
    assert_eq!(
        cross_weight("score.musicxml", SCORE.as_bytes(), &explicit),
        "0"
    );
}

#[test]
fn midi_defaults_to_twenty() {
    assert_eq!(cross_weight("score.mid", MIDI, &[]), "20");
    let explicit = ["--cross-weight", "7"];
    assert_eq!(cross_weight("score.mid", MIDI, &explicit), "7");
}
