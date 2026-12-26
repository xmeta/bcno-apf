//! Cue notes take time but are not played, so they get no fingering.
use std::{fs, path::PathBuf, process::Command};

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-cue-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// An invisible cue chord (C4 A4, A4 tied) on staff 2 at the same time as a
/// played A4 that starts its own tie, then A4 and E4 to end both ties.
/// Read as played notes, the two ties on A4 would collide.
const SCORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="5"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note><backup><duration>2</duration></backup><note print-object="no"><cue/><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>3</voice><staff>2</staff></note><note print-object="no"><cue/><chord/><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>3</voice><staff>2</staff><notations><tied type="start"/></notations></note><backup><duration>1</duration></backup><note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><tie type="start"/><voice>4</voice><staff>2</staff><notations><tied type="start"/></notations></note><note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><tie type="stop"/><voice>4</voice><staff>2</staff><notations><tied type="stop"/></notations></note></measure></part></score-partwise>"#;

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

fn cue_notes(written: &str) -> Vec<&str> {
    written
        .match_indices("<cue/>")
        .map(|(at, _)| {
            let rest = &written[at..];
            &rest[..rest.find("</note>").unwrap()]
        })
        .collect()
}

#[test]
fn cue_notes_are_not_played_or_fingered() {
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, SCORE).unwrap();

    // Fixed hands: E5 and one tied A4 are fingered; neither cue note is.
    let xml = root.join("out.musicxml");
    let result = bcno(&[&input, &xml], &[]);
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("指番号を2個追加しました"), "{stdout}");
    let written = fs::read_to_string(&xml).unwrap();
    let cues = cue_notes(&written);
    assert_eq!(cues.len(), 2);
    assert!(cues.iter().all(|n| !n.contains("<fingering>")), "{written}");

    // --auto-hands: two attacks, no notice about skipped notes.
    let json = root.join("out.json");
    let result = bcno(&[&input, &json], &["--auto-hands"]);
    assert!(String::from_utf8_lossy(&result.stderr).is_empty());
    let text = fs::read_to_string(&json).unwrap();
    assert_eq!(text.matches(r#""pitch":"#).count(), 2, "{text}");
    assert!(
        text.contains(r#""pitch":69"#) && text.contains(r#""pitch":76"#),
        "{text}"
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_cue_note_keeps_the_time_it_takes() {
    // A cue C4 fills beat 1 of staff 2; the played G3 after it starts on beat 2.
    let root = temp_root();
    let score = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note><backup><duration>2</duration></backup><note><cue/><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note><note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note></measure></part></score-partwise>"#;
    let input = root.join("in.musicxml");
    fs::write(&input, score).unwrap();
    let json = root.join("out.json");
    bcno(&[&input, &json], &["--auto-hands"]);
    let text = fs::read_to_string(&json).unwrap();
    assert_eq!(text.matches(r#""pitch":"#).count(), 2, "{text}");
    assert!(text.contains(r#""pitch":76,"onset_tick":0,"#), "{text}");
    assert!(text.contains(r#""pitch":55,"onset_tick":1,"#), "{text}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_chord_may_mix_cue_and_played_notes() {
    // Beat 1: a cue C4 with a played E4 in its chord; beat 2: a played G4
    // with a cue B4 in its chord. Only E4 and G4 are played, each on its beat.
    let score = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes><note><cue/><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note><note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note><note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note><note><cue/><chord/><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note></measure></part></score-partwise>"#;
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, score).unwrap();
    let json = root.join("out.json");
    bcno(&[&input, &json], &["--auto-hands"]);
    let text = fs::read_to_string(&json).unwrap();
    assert_eq!(text.matches(r#""pitch":"#).count(), 2, "{text}");
    assert!(text.contains(r#""pitch":64,"onset_tick":0,"#), "{text}");
    assert!(text.contains(r#""pitch":67,"onset_tick":1,"#), "{text}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_hand_pin_on_a_cue_note_is_an_error() {
    let score = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes><note><cue/><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><notations><technical><other-technical>bcno-apf:hand-pin=left</other-technical></technical></notations></note><note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note></measure></part></score-partwise>"#;
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, score).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(root.join("out.json"))
        .arg("--auto-hands")
        .output()
        .unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(error.contains("キュー音符"), "{error}");
}
