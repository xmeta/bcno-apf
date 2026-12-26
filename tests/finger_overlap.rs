//! `--auto-hands` reports left and right notes whose keys are in order but whose
//! hands overlap by finger, in the JSON and as a notice with the measure (#313).
use std::{fs, path::PathBuf, process::Command};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-overlap-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// A note of `staff` with a written finger and hand; a rest when `step` is empty.
fn note(step: &str, alter: i8, octave: u8, duration: u8, staff: u8, finger: u8) -> String {
    let voice = format!("<voice>{staff}</voice><staff>{staff}</staff>");
    if step.is_empty() {
        return format!("<note><rest/><duration>{duration}</duration>{voice}</note>");
    }
    let hand = if staff == 1 { "right" } else { "left" };
    format!(
        "<note><pitch><step>{step}</step><alter>{alter}</alter><octave>{octave}</octave></pitch><duration>{duration}</duration>{voice}<notations><technical><fingering>{finger}</fingering><other-technical>bcno-apf:hand-pin={hand}</other-technical></technical></notations></note>"
    )
}

/// Bar 1 keeps the hands apart. In bar 2, D5 (right 4) and G#4 (left 3) are held
/// while A4 (right 2) and C#5 (left 2) start together on the second beat: A4 sits a
/// semitone above G#4 and C#5 a semitone below D5, two pairs that overlap by finger
/// and begin at the same tick.
fn score() -> String {
    let back = "<backup><duration>4</duration></backup>";
    let one = [
        note("C", 0, 5, 4, 1, 1),
        back.into(),
        note("C", 0, 3, 4, 2, 1),
    ]
    .concat();
    let two = [
        note("D", 0, 5, 4, 1, 4),
        back.into(),
        note("", 0, 0, 2, 1, 0),
        note("A", 0, 4, 2, 1, 2),
        back.into(),
        note("G", 1, 4, 4, 2, 3),
        back.into(),
        note("", 0, 0, 2, 2, 0),
        note("C", 1, 5, 2, 2, 2),
    ]
    .concat();
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>2</divisions><staves>2</staves></attributes>{one}</measure><measure number="2">{two}</measure></part></score-partwise>"#
    )
}

#[test]
fn overlapping_hands_are_counted_with_their_measure() {
    let root = temp_root("score");
    let input = root.join("in.musicxml");
    let output = root.join("out.json");
    fs::write(&input, score()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(&output)
        .arg("--auto-hands")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stderr}");
    let json = fs::read_to_string(&output).unwrap();
    // Bar 2 starts at tick 4; both pairs begin on its second beat, tick 6.
    assert!(
        json.contains(r#""finger_overlap_pairs":2,"finger_overlap_ticks":[6]"#),
        "{json}"
    );
    assert!(
        stderr.contains(
            "注意: 鍵の上下は正しいが、指で見ると左右の手が重なる組が2組あります：小節 2（JSON の finger_overlap_pairs）"
        ),
        "{stderr}"
    );
    fs::remove_dir_all(root).unwrap();
}
