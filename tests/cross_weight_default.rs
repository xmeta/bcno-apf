//! `--auto-hands` uses a cross weight of 20 unless `--cross-weight` is given, and
//! the weight changes which hand plays what.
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

fn note(step: &str, octave: u8, duration: u8, staff: u8, extra: &str) -> String {
    format!(
        "<note>{}<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{duration}</duration><voice>{staff}</voice><staff>{staff}</staff>{}</note>",
        if extra == "chord" { "<chord/>" } else { "" },
        if extra.starts_with("pin=") {
            format!(
                "<notations><technical><other-technical>bcno-apf:hand-{extra}</other-technical></technical></notations>"
            )
        } else {
            String::new()
        }
    )
}

fn score(measures: &[String]) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">{}</part></score-partwise>"#,
        measures
            .iter()
            .enumerate()
            .map(|(i, m)| format!(
                r#"<measure number="{}">{}{m}</measure>"#,
                i + 1,
                if i == 0 {
                    "<attributes><divisions>2</divisions><staves>2</staves></attributes>"
                } else {
                    ""
                }
            ))
            .collect::<String>()
    )
}

/// Two bars where the swapped hands cost less than the written ones before the
/// crossing penalty: 38 against 40.
fn swapping() -> String {
    let up = |n: &[(&str, u8, u8)]| {
        n.iter()
            .map(|&(s, o, d)| note(s, o, d, 1, ""))
            .collect::<String>()
    };
    score(&[
        up(&[
            ("B", 4, 2),
            ("G", 5, 1),
            ("A", 4, 1),
            ("D", 5, 1),
            ("F", 5, 1),
        ]) + "<backup><duration>6</duration></backup>"
            + &note("E", 3, 4, 2, "")
            + &note("B", 3, 4, 2, "chord")
            + &note("C", 4, 4, 2, "chord")
            + &note("B", 3, 2, 2, ""),
        up(&[("F", 4, 2), ("F", 5, 2), ("C", 5, 2)])
            + "<backup><duration>6</duration></backup>"
            + &note("B", 3, 6, 2, ""),
    ])
}

/// The left hand's G4 above the right hand's C4, both held a whole bar.
fn crossing(pins: bool) -> String {
    let (right, left) = if pins {
        ("pin=right", "pin=left")
    } else {
        ("", "")
    };
    score(&[note("C", 4, 4, 1, right)
        + "<backup><duration>4</duration></backup>"
        + &note("G", 4, 4, 2, left)])
}

struct Run {
    json: String,
}

impl Run {
    fn number(&self, field: &str) -> i64 {
        let rest = self
            .json
            .split(&format!(r#""{field}":"#))
            .nth(1)
            .unwrap_or_else(|| panic!("no {field}"));
        rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
    }

    /// The hand of each note in output order, as `l` and `r`.
    fn hands(&self) -> String {
        self.json
            .split(r#""hand":""#)
            .skip(1)
            .map(|h| &h[..1])
            .collect()
    }
}

fn run(input: &str, contents: &[u8], extra: &[&str]) -> Run {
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
    Run { json }
}

#[test]
fn musicxml_defaults_to_twenty() {
    let score = SCORE.as_bytes();
    assert_eq!(run("score.musicxml", score, &[]).number("cross_weight"), 20);
    let zero = run("score.musicxml", score, &["--cross-weight", "0"]);
    assert_eq!(zero.number("cross_weight"), 0);
}

#[test]
fn midi_defaults_to_twenty() {
    assert_eq!(run("score.mid", MIDI, &[]).number("cross_weight"), 20);
    let seven = run("score.mid", MIDI, &["--cross-weight", "7"]);
    assert_eq!(seven.number("cross_weight"), 7);
}

#[test]
fn default_output_is_explicit_twenty() {
    let swapping = swapping();
    for (name, input) in [("score.musicxml", swapping.as_bytes()), ("score.mid", MIDI)] {
        let default = run(name, input, &[]);
        let twenty = run(name, input, &["--cross-weight", "20"]);
        assert_eq!(default.json, twenty.json, "{name}");
    }
}

#[test]
fn zero_swaps_the_hands_and_the_default_keeps_them() {
    let input = swapping();
    // In the score's order: each bar's upper staff, then its lower staff.
    let zero = run("score.musicxml", input.as_bytes(), &["--cross-weight", "0"]);
    assert_eq!(zero.hands(), "lllllrrrrrllr");
    assert_eq!(zero.number("inverted_key_pairs"), 13);
    assert_eq!(zero.number("cost"), zero.number("base_bem_cost"));
    assert_eq!(zero.number("base_bem_cost"), 38);

    let default = run("score.musicxml", input.as_bytes(), &[]);
    // Only the upper staff's F4 that opens bar 2 moves to the left hand.
    assert_eq!(default.hands(), "rrrrrlllllrrl");
    assert_eq!(default.number("inverted_key_pairs"), 0);
    assert_eq!(default.number("cost"), 40);
}

#[test]
fn pinned_crossing_is_kept_and_charged() {
    let input = crossing(true);
    for weight in ["0", "20", "1000"] {
        let pinned = run(
            "score.musicxml",
            input.as_bytes(),
            &["--cross-weight", weight],
        );
        assert_eq!(pinned.hands(), "rl", "weight {weight}");
        assert_eq!(pinned.number("inverted_key_pairs"), 1);
        let w: i64 = weight.parse().unwrap();
        assert_eq!(
            pinned.number("cost"),
            pinned.number("base_bem_cost") + w,
            "weight {weight}"
        );
    }
    assert_eq!(
        run("score.musicxml", input.as_bytes(), &[]).json,
        run(
            "score.musicxml",
            input.as_bytes(),
            &["--cross-weight", "20"]
        )
        .json
    );
}

#[test]
fn unpinned_written_crossing_is_undone_by_the_default() {
    let input = crossing(false);
    let zero = run("score.musicxml", input.as_bytes(), &["--cross-weight", "0"]);
    let default = run("score.musicxml", input.as_bytes(), &[]);
    assert_eq!(default.number("inverted_key_pairs"), 0);
    // The right hand takes both notes, which are a fifth apart.
    assert_eq!(default.hands(), "rr");
    // Without the penalty both assignments cost the same; the search keeps either.
    assert!(zero.number("inverted_key_pairs") <= 1);
}
