//! Ties held by different voices on one key, and ties the score never ends.
use std::{fs, path::PathBuf, process::Command};

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-ties-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn note(step: &str, octave: i32, duration: i32, voice: i32, tie: &str, chord: bool) -> String {
    let chord = if chord { "<chord/>" } else { "" };
    let tie = tie
        .split_whitespace()
        .map(|t| format!(r#"<tie type="{t}"/>"#))
        .collect::<String>();
    format!("<note>{chord}<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{duration}</duration>{tie}<voice>{voice}</voice><staff>1</staff></note>")
}

fn score(measures: &[String]) -> String {
    let body: String = measures
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let attributes = if i == 0 {
                "<attributes><divisions>1</divisions></attributes>"
            } else {
                ""
            };
            format!(r#"<measure number="{}">{attributes}{m}</measure>"#, i + 1)
        })
        .collect();
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">{body}</part></score-partwise>"#
    )
}

fn bcno(input: &std::path::Path, output: &std::path::Path, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(input)
        .arg(output)
        .args(extra)
        .output()
        .unwrap()
}

/// Runs both outputs; returns (stdout of the MusicXML run, stderr of both, JSON).
fn run(xml: &str) -> (String, [String; 2], String) {
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, xml).unwrap();
    let fixed = bcno(&input, &root.join("out.musicxml"), &[]);
    let auto = bcno(&input, &root.join("out.json"), &["--auto-hands"]);
    for r in [&fixed, &auto] {
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    }
    let json = fs::read_to_string(root.join("out.json")).unwrap();
    fs::remove_dir_all(&root).unwrap();
    (
        String::from_utf8_lossy(&fixed.stdout).into(),
        [&fixed, &auto].map(|r| String::from_utf8_lossy(&r.stderr).into_owned()),
        json,
    )
}

/// (onset, physical end) of every row of `pitch`, in time order.
fn onsets(json: &str, pitch: i32) -> Vec<(i32, i32)> {
    let mut rows: Vec<_> = json
        .split(&format!(r#""pitch":{pitch},"onset_tick":"#))
        .skip(1)
        .map(|row| {
            let on = row[..row.find(',').unwrap()].parse().unwrap();
            let end = row.split(r#""physical_end_tick":"#).nth(1).unwrap();
            (on, end[..end.find(',').unwrap()].parse().unwrap())
        })
        .collect();
    rows.sort_unstable();
    rows
}

#[test]
fn two_voices_hold_ties_on_one_key_at_different_times() {
    // Voice 1: C4, then E4 tied over the bar. Voice 2, written after it:
    // E4 tied from beat 1 to beat 2. In file order voice 1's tie opens first.
    let first = note("C", 4, 2, 1, "", false)
        + &note("E", 4, 2, 1, "start", false)
        + "<backup><duration>4</duration></backup>"
        + &note("E", 4, 1, 2, "start", false)
        + &note("E", 4, 1, 2, "stop", false)
        + &note("G", 3, 2, 2, "", false);
    let second = note("E", 4, 1, 1, "stop", false) + &note("C", 4, 3, 1, "", false);
    let (stdout, stderr, json) = run(&score(&[first, second]));
    assert!(stdout.contains("指番号を5個追加しました"), "{stdout}");
    assert!(stderr.iter().all(String::is_empty), "{stderr:?}");
    // E4 from beat 1 to 3, and from beat 3 into the next bar.
    assert_eq!(onsets(&json, 64), [(0, 2), (2, 5)], "{json}");
    assert!(!json.contains("unended_ties"), "{json}");
}

#[test]
fn a_tie_with_no_end_is_read_as_untied() {
    // E4 starts a tie but the next E4 has no tie stop; then a proper tie.
    let first = note("E", 4, 1, 1, "start", false)
        + &note("E", 4, 1, 1, "", false)
        + &note("E", 4, 1, 1, "start", false)
        + &note("E", 4, 1, 1, "stop", false);
    let (stdout, stderr, json) = run(&score(&[note("C", 4, 4, 1, "", false), first]));
    assert!(stdout.contains("指番号を4個追加しました"), "{stdout}");
    let notice = "注意: 終わりのないタイが1個あったので、その音はタイなしで読みました（小節 2）";
    assert!(stderr.iter().all(|e| e.contains(notice)), "{stderr:?}");
    assert!(json.contains(r#""unended_ties":1"#), "{json}");
    assert_eq!(onsets(&json, 64), [(4, 5), (5, 6), (6, 8)], "{json}");
}

#[test]
fn a_tie_still_open_at_the_end_is_read_as_untied() {
    let last = note("E", 4, 2, 1, "", false) + &note("G", 4, 2, 1, "start", false);
    let (_, stderr, json) = run(&score(&[last]));
    let notice = "注意: 終わりのないタイが1個あったので、その音はタイなしで読みました（小節 1）";
    assert!(stderr.iter().all(|e| e.contains(notice)), "{stderr:?}");
    assert!(json.contains(r#""unended_ties":1"#), "{json}");
    assert_eq!(onsets(&json, 67), [(2, 4)], "{json}");
}

#[test]
fn a_second_tie_over_a_sounding_note_is_still_an_error() {
    // Voice 1 ties a long E4, then starts another tie on E4 while it sounds.
    let m = note("E", 4, 4, 1, "start", false)
        + "<backup><duration>2</duration></backup>"
        + &note("E", 4, 2, 1, "start", false);
    let second = note("E", 4, 4, 1, "stop", false);
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, score(&[m, second])).unwrap();
    let r = bcno(&input, &root.join("out.json"), &["--auto-hands"]);
    assert!(!r.status.success());
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("タイが重複しています"),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::remove_dir_all(&root).unwrap();
}
