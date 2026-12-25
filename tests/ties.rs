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
    let expected = "小節 1 の E4: タイが重複しています（同じ声部のタイの音が鳴っている間に、もう一度タイを始めています）";
    assert!(
        String::from_utf8_lossy(&r.stderr).contains(expected),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::remove_dir_all(&root).unwrap();
}

fn fails(xml: &str, extra: &[&str]) -> String {
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, xml).unwrap();
    let r = bcno(&input, &root.join("out.json"), extra);
    fs::remove_dir_all(&root).unwrap();
    assert!(!r.status.success());
    String::from_utf8_lossy(&r.stderr).into_owned()
}

#[test]
fn a_new_attack_ends_a_tie_the_voice_never_ended() {
    // Voice 1 starts a tie on E4, strikes E4 again without a tie stop, and
    // only then writes a tie stop. The repeated attack ends the first tie, so
    // the later stop has no tie to end and is not joined to the first E4.
    let m = note("E", 4, 1, 1, "start", false)
        + &note("E", 4, 1, 1, "", false)
        + &note("E", 4, 1, 1, "stop", false)
        + &note("C", 4, 1, 1, "", false);
    let error = fails(&score(&[m]), &["--auto-hands"]);
    assert!(error.contains("タイの開始音がありません"), "{error}");
}

#[test]
fn a_tie_goes_on_in_another_voice_written_later() {
    // E4 is tied from voice 1 into voice 2 and on within voice 2; then voice 1
    // ties its own E4. In the file, voice 1 is written whole before voice 2.
    let first = note("E", 4, 1, 1, "start", false)
        + "<forward><duration>2</duration></forward>"
        + &note("E", 4, 1, 1, "start", false)
        + "<backup><duration>4</duration></backup>"
        + "<forward><duration>1</duration></forward>"
        + &note("E", 4, 1, 2, "stop start", false)
        + &note("E", 4, 1, 2, "stop", false)
        + "<forward><duration>1</duration></forward>";
    let second = note("E", 4, 1, 1, "stop", false) + &note("C", 4, 3, 1, "", false);
    let (_, stderr, json) = run(&score(&[first, second]));
    assert!(stderr.iter().all(String::is_empty), "{stderr:?}");
    // One press from beat 1 to 3 across both voices, and one from beat 4 on.
    assert_eq!(onsets(&json, 64), [(0, 3), (3, 5)], "{json}");
}

#[test]
fn an_unended_tie_does_not_take_another_voices_tie_stop() {
    // Voice 1 starts a tie on E4 and never ends it. Voice 2 then ties E4 from
    // beat 3 to beat 4: its stop ends its own tie, which ends right there.
    let m = note("E", 4, 1, 1, "start", false)
        + "<forward><duration>3</duration></forward>"
        + "<backup><duration>4</duration></backup>"
        + "<forward><duration>2</duration></forward>"
        + &note("E", 4, 1, 2, "start", false)
        + &note("E", 4, 1, 2, "stop", false);
    let (_, stderr, json) = run(&score(&[m]));
    let notice = "注意: 終わりのないタイが1個あったので、その音はタイなしで読みました（小節 1）";
    assert!(stderr.iter().all(|e| e.contains(notice)), "{stderr:?}");
    assert_eq!(onsets(&json, 64), [(0, 1), (2, 4)], "{json}");
}

#[test]
fn a_tie_stop_after_a_gap_or_inside_the_note_is_an_error() {
    // The stop comes a beat after the tied note ends, or while it still sounds.
    let gap = note("E", 4, 1, 1, "start", false)
        + "<forward><duration>1</duration></forward>"
        + &note("E", 4, 2, 1, "stop", false);
    let inside = note("E", 4, 2, 1, "start", false)
        + "<backup><duration>1</duration></backup>"
        + &note("E", 4, 3, 2, "stop", false);
    let why = [
        "前の音が終わってから、タイの終わりの音が始まります。1パートの楽譜なら、--auto-hands --repair-score で2つの音として読めます",
        "前の音が鳴っている間に、タイの終わりの音が始まります",
    ];
    for (m, why) in [gap, inside].into_iter().zip(why) {
        // Both hand modes stop with the place and the reason.
        for extra in [&[][..], &["--auto-hands"][..]] {
            let error = fails(&score(std::slice::from_ref(&m)), extra);
            let expected = format!("小節 1 の E4: タイの時刻または指番号が一致しません（{why}）");
            assert!(error.contains(&expected), "{error}");
        }
    }
}

#[test]
fn a_tie_with_two_printed_fingers_names_both() {
    let fingered = |step: &str, tie: &str, finger: i32| {
        note(step, 4, 2, 1, tie, false).replace(
            "<voice>",
            &format!("<notations><technical><fingering>{finger}</fingering></technical></notations><voice>"),
        )
    };
    let first = note("C", 4, 2, 1, "", false) + &fingered("E", "start", 2);
    let second = fingered("E", "stop", 3) + &note("C", 4, 2, 1, "", false);
    let error = fails(&score(&[first, second]), &["--auto-hands"]);
    let expected = "小節 2 の E4: タイの時刻または指番号が一致しません（タイでつながる音に、違う指番号 2 と 3 が書かれています）";
    assert!(error.contains(expected), "{error}");
}

#[test]
fn tie_errors_spell_accidentals_and_tell_repeated_measures_apart() {
    // A stop on C#4 with no start, in the second of two measures numbered 1.
    let sharp = note("C", 4, 2, 1, "stop", false)
        .replace("<step>C</step>", "<step>C</step><alter>1</alter>");
    let first = note("C", 4, 4, 1, "", false);
    let second = note("C", 4, 2, 1, "", false) + &sharp;
    let xml = score(&[first, second]).replace(r#"<measure number="2">"#, r#"<measure number="1">"#);
    let error = fails(&xml, &["--auto-hands"]);
    assert!(
        error.contains("小節 1（2番目の小節） の C#4: タイの開始音がありません"),
        "{error}"
    );
}

#[test]
fn a_tie_with_two_printed_fingers_stops_with_fixed_hands_too() {
    let fingered = |tie: &str, finger: i32| {
        note("E", 4, 2, 1, tie, false).replace(
            "<voice>",
            &format!("<notations><technical><fingering>{finger}</fingering></technical></notations><voice>"),
        )
    };
    let first = note("C", 4, 2, 1, "", false) + &fingered("start", 2);
    let second = fingered("stop", 3) + &note("C", 4, 2, 1, "", false);
    let error = fails(&score(&[first, second]), &[]);
    let expected = "小節 2 の E4: タイの時刻または指番号が一致しません（タイでつながる音に、違う指番号 2 と 3 が書かれています）";
    assert!(error.contains(expected), "{error}");
}

#[test]
fn a_tie_stop_without_a_start_names_its_place() {
    let m = note("C", 4, 2, 1, "", false) + &note("F", 4, 2, 1, "stop", false);
    let error = fails(
        &score(&[note("C", 4, 4, 1, "", false), m]),
        &["--auto-hands"],
    );
    assert!(
        error.contains("小節 2 の F4: タイの開始音がありません"),
        "{error}"
    );
}

/// Written end tick of the row whose note starts at `offset` in the score
/// (the physical end of a press that two voices share is the later one).
fn end_at(json: &str, offset: usize) -> i32 {
    let row = json
        .split(&format!(r#""xml_byte_offset":{offset},"#))
        .nth(1)
        .unwrap_or_else(|| panic!("no row at {offset}: {json}"));
    let end = row.split(r#""end_tick":"#).nth(1).unwrap();
    end[..end.find(',').unwrap()].parse().unwrap()
}

#[test]
fn two_voices_end_ties_on_one_key_at_the_same_time() {
    // Both voices tie E4 from beat 1 into beat 2, where each stop ends its own
    // tie: voice 1 holds to beat 3, voice 2 to beat 4.
    let first = note("E", 4, 1, 1, "start", false);
    let second = note("E", 4, 1, 2, "start", false);
    let m = first.clone()
        + &note("E", 4, 1, 1, "stop", false)
        + "<forward><duration>2</duration></forward>"
        + "<backup><duration>4</duration></backup>"
        + &second
        + &note("E", 4, 2, 2, "stop", false)
        + "<forward><duration>1</duration></forward>";
    let xml = score(&[m]);
    let (_, stderr, json) = run(&xml);
    assert!(stderr.iter().all(String::is_empty), "{stderr:?}");
    // Each row is found by the note that starts it, so a swap would show.
    assert_eq!(end_at(&json, xml.find(&first).unwrap()), 2, "{json}");
    assert_eq!(end_at(&json, xml.find(&second).unwrap()), 3, "{json}");
}

#[test]
fn the_written_score_keeps_the_marks_of_an_unended_tie() {
    let m = note("E", 4, 1, 1, "start", false)
        + &note("E", 4, 1, 1, "", false)
        + &note("C", 4, 2, 1, "", false);
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, score(&[m])).unwrap();
    for (name, extra) in [
        ("out.musicxml", &[][..]),
        ("auto.musicxml", &["--auto-hands"][..]),
    ] {
        let out = root.join(name);
        let r = bcno(&input, &out, extra);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let written = fs::read_to_string(&out).unwrap();
        assert_eq!(
            written.matches(r#"<tie type="start"/>"#).count(),
            1,
            "{written}"
        );
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn repair_score_splits_a_tie_with_a_gap_but_not_one_over_a_sounding_note() {
    // A beat of silence between the tied notes: --repair-score plays them as two.
    let gap = note("E", 4, 1, 1, "start", false)
        + "<forward><duration>1</duration></forward>"
        + &note("E", 4, 2, 1, "stop", false);
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, score(&[gap])).unwrap();
    let out = root.join("out.json");
    let r = bcno(&input, &out, &["--auto-hands", "--repair-score"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let json = fs::read_to_string(&out).unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(onsets(&json, 64), [(0, 1), (2, 4)], "{json}");
    // A stop while the tied note still sounds stays an error.
    let inside = note("E", 4, 2, 1, "start", false)
        + "<backup><duration>1</duration></backup>"
        + &note("E", 4, 3, 2, "stop", false);
    let error = fails(&score(&[inside]), &["--auto-hands", "--repair-score"]);
    assert!(
        error
            .contains("小節 1 の E4: タイの時刻または指番号が一致しません（前の音が鳴っている間に"),
        "{error}"
    );
}
