//! `--span-model`: which table limits the span of one hand, and its unit.
use std::{fs, path::PathBuf, process::Command};

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-span-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

// The right hand strikes C4 and D#5 together: 15 semitones, 17 keys.
const WIDE: &str = r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note><note><chord/><pitch><step>D</step><alter>1</alter><octave>5</octave></pitch><duration>1</duration><staff>1</staff></note><backup><duration>1</duration></backup><note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><staff>2</staff></note></measure></part></score-partwise>"#;

struct Run {
    ok: bool,
    stderr: String,
    report: String,
}

fn run(extra: &[&str]) -> Run {
    run_with(&[&["--relaxation-report", "REPORT"][..], extra].concat())
}

/// Runs with `extra`, where REPORT stands for the report file.
fn run_with(extra: &[&str]) -> Run {
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, WIDE).unwrap();
    let report = root.join("report.json");
    let args = extra.iter().map(|&a| {
        if a == "REPORT" {
            report.clone().into_os_string()
        } else {
            a.into()
        }
    });
    let r = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(root.join("out.musicxml"))
        .args(args)
        .output()
        .unwrap();
    let report = fs::read_to_string(&report).unwrap_or_default();
    fs::remove_dir_all(&root).unwrap();
    Run {
        ok: r.status.success(),
        stderr: String::from_utf8_lossy(&r.stderr).into_owned(),
        report,
    }
}

#[test]
fn each_table_limits_the_same_grip_in_its_own_unit() {
    // Parncutt allows 15 semitones from thumb to little finger, Balliauw's
    // large hand 18 keys: neither relaxes.
    for extra in [
        &[][..],
        &["--span-model", "parncutt"],
        &["--span-model", "balliauw-large"],
    ] {
        let r = run(extra);
        assert!(r.ok, "{}", r.stderr);
        assert!(
            r.report.contains(r#""stretched":[]"#),
            "{extra:?} {}",
            r.report
        );
        assert!(!r.stderr.contains("緩めました"), "{}", r.stderr);
    }
    // The medium hand reaches 16 keys and the small one 14: 1 and 3 over.
    for (name, over) in [("balliauw-medium", 1), ("balliauw-small", 3)] {
        let r = run(&["--span-model", name]);
        assert!(r.ok, "{}", r.stderr);
        assert!(
            r.report
                .contains(&format!(r#""fingers":[1,5],"excess_keys":{over}}}"#)),
            "{}",
            r.report
        );
        assert!(!r.report.contains("excess_semitones"), "{}", r.report);
        assert!(
            r.stderr
                .contains(&format!("開きの超過 {over}鍵（14鍵単位）：小節 1")),
            "{}",
            r.stderr
        );
    }
}

#[test]
fn both_hands_together_keep_the_grip_within_the_small_hand() {
    // With both hands free, the search gives C4 to the left hand instead of
    // stretching the right; the small hand still allows the left C3-C4 octave.
    let root = temp_root();
    let input = root.join("in.musicxml");
    fs::write(&input, WIDE).unwrap();
    let out = root.join("out.json");
    let r = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(&out)
        .args(["--auto-hands", "--span-model", "balliauw-small"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let json = fs::read_to_string(&out).unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert!(
        json.contains(r#""span_model":"balliauw-small","schema":"joint-attack-v1""#),
        "{json}"
    );
    let hand = |pitch: i32| {
        let row = json.split(&format!(r#""pitch":{pitch},"#)).nth(1).unwrap();
        let hand = row.split(r#""hand":""#).nth(1).unwrap();
        hand[..hand.find('"').unwrap()].to_string()
    };
    assert_eq!(hand(75), "right", "{json}");
    assert_eq!(hand(60), "left", "{json}");
}

#[test]
fn unknown_tables_and_semitone_models_are_refused() {
    for extra in [
        &["--span-model", "balliauw"][..],
        &["--span-model"],
        &["--span-model", "parncutt", "--span-model", "parncutt"],
        &["--span-model", "balliauw-small", "--classic"],
    ] {
        let r = run_with(extra);
        assert!(!r.ok, "{extra:?}");
        assert!(r.stderr.contains("--span-model"), "{extra:?} {}", r.stderr);
    }
    // The default table goes with the models made on semitones (this grip is
    // too wide for --classic, which never relaxes, but the flag is accepted).
    let r = run_with(&["--span-model", "parncutt", "--classic"]);
    assert!(!r.stderr.contains("--span-model"), "{}", r.stderr);
}

// The same grip as MIDI: C3, C4 and D#5 struck together for a quarter note.
fn wide_midi() -> Vec<u8> {
    let mut track = vec![];
    for p in [48u8, 60, 75] {
        track.extend([0, 0x90, p, 64]);
    }
    track.extend([0x83, 0x60, 0x80, 48, 0, 0, 0x80, 60, 0, 0, 0x80, 75, 0]);
    track.extend([0, 0xff, 0x2f, 0]);
    let mut file = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk".to_vec();
    file.extend((track.len() as u32).to_be_bytes());
    file.extend(track);
    file
}

/// Runs `args` on the MIDI grip; returns success, stderr and the JSON.
fn run_midi(args: &[&str]) -> (bool, String, String) {
    let root = temp_root();
    let input = root.join("in.mid");
    fs::write(&input, wide_midi()).unwrap();
    let out = root.join("out.json");
    let r = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(&out)
        .args(args)
        .output()
        .unwrap();
    let json = fs::read_to_string(&out).unwrap_or_default();
    fs::remove_dir_all(&root).unwrap();
    (
        r.status.success(),
        String::from_utf8_lossy(&r.stderr).into_owned(),
        json,
    )
}

#[test]
fn outputs_name_a_table_other_than_the_default() {
    let named = r#""span_model":"balliauw-small""#;
    // The relaxation report, and the record at the head of the written score.
    let r = run(&["--span-model", "balliauw-small"]);
    assert!(r.report.contains(named), "{}", r.report);
    assert!(!run(&[]).report.contains("span_model"));
    // MIDI with the hands split at a key: the JSON and its relaxation record.
    let (ok, stderr, json) = run_midi(&["--split-midi", "55", "--span-model", "balliauw-small"]);
    assert!(ok, "{stderr}");
    assert!(json.starts_with(&format!("{{{named},")), "{json}");
    assert!(json.contains(r#""excess_keys":3"#), "{json}");
    let (ok, stderr, json) = run_midi(&["--split-midi", "55"]);
    assert!(ok, "{stderr}");
    assert!(!json.contains("span_model"), "{json}");
    assert!(
        json.contains(r#""excess_semitones""#) || !json.contains("excess"),
        "{json}"
    );
    // Both hands together, from MIDI and from the score.
    let (ok, stderr, json) = run_midi(&["--auto-hands", "--span-model", "balliauw-small"]);
    assert!(ok, "{stderr}");
    assert!(json.contains(named), "{json}");
    let (ok, stderr, json) = run_midi(&["--auto-hands"]);
    assert!(ok, "{stderr}");
    assert!(!json.contains("span_model"), "{json}");
}
