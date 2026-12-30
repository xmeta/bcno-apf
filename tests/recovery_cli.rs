//! `--recovery-weight` and `--recovery-ms`: the opt-in recovery cost (#224).
use std::{fs, path::PathBuf, process::Command};

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-recovery-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

// Eight sixteenth notes on C5 at 100 BPM, 150 ms apart, over a C3 in the left hand.
fn repeated_score() -> String {
    let note = "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>16th</type><staff>1</staff></note>";
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>4</divisions><staves>2</staves></attributes><direction><sound tempo="100"/></direction>{}<backup><duration>8</duration></backup><note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><staff>2</staff></note></measure></part></score-partwise>"#,
        note.repeat(8)
    )
}

// One track at 120 BPM with 500 ticks per quarter, so a tick is a millisecond:
// eight C5 notes 160 ms apart.
fn repeated_midi() -> Vec<u8> {
    let mut track = vec![];
    for i in 0..8 {
        let delta: u8 = if i == 0 { 0 } else { 80 };
        track.extend([delta, 0x90, 72, 80, 80, 0x80, 72, 0]);
    }
    track.extend([0, 0xFF, 0x2F, 0]);
    let mut bytes = b"MThd".to_vec();
    bytes.extend([0, 0, 0, 6, 0, 0, 0, 1, 0x01, 0xF4]);
    bytes.extend(b"MTrk");
    bytes.extend((track.len() as u32).to_be_bytes());
    bytes.extend(track);
    bytes
}

struct Run {
    ok: bool,
    stderr: String,
    output: String,
}

fn run(input_name: &str, input: &[u8], output_name: &str, extra: &[&str]) -> Run {
    let root = temp_root();
    let path = root.join(input_name);
    fs::write(&path, input).unwrap();
    let out = root.join(output_name);
    let r = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&path)
        .arg(&out)
        .args(extra)
        .output()
        .unwrap();
    let output = fs::read_to_string(&out).unwrap_or_default();
    fs::remove_dir_all(&root).unwrap();
    Run {
        ok: r.status.success(),
        stderr: String::from_utf8_lossy(&r.stderr).into_owned(),
        output,
    }
}

fn score(extra: &[&str]) -> Run {
    run(
        "in.musicxml",
        repeated_score().as_bytes(),
        "out.musicxml",
        extra,
    )
}

fn fingers(xml: &str) -> String {
    xml.split("<fingering>").skip(1).map(|s| &s[..1]).collect()
}

#[test]
fn zero_weight_writes_the_same_score() {
    let plain = score(&[]);
    assert!(plain.ok, "{}", plain.stderr);
    for extra in [
        &["--recovery-weight", "0"][..],
        &["--recovery-weight", "0", "--recovery-ms", "500"],
    ] {
        let zero = score(extra);
        assert!(zero.ok, "{}", zero.stderr);
        assert_eq!(zero.output, plain.output, "{extra:?}");
    }
    // At 150 ms the plain model keeps one finger on the repeated key.
    assert_eq!(fingers(&plain.output), "111111111");
}

#[test]
fn recovery_cost_changes_fast_repetition_only_below_its_time() {
    let fast = score(&["--recovery-weight", "200"]);
    assert!(fast.ok, "{}", fast.stderr);
    let right = &fingers(&fast.output)[..8];
    assert!(right.as_bytes().windows(2).all(|w| w[0] != w[1]), "{right}");
    // With a recovery time of 100 ms the 150 ms gaps cost nothing.
    let plain = score(&[]);
    for extra in [
        &["--recovery-weight", "200", "--recovery-ms", "100"][..],
        &[
            "--recovery-weight",
            "200",
            "--recovery-ms",
            "100,100,100,100,100",
            "--beam",
            "8",
        ],
    ] {
        let slow = score(extra);
        assert!(slow.ok, "{}", slow.stderr);
        assert_eq!(fingers(&slow.output), fingers(&plain.output), "{extra:?}");
    }
}

#[test]
fn midi_fixed_hand_uses_the_recovery_cost() {
    let midi = repeated_midi();
    let plain = run("in.mid", &midi, "out.json", &["--split-midi", "60"]);
    assert!(plain.ok, "{}", plain.stderr);
    let zero = run(
        "in.mid",
        &midi,
        "out.json",
        &["--split-midi", "60", "--recovery-weight", "0"],
    );
    assert_eq!(zero.output, plain.output);
    let fast = run(
        "in.mid",
        &midi,
        "out.json",
        &["--split-midi", "60", "--recovery-weight", "200"],
    );
    assert!(fast.ok, "{}", fast.stderr);
    assert_ne!(fast.output, plain.output);
}

#[test]
fn invalid_or_unsupported_options_are_refused() {
    for (extra, message) in [
        (&["--recovery-ms", "200"][..], "--recovery-weight と一緒に"),
        (&["--recovery-weight", "1001"], "0〜1000"),
        (&["--recovery-weight", "-1"], "0〜1000"),
        (&["--recovery-weight", "x"], "0〜1000"),
        (&["--recovery-weight", "1", "--recovery-ms", "0"], "1〜2000"),
        (
            &["--recovery-weight", "1", "--recovery-ms", "2001"],
            "1〜2000",
        ),
        (
            &["--recovery-weight", "1", "--recovery-ms", "1,2,3"],
            "1〜2000",
        ),
        (&["--recovery-weight", "1", "--recovery-weight", "2"], "2回"),
        (&["--recovery-weight", "1", "--auto-hands"], "固定手"),
        (&["--recovery-weight", "1", "--classic"], "固定手"),
    ] {
        let r = score(extra);
        assert!(!r.ok, "{extra:?}");
        assert!(r.stderr.contains(message), "{extra:?}: {}", r.stderr);
    }
}
